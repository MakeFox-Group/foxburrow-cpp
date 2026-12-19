#!/usr/bin/env python3
"""Observe one INI-selected injected fault in the real local daemon and prove follow-up work."""
import argparse
import asyncio
import configparser
import contextlib
import json
from pathlib import Path
import re
import time
import uuid

import daemon_log   # the engine log across its segments (this directory)
from urllib.parse import urlparse
from urllib.request import urlopen

import websockets
import run_testset as workload
from run_lifecycle import Session


async def exercise(cfg, out, evidence, summary):
    url = cfg['url']
    endpoint = urlparse(url)
    if endpoint.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('recovery workloads require a local endpoint')
    mode = cfg.getint('injection_mode')
    if mode not in (1, 2, 3, 4):
        raise ValueError('injection_mode must be 1 through 4; restart daemon between modes')
    timeout = cfg.getfloat('deadline_s', 180)
    poll = cfg.getfloat('status_interval_s', .25)
    observation = cfg.getfloat('sticky_observation_s', 35)
    if timeout <= 0 or poll <= 0 or observation < 31:
        raise ValueError('positive deadlines/poll interval and sticky observation >=31 seconds required')
    fixture = json.loads(Path(cfg['fixture']).read_text().splitlines()[0])
    healthy = json.loads(Path(cfg['healthy_fixture']).read_text().splitlines()[0])
    workload.RESULT_DIR = out / 'results'
    workload.RESULT_DIR.mkdir()
    prefix = 'recovery-' + uuid.uuid4().hex
    summary.update(mode=mode, prefix=prefix, synthetic_classification_only=True)
    status_url = 'http://' + endpoint.netloc + '/api/v1/status'
    def fetch_status():
        with urlopen(status_url, timeout=min(timeout, 10)) as response:
            return json.load(response)
    async def status():
        value = await asyncio.to_thread(fetch_status)
        evidence.append({'received_ns': time.monotonic_ns(), 'status': value})
        return value
    initial = await status()
    if not initial.get('gpus') or any(not gpu.get('online') for gpu in initial['gpus']):
        raise ValueError('fault proof requires every configured GPU initially online')
    if initial.get('active_jobs'):
        raise ValueError('fault proof requires an idle daemon; injection must belong to this run')
    connect = lambda: websockets.connect(url, max_size=512*1024*1024, close_timeout=2)
    async with connect() as observer:
        await observer.send(json.dumps({'type': 'subscribe', 'topic': ['gpus', 'status', 'jobs']}))
        async def capture():
            async for raw in observer:
                if isinstance(raw, str):
                    evidence.append({'received_ns': time.monotonic_ns(), 'frame': json.loads(raw)})
        observer_task = asyncio.create_task(capture())
        try:
            jid = prefix + '-injected'
            primary = await workload.run_job(fixture, url, jid, timeout)
            summary['primary'] = primary
            if mode == 4:
                if primary.get('status') != 'ok':
                    raise ValueError('synthetic OOM did not recover the original real request: ' + str(primary))
            else:
                expected = {1: 'param_invalid', 2: 'gpu_fault', 3: 'retryable'}[mode]
                if primary.get('status') != 'error' or primary.get('error_class') != expected or '[TEST]' not in primary.get('error', ''):
                    raise ValueError('injected request returned wrong classification: ' + str(primary))
                async with connect() as replay:
                    session = Session(replay, evidence, timeout, 'replay')
                    event = await session.until(lambda e: any(t.get('id') == jid for t in e.get('terminal_jobs', [])))
                    terminal = next(t for t in event['terminal_jobs'] if t['id'] == jid)
                    if terminal.get('state') != 'failed' or terminal.get('epoch_gen') != 1 or terminal.get('epoch_seq') != 1:
                        raise ValueError('reconnect terminal changed failed attempt: ' + str(terminal))
                    summary['terminal_replay'] = terminal
                    await session.send({'type': 'ack_terminals', 'entries': [{'id': jid, 'terminal_token': terminal['terminal_token']}]})
            offline_device = None
            offline_lanes = set()
            if mode in (1, 2):
                end = time.monotonic() + timeout
                while True:
                    snapshot = await status()
                    offline = [g for g in snapshot['gpus'] if not g.get('online')]
                    if offline:
                        devices = {g['device'] for g in offline}
                        if len(devices) != 1:
                            raise ValueError('injection offlined more than one physical card')
                        offline_device = next(iter(devices))
                        siblings = [g for g in snapshot['gpus'] if g['device'] == offline_device]
                        if any(g.get('online') for g in siblings):
                            raise ValueError('fault left a sibling lane online')
                        offline_lanes = {g['index'] for g in siblings}
                        if not any(g.get('online') and g['device'] != offline_device for g in snapshot['gpus']):
                            raise ValueError('healthy-card proof requires a second online physical GPU')
                        break
                    if time.monotonic() >= end:
                        raise TimeoutError('fault never excluded its physical card')
                    await asyncio.sleep(poll)
                summary['offline_device'] = offline_device
            # This is ordinary model execution, not a mocked probe result.
            completed = await workload.run_job(healthy, url, prefix + '-healthy', timeout)
            summary['healthy_completion'] = completed
            if completed.get('status') != 'ok':
                raise ValueError('follow-up real request failed: ' + str(completed))
            if offline_device:
                starts = [e for e in completed.get('events', []) if e.get('gpu_index', -1) >= 0]
                if not starts or starts[0]['gpu_index'] in offline_lanes:
                    raise ValueError('follow-up did not begin on a healthy card')
                online_times = [row['received_ns'] for row in evidence
                    if row.get('frame', {}).get('type') == 'gpu_online'
                    and row['frame'].get('gpu_index') in offline_lanes]
                first_online = min(online_times) if online_times else float('inf')
                for event in starts:
                    if event['gpu_index'] in offline_lanes and (mode == 1 or event['recv_monotonic_ns'] < first_online):
                        raise ValueError('follow-up executed on an excluded card')
                end = time.monotonic() + (observation if mode == 1 else timeout)
                while True:
                    snapshot = await status()
                    siblings = [g for g in snapshot['gpus'] if g['device'] == offline_device]
                    if not siblings:
                        raise ValueError('affected card disappeared from status')
                    online = all(g.get('online') for g in siblings)
                    if mode == 1 and any(g.get('online') for g in siblings):
                        raise ValueError('sticky card recovered without restart')
                    if mode == 2 and online:
                        break
                    if time.monotonic() >= end:
                        if mode == 2:
                            raise TimeoutError('hardware probe did not recover the card')
                        break
                    await asyncio.sleep(poll)
                frames = [row['frame'] for row in evidence if 'frame' in row]
                announced = {f.get('gpu_index') for f in frames if f.get('type') == 'gpu_offline'}
                if mode == 1 and announced:
                    raise ValueError('sticky fault broadcast hardware offline')
                if mode == 2:
                    restored = {f.get('gpu_index') for f in frames if f.get('type') == 'gpu_online'}
                    if not offline_lanes <= announced or not offline_lanes <= restored:
                        raise ValueError('hardware lane offline/online notifications missing')
                    recovered = await workload.run_job(fixture, url, prefix + '-recovered', timeout)
                    summary['recovered_completion'] = recovered
                    if recovered.get('status') != 'ok':
                        raise ValueError('post-probe real request failed: ' + str(recovered))
                    if not any(e.get('gpu_index') in offline_lanes for e in recovered.get('events', [])):
                        raise ValueError('post-probe work never exercised recovered card')
            elif any(not g.get('online') for g in (await status())['gpus']) or any(
                    row.get('frame', {}).get('type') == 'gpu_offline' for row in evidence):
                raise ValueError('ordinary failure/OOM incorrectly offlined a card')
            end = time.monotonic() + timeout
            while (await status()).get('active_jobs'):
                if time.monotonic() >= end:
                    raise TimeoutError('active jobs remained after recovery work')
                await asyncio.sleep(poll)
            if observer_task.done():
                observer_task.result()
                raise ValueError('recovery event observer closed early')
        finally:
            observer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await observer_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None)
    config.read(args.config)
    cfg = config['recovery']
    base = args.config.resolve().parent
    for key in ('fixture', 'healthy_fixture', 'output_dir', 'daemon_log'):
        cfg[key] = str((base / cfg[key]).resolve())
    out = Path(cfg['output_dir']) / uuid.uuid4().hex
    out.mkdir(parents=True)
    log_mark = daemon_log.mark(cfg['daemon_log'])
    evidence, summary = [], {'ok': False, 'configuration': dict(cfg)}
    try:
        asyncio.run(exercise(cfg, out, evidence, summary))
        summary['ok'] = True
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            window, window_lost = daemon_log.read_since(log_mark), None
        except daemon_log.WindowLost as lost:
            window, window_lost = '', str(lost)
        summary['window_lost'] = window_lost
        (out / 'daemon.log').write_text(window)
        (out / 'events.json').write_text(json.dumps(evidence, indent=2))
        expected = {1: 'CUDA error: an illegal memory access was encountered [TEST]',
                    2: 'CUDA error: device-lost [TEST]', 3: 'simulated stage failure [TEST]',
                    4: 'CUDA out of memory [TEST]'}[cfg.getint('injection_mode')]
        summary['injection_observed'] = expected in window
        summary['unexpected_tripwires'] = [line for line in window.splitlines()
            if workload.TRIPWIRE.search(line) and expected not in line]
        held, seen_jobs, errors = set(), set(), []
        pattern = r'\[job-reservation\] action=(acquire|release) job=(recovery-\S+) attempt=(\d+) family=(\S+) cuda=(\d+)'
        for match in re.finditer(pattern, window):
            action, *identity = match.groups()
            key = tuple(identity)
            seen_jobs.add(identity[0])
            if action == 'acquire':
                if key in held: errors.append('duplicate reservation: ' + str(key))
                held.add(key)
            elif key not in held: errors.append('unmatched release: ' + str(key))
            else: held.remove(key)
        errors.extend('unreleased reservation: ' + str(key) for key in sorted(held))
        prefix = summary.get('prefix', '')
        expected_jobs = {prefix + '-injected', prefix + '-healthy'}
        if summary.get('recovered_completion'):
            expected_jobs.add(prefix + '-recovered')
        errors.extend('missing reservation telemetry: ' + job for job in sorted(expected_jobs - seen_jobs))
        summary['reservation_errors'] = errors
        if not summary['injection_observed'] or summary['unexpected_tripwires'] or errors or window_lost or not window:
            summary['ok'] = False
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({'output': str(out), **summary}, indent=2))
    raise SystemExit(0 if summary['ok'] else 1)


if __name__ == '__main__':
    main()
