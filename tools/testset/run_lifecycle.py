#!/usr/bin/env python3
"""Exercise cancellation, replacement and reconnect against the local real daemon."""
import argparse
import asyncio
import configparser
import json
from pathlib import Path
import time
import uuid
from urllib.parse import urlparse

import websockets
import run_testset as workload


class Session:
    def __init__(self, ws, evidence, timeout):
        self.ws, self.evidence, self.timeout = ws, evidence, timeout

    async def send(self, data):
        self.evidence.append({'sent_ns': time.monotonic_ns(), 'frame': data})
        await self.ws.send(json.dumps(data))

    async def until(self, predicate):
        deadline = time.monotonic() + self.timeout
        while True:
            frame = await asyncio.wait_for(self.ws.recv(), max(.001, deadline - time.monotonic()))
            if isinstance(frame, bytes):
                self.evidence.append({'received_ns': time.monotonic_ns(), 'binary_bytes': len(frame)})
                continue
            event = json.loads(frame)
            self.evidence.append({'received_ns': time.monotonic_ns(), 'frame': event})
            if predicate(event):
                return event


async def exercise(cfg, out, evidence):
    url = cfg['url']
    if urlparse(url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('lifecycle workloads require a local endpoint')
    job = json.loads(Path(cfg['fixture']).read_text().splitlines()[0])
    params = {k: v for k, v in job.items() if k != 'kind' and not k.startswith('_')}
    timeout = cfg.getfloat('deadline_s', 180)
    results = []
    workload.RESULT_DIR = out / "results"
    workload.RESULT_DIR.mkdir()
    run_id = uuid.uuid4().hex
    connect = lambda: websockets.connect(url, max_size=512*1024*1024, close_timeout=2)
    for target in [s.strip() for s in cfg['cancel_stages'].split(',') if s.strip()]:
        jid = 'lifecycle-' + run_id + '-' + target
        claim = {'type': 'claim', 'req_id': jid + '-1', 'job_id': jid,
                 'kind': job['kind'], 'params': params,
                 'attempt_epoch': {'gen': 1, 'seq': 1}, 'payload_bytes': 0}
        async with connect() as ws:
            s = Session(ws, evidence, timeout)
            try:
                # Readiness refusals can precede acceptance; an accepted failure
                # is never resubmitted into a passing result.
                deadline = time.monotonic() + timeout
                while True:
                    await s.send(claim)
                    event = await s.until(lambda e: e.get('req_id') == claim['req_id'] and
                                          e.get('type') in ('claim_ok', 'claim_error'))
                    if event['type'] == 'claim_ok':
                        break
                    if event.get('code') not in ('cold_model', 'model_not_ready', 'busy', 'wont_fit'):
                        raise ValueError('claim rejected: ' + str(event))
                    if time.monotonic() >= deadline:
                        raise TimeoutError('claim never became ready')
                    await asyncio.sleep(min(2, max(.05, event.get('retry_after_ms', 1000)/1000)))
                if target != 'accepted':
                    event = await s.until(lambda e: str(e.get('job_id', '')) == jid and
                        ((e.get('type') == 'job_event' and target in str(e.get('stage_kind', e.get('stage', ''))))
                         or e.get('type') == 'result_ready'))
                    if event.get('type') == 'result_ready':
                        raise ValueError('requested cancellation stage was never observed: ' + target)
                await s.send({'type': 'cancel', 'job_id': jid})
                ack = await s.until(lambda e: e.get('type') == 'ack' and e.get('of') == 'cancel' and e.get('job_id') == jid)
                if not ack.get('ok'):
                    raise ValueError('cancel was not accepted: ' + str(ack))
                # Verify retained terminal state through a new production connection.
                async with connect() as recovered:
                    r = Session(recovered, evidence, timeout)
                    snapshot = await r.until(lambda e: any(t.get('id') == jid for t in e.get('terminal_jobs', [])))
                    terminal = next(t for t in snapshot['terminal_jobs'] if t['id'] == jid)
                    if terminal.get('state') != 'cancelled' or terminal.get('epoch_seq') != 1:
                        raise ValueError('reconnect terminal differs from cancelled attempt: ' + str(terminal))
                    # A replay must not run the cancelled generation again.
                    await r.send(claim)
                    stale = await r.until(lambda e: e.get('req_id') == claim['req_id'] and e.get('type') in ('claim_error', 'claim_ok'))
                    if stale.get('code') != 'superseded':
                        raise ValueError('old attempt was not fenced: ' + str(stale))
                    await r.send({'type': 'ack_terminals', 'entries': [{'id': jid, 'terminal_token': terminal['terminal_token']}]})
                replacement = dict(job, _attempt_seq=2)
                completed = await workload.run_job(replacement, url, jid, timeout)
                if completed['status'] != 'ok':
                    raise ValueError('replacement failed: ' + str(completed))
                results.append({'job_id': jid, 'stage': target, 'cancelled': True,
                                'reconnect': True, 'replay_fenced': True, 'replacement': completed})
            finally:
                try:
                    await s.send({'type': 'cancel', 'job_id': jid})
                except websockets.ConnectionClosed:
                    pass
    # Finish real work after the cancelled attempts to detect stranded ownership.
    completed = await workload.run_job(job, url, 'lifecycle-' + run_id + '-completion', timeout)
    if completed['status'] != 'ok':
        raise ValueError('post-cancellation real work failed: ' + str(completed))
    return results, completed, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = configparser.ConfigParser(interpolation=None)
    config.read(args.config)
    cfg = config['lifecycle']
    base = args.config.resolve().parent
    for key in ('fixture', 'output_dir', 'daemon_log'):
        cfg[key] = str((base / cfg[key]).resolve())
    out = Path(cfg['output_dir']) / uuid.uuid4().hex
    out.mkdir(parents=True)
    log_path = Path(cfg['daemon_log'])
    before = log_path.stat()
    summary = {'ok': False}
    evidence = []
    try:
        results, completed, evidence = asyncio.run(exercise(cfg, out, evidence))
        summary.update(cancellations=results, completion=completed, ok=True)
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        after = log_path.stat()
        with log_path.open('rb') as log:
            log.seek(before.st_size)
            window = log.read().decode(errors='replace')
        (out / 'daemon.log').write_text(window)
        (out / 'events.json').write_text(json.dumps(evidence, indent=2))
        summary['tripwires'] = [line for line in window.splitlines() if workload.TRIPWIRE.search(line)]
        if summary['tripwires'] or after.st_ino != before.st_ino or after.st_size < before.st_size:
            summary['ok'] = False
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({'output': str(out), **summary}, indent=2))
    raise SystemExit(0 if summary['ok'] else 1)


if __name__ == '__main__':
    main()
