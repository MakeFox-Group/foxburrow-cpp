#!/usr/bin/env python3
"""Exercise cancellation, replacement and reconnect against the local real daemon."""
import argparse
import asyncio
import configparser
import json
from pathlib import Path
import re
import time
import uuid

import daemon_log   # the engine log across its segments (this directory)
from urllib.parse import urlparse, quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import websockets
import run_testset as workload


class Session:
    # Every evidence row names its connection. Frames are appended when they
    # are READ, and a connection is read only while something awaits it, so
    # rows of different connections are not in arrival order relative to each
    # other: only one connection's own rows are.
    def __init__(self, ws, evidence, timeout, name):
        self.ws, self.evidence, self.timeout, self.name = ws, evidence, timeout, name

    async def send(self, data):
        self.evidence.append({'conn': self.name, 'sent_ns': time.monotonic_ns(), 'frame': data})
        await self.ws.send(json.dumps(data))

    async def until(self, predicate):
        deadline = time.monotonic() + self.timeout
        while True:
            frame = await asyncio.wait_for(self.ws.recv(), max(.001, deadline - time.monotonic()))
            if isinstance(frame, bytes):
                self.evidence.append({'conn': self.name, 'received_ns': time.monotonic_ns(), 'binary_bytes': len(frame)})
                continue
            event = json.loads(frame)
            self.evidence.append({'conn': self.name, 'received_ns': time.monotonic_ns(), 'frame': event})
            if predicate(event):
                return event


def verify_placement(job, events, require_gpu=True):
    devices = {event.get('gpu_uuid') for event in events
               if event.get('gpu_uuid') not in (None, '', 'CPU')}
    forbidden = job.get('_forbidden_gpu_uuid')
    required = job.get('_required_gpu_uuid')
    if forbidden and forbidden in devices:
        raise ValueError('lifecycle work executed on forbidden GPU: ' + forbidden)
    if required and (devices - {required} or (require_gpu and required not in devices)):
        raise ValueError('lifecycle work has unexpected GPU placement: ' + str(sorted(devices)))


async def cancellation_boundary(session, job_id, target, cfg):
    if target == 'accepted':
        return {'stage': target, 'observed_ns': time.monotonic_ns()}
    event = await session.until(lambda e: str(e.get('job_id', '')) == job_id and
        ((e.get('type') == 'job_event' and target == str(e.get('stage_kind', e.get('stage', ''))))
         or e.get('type') == 'result_ready'))
    if event.get('type') == 'result_ready':
        raise ValueError('requested cancellation stage was never observed: ' + target)
    delay = cfg.getfloat('cancel_delay_ms_' + target.lower(), cfg.getfloat('cancel_delay_ms', 0)) / 1000
    delta = cfg.getfloat('cancel_progress_delta_' + target.lower(), cfg.getfloat('cancel_progress_delta', 0))
    if delay < 0 or delta < 0:
        raise ValueError('cancellation delay and progress delta must be nonnegative')
    start = time.monotonic()
    initial = float(event.get('progress_pct', 0))
    progress = initial
    deadline = start + cfg.getfloat('deadline_s', 180)
    while time.monotonic() < start + delay or progress < initial + delta:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError('cancellation progress condition never observed: ' + target)
        wait = min(deadline - now, max(.001, start + delay - now)) if progress >= initial + delta else deadline - now
        try:
            event = await asyncio.wait_for(session.until(lambda e: str(e.get('job_id', '')) == job_id), wait)
        except asyncio.TimeoutError:
            continue
        if event.get('type') == 'result_ready' or (event.get('type') == 'stage_timing' and event.get('stage') == target):
            raise ValueError('target stage finished before cancellation condition: ' + target)
        if event.get('type') == 'job_event':
            state = event.get('new_state')
            if state in ('done', 'failed', 'cancelled'):
                raise ValueError('job became terminal before cancellation condition: ' + str(event))
            stage = str(event.get('stage_kind', event.get('stage', '')))
            if stage and stage != target and not stage.startswith('LOAD_'):
                raise ValueError('job advanced beyond cancellation target: ' + stage)
            if stage == target:
                progress = max(progress, float(event.get('progress_pct', progress)))
    return {'stage': target, 'observed_ns': time.monotonic_ns(),
            'elapsed_ms': (time.monotonic() - start) * 1000,
            'initial_progress': initial, 'cancel_progress': progress,
            'required_delay_ms': delay * 1000, 'required_progress_delta': delta}


async def exercise(cfg, out, evidence, results):
    url = cfg['url']
    if urlparse(url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('lifecycle workloads require a local endpoint')
    job = json.loads(Path(cfg['fixture']).read_text().splitlines()[0])
    params = {k: v for k, v in job.items() if k != 'kind' and not k.startswith('_')}
    timeout = cfg.getfloat('deadline_s', 180)
    workload.RESULT_DIR = out / "results"
    workload.RESULT_DIR.mkdir()
    run_id = uuid.uuid4().hex
    connect = lambda: websockets.connect(url, max_size=512*1024*1024, close_timeout=2)
    targets = [s.strip() for s in cfg['cancel_stages'].split(',') if s.strip()]
    if not targets:
        raise ValueError('cancel_stages must contain at least one boundary')
    for target in targets:
        jid = 'lifecycle-' + run_id + '-' + target
        claim = {'type': 'claim', 'req_id': jid + '-1', 'job_id': jid,
                 'kind': job['kind'], 'params': params,
                 'attempt_epoch': {'gen': 1, 'seq': 1}, 'payload_bytes': 0}
        async with connect() as ws, connect() as cancel_ws:
            s = Session(ws, evidence, timeout, 'claim')
            cancel_session = Session(cancel_ws, evidence, timeout, 'cancel')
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
                    if event.get('code') not in ('cold_model', 'cold_infeasible', 'capacity', 'draining', 'wont_fit'):
                        raise ValueError('claim rejected: ' + str(event))
                    if time.monotonic() >= deadline:
                        raise TimeoutError('claim never became ready')
                    await asyncio.sleep(min(2, max(.05, event.get('retry_after_ms', 1000)/1000)))
                boundary = await cancellation_boundary(s, jid, target, cfg)
                boundary_end = len(evidence)
                # The independent cancellation connection is established before
                # claiming work, so no handshake delays the observed trigger.
                boundary['cancel_sent_ns'] = time.monotonic_ns()
                boundary['cancel_sent_wall_ms'] = time.time_ns() / 1000000
                await cancel_session.send({'type': 'cancel', 'job_id': jid,
                                           'attempt_epoch': {'gen': 1, 'seq': 1}})
                ack = await cancel_session.until(lambda e: e.get('type') == 'ack' and
                    e.get('of') == 'cancel' and e.get('job_id') == jid)
                boundary['cancel_ack_ns'] = time.monotonic_ns()
                boundary['cancel_ack_wall_ms'] = time.time_ns() / 1000000
                if not ack.get('ok'):
                    raise ValueError('reconnected epoch cancel was not accepted: ' + str(ack))
                terminal_event = await s.until(lambda e: e.get('job_id') == jid and
                    e.get('type') == 'job_event' and e.get('new_state') in ('cancelled', 'failed', 'done'))
                if terminal_event.get('new_state') != 'cancelled':
                    raise ValueError('target finished before cancellation: ' + str(terminal_event))
                for row in evidence[boundary_end:]:
                    # Only the claiming connection's rows are in arrival order
                    # after the boundary; the cancel connection's job events
                    # were received earlier and read only while awaiting its ack.
                    if row.get('conn') != 'claim':
                        continue
                    frame = row.get('frame', {})
                    if frame.get('job_id') != jid or target == 'accepted':
                        continue
                    if frame.get('type') == 'stage_timing' and frame.get('stage') == target:
                        if float(frame.get('ended_at_ms', 0)) < boundary['cancel_ack_wall_ms']:
                            raise ValueError('target completed before cancellation acknowledgement: ' + target)
                    if frame.get('type') == 'job_event' and frame.get('new_state') not in ('cancelled', 'failed', 'done'):
                        stage = str(frame.get('stage_kind', frame.get('stage', '')))
                        if stage and stage != target and not stage.startswith('LOAD_'):
                            raise ValueError('cancellation reached a later stage: ' + stage)
                boundary['proof'] = 'observed-stage trigger and cancellation acknowledgement; not individual kernel interruption'
                # Verify retained terminal state through a new production connection.
                async with connect() as recovered:
                    r = Session(recovered, evidence, timeout, 'recovered')
                    snapshot = await r.until(lambda e: any(t.get('id') == jid for t in e.get('terminal_jobs', [])))
                    terminal = next(t for t in snapshot['terminal_jobs'] if t['id'] == jid)
                    if terminal.get('state') != 'cancelled' or terminal.get('epoch_gen') != 1 or terminal.get('epoch_seq') != 1:
                        raise ValueError('reconnect terminal differs from cancelled attempt: ' + str(terminal))
                    # A replay must not run the cancelled generation again.
                    await r.send(claim)
                    stale = await r.until(lambda e: e.get('req_id') == claim['req_id'] and e.get('type') in ('claim_error', 'claim_ok'))
                    if stale.get('code') != 'superseded':
                        raise ValueError('old attempt was not fenced: ' + str(stale))
                    await r.send({'type': 'ack_terminals', 'entries': [{'id': jid, 'terminal_token': terminal['terminal_token']}]})
                replacement = dict(job, _attempt_seq=2)
                async def prove_stale_cancellation_fenced():
                    # This callback runs only after replacement claim_ok. The
                    # original connection now tries to cancel its old attempt
                    # and then sends an ambiguous bare cancel. Neither can
                    # affect the live replacement on the new connection.
                    await s.send({'type': 'cancel', 'job_id': jid,
                                  'attempt_epoch': {'gen': 1, 'seq': 1}})
                    stale_cancel = await s.until(lambda e: e.get('type') == 'ack' and
                        e.get('of') == 'cancel' and e.get('job_id') == jid)
                    if stale_cancel.get('ok') is not False or 'attempt_epoch' not in stale_cancel.get('reason', ''):
                        raise ValueError('stale attempt cancellation was not fenced: ' + str(stale_cancel))
                    await s.send({'type': 'cancel', 'job_id': jid})
                    bare_cancel = await s.until(lambda e: e.get('type') == 'ack' and
                        e.get('of') == 'cancel' and e.get('job_id') == jid)
                    if bare_cancel.get('ok') is not False or 'requires a valid attempt_epoch' not in bare_cancel.get('reason', ''):
                        raise ValueError('ambiguous cancellation was not rejected: ' + str(bare_cancel))
                    endpoint = urlparse(url)
                    stale_url = ('http://' + endpoint.netloc + '/api/v1/jobs/' + quote(jid, safe='')
                                 + '?epoch_gen=1&epoch_seq=1')
                    def stale_rest_cancel():
                        try:
                            with urlopen(Request(stale_url, method='DELETE'), timeout=timeout) as response:
                                return response.status, response.read().decode()
                        except HTTPError as error:
                            return error.code, error.read().decode()
                    status, body = await asyncio.to_thread(stale_rest_cancel)
                    evidence.append({'received_ns': time.monotonic_ns(), 'rest_cancel': stale_url,
                                     'status': status, 'body': body})
                    if status != 409 or 'attempt_epoch' not in body:
                        raise ValueError('stale REST cancellation was not fenced: ' + str((status, body)))

                completed = await workload.run_job(replacement, url, jid, timeout,
                                                    on_accepted=prove_stale_cancellation_fenced)
                if completed['status'] != 'ok':
                    raise ValueError('replacement failed: ' + str(completed))
                verify_placement(job, completed.get('events', []))
                verify_placement(job, [row['frame'] for row in evidence if row.get('frame', {}).get('job_id') == jid], False)
                results.append({'job_id': jid, 'stage': target, 'boundary': boundary, 'cancelled': True,
                                'reconnect': True, 'replay_fenced': True,
                                'stale_cancel_fenced': True, 'bare_cancel_rejected': True,
                                'reconnected_cancel': True, 'stale_rest_cancel_fenced': True,
                                'replacement': completed})
            finally:
                try:
                    await s.send({'type': 'cancel', 'job_id': jid,
                                  'attempt_epoch': {'gen': 1, 'seq': 1}})
                except websockets.ConnectionClosed:
                    pass
    # Finish real work after the cancelled attempts to detect stranded ownership.
    completed = await workload.run_job(job, url, 'lifecycle-' + run_id + '-completion', timeout)
    if completed['status'] != 'ok':
        raise ValueError('post-cancellation real work failed: ' + str(completed))
    verify_placement(job, completed.get('events', []))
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
    log_mark = daemon_log.mark(cfg['daemon_log'])
    summary = {'ok': False}
    evidence, results = [], []
    summary['cancellations'] = results
    try:
        results, completed, evidence = asyncio.run(exercise(cfg, out, evidence, results))
        summary.update(cancellations=results, completion=completed, ok=True)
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
        summary['tripwires'] = [line for line in window.splitlines() if workload.TRIPWIRE.search(line)]
        held = set()
        seen_attempts = set()
        reservation_errors = []
        for match in re.finditer(r'\[job-reservation\] action=(acquire|release) job=(lifecycle-\S+) attempt=(\d+) family=(\S+) cuda=(\d+)', window):
            action, jid, attempt_id, family, device = match.groups()
            key = (jid, attempt_id, family, device)
            seen_attempts.add((jid, attempt_id))
            if action == 'acquire':
                if key in held:
                    reservation_errors.append('duplicate reservation: ' + str(key))
                held.add(key)
            elif key not in held:
                reservation_errors.append('unmatched release: ' + str(key))
            else:
                held.remove(key)
        reservation_errors.extend('unreleased reservation: ' + str(key) for key in sorted(held))
        completed_runs = [row['replacement'] for row in results]
        if summary.get('completion'):
            completed_runs.append(summary['completion'])
        for completed in completed_runs:
            attempts = set()
            for timing in completed.get('stage_timings', []):
                match = re.match(r'(.+)~(\d+)\.', timing.get('stage_id', ''))
                if match and timing.get('gpu_index', -1) >= 0:
                    attempts.add(match.groups())
            if not attempts:
                reservation_errors.append('missing completed-attempt stage identity')
            reservation_errors.extend('missing completed-attempt reservation telemetry: ' + str(key)
                for key in sorted(attempts - seen_attempts))
        if not results:
            reservation_errors.append('no completed cancellation cases')
        summary['reservation_errors'] = reservation_errors
        if summary['tripwires'] or window_lost or not window:
            summary['ok'] = False
        if reservation_errors:
            summary['ok'] = False
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({'output': str(out), **summary}, indent=2))
    raise SystemExit(0 if summary['ok'] else 1)


if __name__ == '__main__':
    main()
