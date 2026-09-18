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
from urllib.parse import urlparse, quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError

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
                # Cancellation follows the attempt rather than a socket, so a
                # reconnected bot can still stop the exact work it submitted.
                async with connect() as cancel_ws:
                    cancel_session = Session(cancel_ws, evidence, timeout)
                    await cancel_session.send({'type': 'cancel', 'job_id': jid,
                                               'attempt_epoch': {'gen': 1, 'seq': 1}})
                    ack = await cancel_session.until(lambda e: e.get('type') == 'ack' and
                        e.get('of') == 'cancel' and e.get('job_id') == jid)
                    if not ack.get('ok'):
                        raise ValueError('reconnected epoch cancel was not accepted: ' + str(ack))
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
                results.append({'job_id': jid, 'stage': target, 'cancelled': True,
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
    evidence, results = [], []
    summary['cancellations'] = results
    try:
        results, completed, evidence = asyncio.run(exercise(cfg, out, evidence, results))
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
        held = set()
        reservation_errors = []
        for match in re.finditer(r'\[job-reservation\] action=(acquire|release) job=(lifecycle-\S+) attempt=(\d+) family=(\S+) cuda=(\d+)', window):
            action, jid, attempt_id, family, device = match.groups()
            key = (jid, attempt_id, family, device)
            if action == 'acquire':
                if key in held:
                    reservation_errors.append('duplicate reservation: ' + str(key))
                held.add(key)
            elif key not in held:
                reservation_errors.append('unmatched release: ' + str(key))
            else:
                held.remove(key)
        reservation_errors.extend('unreleased reservation: ' + str(key) for key in sorted(held))
        summary['reservation_errors'] = reservation_errors
        if summary['tripwires'] or after.st_ino != before.st_ino or after.st_size < before.st_size:
            summary['ok'] = False
        if reservation_errors:
            summary['ok'] = False
        (out / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({'output': str(out), **summary}, indent=2))
    raise SystemExit(0 if summary['ok'] else 1)


if __name__ == '__main__':
    main()
