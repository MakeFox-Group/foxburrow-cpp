#!/usr/bin/env python3
"""Local protocol checks for result identity, cancellation, and run accounting."""
import asyncio
import configparser
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest

import websockets
from run_testset import run


class ProtocolCheck(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, stop_signal=False):
        acknowledgements, cancellations = [], []
        claimed = asyncio.Event()

        async def server(ws):
            await ws.recv()  # subscription
            claim = json.loads(await ws.recv())
            job = claim['job_id']
            index = int(job.rsplit('-', 1)[1])
            await ws.send(json.dumps({'type': 'claim_ok', 'job_id': job}))
            claimed.set()
            if not stop_signal and index < 2:
                await ws.send(json.dumps({
                    'type': 'result_ready', 'job_id': job, 'req_id': claim['req_id'],
                    'epoch_gen': 1, 'epoch_seq': 1 if index == 0 else 2,
                    'ok': True, 'result': {'value': 1}, 'result_token': 'token-' + job}))
            event = json.loads(await ws.recv())
            if event['type'] == 'cancel': cancellations.append(job)
            elif event['type'] == 'result_ack': acknowledgements.append(job)
            else: self.fail('unexpected client message: ' + event['type'])

        async with websockets.serve(server, '127.0.0.1', 0) as endpoint:
            port = endpoint.sockets[0].getsockname()[1]
            cfg = configparser.ConfigParser()
            cfg['testset'] = {
                'url': f'ws://127.0.0.1:{port}', 'image_workers': '1',
                'video_workers': '1', 'job_deadline_s': '30', 'run_deadline_s': '1'}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'jobs.jsonl'
                task = asyncio.create_task(run(
                    [{'kind': 'txt2img'} for _ in range(4)], cfg['testset'], path, 'protocol'))
                if stop_signal:
                    await claimed.wait()
                    os.kill(os.getpid(), signal.SIGTERM)
                results = await task
                records = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(records), 4)
                self.assertEqual(len({r['job_id'] for r in records}), 4)
        if stop_signal:
            self.assertEqual([r['status'] for r in results],
                             ['interrupted', 'not_run', 'not_run', 'not_run'])
            self.assertEqual(len(cancellations), 1)
        else:
            self.assertEqual([r['status'] for r in results],
                             ['ok', 'error', 'interrupted', 'not_run'])
            self.assertIn('another attempt', results[1]['error'])
            self.assertEqual(len(acknowledgements), 1)
            self.assertEqual(len(cancellations), 2)

    async def test_deadline_identity_and_accounting(self):
        await self.exercise()

    async def test_stop_signal_cancels_owned_claim(self):
        await self.exercise(stop_signal=True)


if __name__ == '__main__':
    unittest.main()
