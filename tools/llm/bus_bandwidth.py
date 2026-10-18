"""Host <-> card bandwidth through maltose-gpuvm's PCIe switch (LLM_DESIGN §8 "Bus").

For each card, alone and then every card at once: pinned host memory to the
card and back, in the sizes the CPU KV tier and the embedding staging move
(a 64-token page, 640 KiB; a conversation's restore, 64 MiB; a long run, 512
MiB). Every card's buffers are made and warmed before anything is timed;
each timed run queues enough copies for at least --seconds of transfer
(timed by CUDA events on the card's own stream); "together" starts every
card's run at one barrier and adds a card's bytes over the wall-clock span
from the first start to the last end, so the sum is what the switch carried
at once. Run with the cards otherwise idle (foxburrow and vLLM stopped): it
takes about 600 MiB on each card and as much pinned host memory per card.

    python bus_bandwidth.py [--seconds 0.5]

Uses the vLLM virtualenv's torch (no build); prints GB/s (10^9 bytes)."""
import argparse
import math
import threading
import time

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0.5, help="the least transfer time a run queues")
args = ap.parse_args()

SIZES = [("page 640 KiB", 640 * 1024), ("restore 64 MiB", 64 << 20), ("run 512 MiB", 512 << 20)]
GUESS_GBS = 25.0   # (to size a run: PCIe 4.0 x16's order; the run is long enough whatever the bus does)


class Card:
    """One card's buffers and stream for one size, made and warmed up before any timing."""

    def __init__(self, device, size):
        self.device = device
        self.size = size
        torch.cuda.set_device(device)
        self.stream = torch.cuda.Stream(device=device)
        self.host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.card = torch.empty(size, dtype=torch.uint8, device=device)
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.card.copy_(self.host, non_blocking=True)
                self.host.copy_(self.card, non_blocking=True)
        self.stream.synchronize()
        self.count = max(8, math.ceil(args.seconds * GUESS_GBS * 1e9 / size))

    def run(self, direction, barrier, out, errors):
        """Its copies in one direction, queued after `barrier` (None: at once): bytes, event seconds and
        the wall-clock start and end into out[device]; an exception into errors[device]."""
        try:
            torch.cuda.set_device(self.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if barrier is not None:
                barrier.wait()
            t0 = time.perf_counter()
            with torch.cuda.stream(self.stream):
                start.record(self.stream)
                for _ in range(self.count):
                    if direction == "h2d":
                        self.card.copy_(self.host, non_blocking=True)
                    else:
                        self.host.copy_(self.card, non_blocking=True)
                end.record(self.stream)
            end.synchronize()
            t1 = time.perf_counter()
            out[self.device] = (self.size * self.count, start.elapsed_time(end) / 1000.0, t0, t1)
        except Exception as e:   # (reported by the caller, by card)
            errors[self.device] = e


def gbs(nbytes, seconds):
    return nbytes / seconds / 1e9


def main():
    cards = list(range(torch.cuda.device_count()))
    print("cards: " + ", ".join(f"{d} {torch.cuda.get_device_name(d)}" for d in cards))
    for label, size in SIZES:
        prepared = {d: Card(d, size) for d in cards}
        for direction in ("h2d", "d2h"):
            alone, errors = {}, {}
            for d in cards:
                prepared[d].run(direction, None, alone, errors)
            together = {}
            barrier = threading.Barrier(len(cards))
            threads = [threading.Thread(target=prepared[d].run, args=(direction, barrier, together, errors)) for d in cards]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                print(f"{label:16} {direction}: failed: " + ", ".join(f"card {d}: {e!r}" for d, e in errors.items()))
                continue
            span = max(v[3] for v in together.values()) - min(v[2] for v in together.values())
            total = sum(v[0] for v in together.values())
            print(f"{label:16} {direction}: alone " + ", ".join(f"{d} {gbs(alone[d][0], alone[d][1]):5.2f}" for d in cards)
                  + "  |  together " + ", ".join(f"{d} {gbs(together[d][0], together[d][1]):5.2f}" for d in cards)
                  + f" (all at once {gbs(total, span):5.2f} over {span:.2f} s) GB/s")
        del prepared
        torch.cuda.empty_cache()


main()
