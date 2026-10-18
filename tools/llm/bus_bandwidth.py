"""Host <-> card bandwidth through maltose-gpuvm's PCIe switch (LLM_DESIGN §8 "Bus").

For each card, alone and then every card at once: pinned host memory to the
card and back, in the sizes the CPU KV tier and the embedding staging move
(a 64-token page, 640 KiB; a conversation's restore, 64 MiB; a long run, 512
MiB). Every card's buffers are made and warmed before anything is timed.
Each timed run queues enough copies for at least --seconds of transfer
behind a GPU spin (torch.cuda._sleep) long enough for Python to queue them
all, so the copies run back to back: what is timed (CUDA events on the
card's own stream, after the spin) is the bus, not the launch rate.
A run whose copies took Python longer to queue than the card took to spin
(timed by an event before the spin) is flagged "launch-limited". "Together"
starts every card's run at one barrier and gives two figures bracketing what
the switch carried at once: the cards' own rates added (an upper bound: the
spins differ, so one card's copies may partly run while another still
spins), and their bytes over the wall-clock span from the first start to the
last end (a lower bound: the span holds the spins, launch skew and
stragglers' tails). Run
with the cards otherwise idle (foxburrow and vLLM stopped): it takes about
600 MiB on each card and as much pinned host memory per card.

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
GUESS_GBS = 25.0       # (to size a run: PCIe 4.0 x16's order; the run is long enough whatever the bus does)
LAUNCH_S = 30e-6       # (a generous Python copy_ launch, threads sharing the GIL: to size the spin)
SPIN_HZ = 2.0e9        # (cycles a second at the most a card clocks: the spin lasts at least as long)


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
        self.spin_cycles = int((self.count * LAUNCH_S + 0.05) * SPIN_HZ)

    def run(self, direction, barrier, out, errors):
        """Its copies in one direction, queued after `barrier` (None: at once) behind a spin: bytes, event
        seconds and the wall-clock start and end into out[device]; an exception into errors[device], the
        barrier then broken so no other card waits for this one for good."""
        try:
            torch.cuda.set_device(self.device)
            spun = torch.cuda.Event(enable_timing=True)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if barrier is not None:
                barrier.wait()
            t0 = time.perf_counter()
            with torch.cuda.stream(self.stream):
                spun.record(self.stream)
                torch.cuda._sleep(self.spin_cycles)
                start.record(self.stream)
                for _ in range(self.count):
                    if direction == "h2d":
                        self.card.copy_(self.host, non_blocking=True)
                    else:
                        self.host.copy_(self.card, non_blocking=True)
                end.record(self.stream)
            queued = time.perf_counter() - t0
            end.synchronize()
            t1 = time.perf_counter()
            # (the spin as the card ran it, against the time Python took to queue the copies: a spin that
            # ended first -- a card clocking past SPIN_HZ, a slow host -- let the launch rate back in. The
            # spin starts a launch's latency after t0, so a 5 ms margin keeps the boundary from flagging
            # a run that never waited on Python)
            spin = spun.elapsed_time(start) / 1000.0
            out[self.device] = (self.size * self.count, start.elapsed_time(end) / 1000.0, t0, t1, queued > spin + 0.005)
        except threading.BrokenBarrierError:
            errors.setdefault(self.device, RuntimeError("not run: another card failed"))
        except Exception as e:
            errors[self.device] = e
            if barrier is not None:
                barrier.abort()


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
            if errors:
                print(f"{label:16} {direction}: failed alone: " + ", ".join(f"card {d}: {e!r}" for d, e in errors.items()))
                continue
            together = {}
            barrier = threading.Barrier(len(cards))
            threads = [threading.Thread(target=prepared[d].run, args=(direction, barrier, together, errors)) for d in cards]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                print(f"{label:16} {direction}: failed together: " + ", ".join(f"card {d}: {e!r}" for d, e in errors.items()))
                continue
            span = max(v[3] for v in together.values()) - min(v[2] for v in together.values())
            total = sum(v[0] for v in together.values())
            rates = {d: gbs(together[d][0], together[d][1]) for d in cards}
            # (a run whose copies were queued slower than its spin lasted measured the launch rate in part)
            short = [f"{d} {kind}" for kind, runs in (("alone", alone), ("together", together))
                     for d in cards if runs[d][4]]
            print(f"{label:16} {direction}: alone " + ", ".join(f"{d} {gbs(alone[d][0], alone[d][1]):5.2f}" for d in cards)
                  + "  |  together " + ", ".join(f"{d} {rates[d]:5.2f}" for d in cards)
                  + f" (added {sum(rates.values()):5.2f}, an upper bound; over the shared span {gbs(total, span):5.2f}, "
                  + "a lower bound) GB/s" + (f"  [launch-limited: {', '.join(short)}]" if short else ""))
        del prepared
        torch.cuda.empty_cache()
        # (the pinned host buffers go back to torch's caching host allocator; let it give them up too)
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()


main()
