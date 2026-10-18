"""Host <-> card bandwidth through maltose-gpuvm's PCIe switch (LLM_DESIGN §8 "Bus").

For each card, alone and then every card at once: pinned host memory to the
card and back, in the sizes the CPU KV tier and the embedding staging move
(a 64-token page, 640 KiB; a conversation's restore, 64 MiB; a long run, 512
MiB), each timed over several copies after a warm-up, with CUDA events on
the card's own stream. Run with the cards otherwise idle (foxburrow
stopped): it allocates a few hundred MiB on each.

    python bus_bandwidth.py [--repeat 8]

Uses the vLLM virtualenv's torch (no build); prints GB/s (10^9 bytes)."""
import argparse
import threading

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--repeat", type=int, default=8)
args = ap.parse_args()

SIZES = [("page 640 KiB", 640 * 1024), ("restore 64 MiB", 64 << 20), ("run 512 MiB", 512 << 20)]


def measure(device, size, direction, results, key):
    """GB/s of `args.repeat` copies of `size` bytes, host to card ("h2d") or card to host ("d2h")."""
    torch.cuda.set_device(device)
    stream = torch.cuda.Stream(device=device)
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    card = torch.empty(size, dtype=torch.uint8, device=device)
    with torch.cuda.stream(stream):
        for _ in range(2):   # warm-up
            if direction == "h2d":
                card.copy_(host, non_blocking=True)
            else:
                host.copy_(card, non_blocking=True)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for _ in range(args.repeat):
            if direction == "h2d":
                card.copy_(host, non_blocking=True)
            else:
                host.copy_(card, non_blocking=True)
        end.record(stream)
    end.synchronize()
    seconds = start.elapsed_time(end) / 1000.0
    results[key] = size * args.repeat / seconds / 1e9


def main():
    cards = list(range(torch.cuda.device_count()))
    names = {d: torch.cuda.get_device_name(d) for d in cards}
    print("cards: " + ", ".join(f"{d} {names[d]}" for d in cards))
    for label, size in SIZES:
        for direction in ("h2d", "d2h"):
            alone = {}
            for d in cards:
                measure(d, size, direction, alone, d)
            together = {}
            threads = [threading.Thread(target=measure, args=(d, size, direction, together, d)) for d in cards]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            print(f"{label:16} {direction}: alone " + ", ".join(f"{d} {alone[d]:5.2f}" for d in cards)
                  + "  |  together " + ", ".join(f"{d} {together[d]:5.2f}" for d in cards)
                  + f" (sum {sum(together.values()):5.2f}) GB/s")


main()
