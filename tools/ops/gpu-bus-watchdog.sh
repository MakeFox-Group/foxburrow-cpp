#!/bin/bash
# Reboots the host when the NVIDIA driver reports that a GPU has fallen off
# the PCIe bus (Xid 79). Nothing else triggers it: no other Xid, no CUDA
# error, no daemon failure.
#
# A GPU in that state never comes back without a reset: on 2026-09-29 sucrose's
# 5090 dropped off the bus and the burrow crash-looped on cuInit error 999 for
# 56 hours until the host was reset by hand.
#
# Every POLL_SECONDS this boot's kernel log is searched for exactly the two
# lines the driver prints for this event:
#   NVRM: Xid (PCI:0000:08:00): 79, GPU has fallen off the bus.
#   NVRM: GPU 0000:08:00.0: GPU has fallen off the bus.
# The source is the journal (kernel transport, kern facility only, so no
# userspace write to /dev/kmsg can match), NOT the kernel ring buffer: the
# driver follows Xid 79 with thousands of API_GPU_ATTACHED_SANITY_CHECK lines
# that push it out of the ring buffer within seconds. That is how sucrose's
# second fall at 2026-10-01 20:54 went unseen for nine hours. Each poll scans
# the whole current boot (`-b 0`, so every match is this boot's); the journal
# indexes by facility, so that takes ~20 ms even after a flood.
#
# On a match: log it, sync (bounded, so a hung disk cannot block the reset),
# then reboot immediately through sysrq.
#
#   gpu-bus-watchdog.sh            run the watchdog (as root, from systemd)
#   gpu-bus-watchdog.sh --test F   report whether file F contains a trigger line;
#                                  never syncs or reboots

set -u

POLL_SECONDS=5
SYNC_TIMEOUT_SECONDS=20
PATTERN='NVRM: (Xid \(PCI:[0-9A-Fa-f:.]+\): 79, |GPU [0-9A-Fa-f:.]+: GPU has fallen off the bus\.)'

match() {
    grep -m1 -E "$PATTERN"
}

if [ "${1:-}" = "--test" ]; then
    hit=$(match < "$2")
    if [ -n "$hit" ]; then echo "TRIGGER: $hit"; else echo "no trigger"; fi
    exit 0
fi

logger -t gpu-bus-watchdog "watching for NVIDIA Xid 79 (GPU fallen off the bus) every ${POLL_SECONDS}s"

while true; do
    hit=$(journalctl -k -b 0 SYSLOG_FACILITY=0 --no-pager -q -o cat 2>/dev/null | match)
    if [ -n "$hit" ]; then
        # user facility, never kern: this line quotes the trigger text.
        logger -t gpu-bus-watchdog -p user.crit "GPU fell off the bus: '$hit' -- sync + forced reboot"
        timeout "$SYNC_TIMEOUT_SECONDS" sync
        echo 1 > /proc/sys/kernel/sysrq
        echo b > /proc/sysrq-trigger
        sleep 60
    fi
    sleep "$POLL_SECONDS"
done
