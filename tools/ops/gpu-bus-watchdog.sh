#!/bin/bash
# Reboots the host the moment ANY signal says an NVIDIA GPU has fallen off the
# PCIe bus or that the driver has given up on it. Such a GPU never comes back
# without a reset: on 2026-09-29 sucrose's 5090 dropped off the bus and the
# burrow crash-looped on cuInit error 999 for 56 hours until the host was reset
# by hand.
#
# Every POLL_SECONDS every check below runs; any single bad signal triggers.
#
#  Hardware (sysfs reads; none touches the NVIDIA driver or its lock):
#   1. PCI config space: the vendor ID of every NVIDIA display device present
#      at start must still read 10de. A device off the bus answers all ones
#      (ffff) -- the driver detects the condition the same way ("Failed GPU
#      reg read: 0xffffffff"). All ones only counts outside D3cold, the one
#      legitimate state that also reads all ones.
#   2. The device was removed from the PCI bus.
#   3. The PCIe link is down: width 0 or speed Unknown. (A slow link speed is
#      normal idle power saving and is not a signal.)
#   4. AER: the fatal or non-fatal uncorrectable error total of the GPU or of
#      its upstream port rose above its value at start.
#
#  NVML (`nvidia-smi -L`, ~10 ms with persistence mode on):
#   5. nvidia-smi exits non-zero, reports "Unable to determine the device
#      handle" / "Unknown Error" / "No devices were found" / that it cannot
#      talk to the driver, lists fewer GPUs than the PCI bus holds, or hangs
#      past NVSMI_TIMEOUT_SECONDS. The unit starts after nvidia-persistenced,
#      so a driver that has not loaded yet at boot is never mistaken for this.
#
#  Driver (this boot's kernel log, from the journal; kernel transport and kern
#  facility only, so no userspace write to /dev/kmsg can match. Not the ring
#  buffer: the driver floods it with thousands of follow-up lines that push the
#  first ones out within seconds -- that is how sucrose's fall at 2026-10-01
#  20:54 went unseen for nine hours. Each poll scans the whole boot, ~20 ms):
#   6. Xid 79 (fallen off the bus), 119 or 120 (GSP timeout / error).
#   7. Xid 154 setting the recovery action to OS Reboot or Node Reboot.
#   8. "GPU has fallen off the bus", "requiring os reboot to recover",
#      NV_ERR_GPU_IS_LOST, "Check whether GPU is present on the bus", a GSP or
#      LibOS heartbeat timeout, "Consistently Bad TimeLo value ffffffff".
#   ("refcntRequestReference_IMPL: Failed to enter state" is NOT a signal: the
#   driver prints it on every boot, healthy ones included.)
#
#  Userspace (--burrow-log FILE, lines written after the watchdog started):
#   9. cuInit returned CUDA_ERROR_UNKNOWN (999), or "no CUDA devices available".
#   The burrow's log is segments behind a symlink (plan 8.4); it is read across
#   them by the one reader, tools/testset/daemon_log.py, INSTALLED with this
#   script as LOG_READER (root-owned: root never runs a file from a user's
#   checkout), run isolated (python3 -I).
#
# On a signal: log it, sync (bounded, so a hung disk cannot block the reset),
# then reboot immediately through sysrq.
#
# Install (as root): this script to /usr/local/sbin/gpu-bus-watchdog.sh, the
# reader to LOG_READER, the unit from gpu-bus-watchdog.service.
#
#   gpu-bus-watchdog.sh [--burrow-log FILE]   run (as root, from systemd)
#   gpu-bus-watchdog.sh --check-once [--burrow-log FILE]
#                                  evaluate every check now, print each result
#   gpu-bus-watchdog.sh --test F         does log file F contain a trigger line?
#   gpu-bus-watchdog.sh --test-config F  does PCI config file F read as gone?
#   (--check-once and the --test modes never sync or reboot)

set -u

POLL_SECONDS=5
SYNC_TIMEOUT_SECONDS=20
READ_TIMEOUT_SECONDS=2
NVSMI_TIMEOUT_SECONDS=15
LOG_READER=/usr/local/lib/gpu-bus-watchdog/daemon_log.py
LOG_READ_TIMEOUT_SECONDS=10
KERNEL_PATTERN='NVRM: (Xid \(PCI:[0-9A-Fa-f:.]+\): (79|119|120), |Xid \(PCI:[0-9A-Fa-f:.]+\): 154, GPU recovery action changed from .* to 0x[0-9A-Fa-f]+ \((OS|Node) Reboot\)|.*GPU has fallen off the bus|.*requiring os reboot to recover|.*NV_ERR_GPU_IS_LOST|.*Check whether GPU is present on the bus|.*(GSP RM|LibOS) heartbeat timed out|.*Consistently Bad TimeLo value ffffffff)'
BURROW_PATTERN='Returning 999 \(CUDA_ERROR_UNKNOWN\) from cuInit|no CUDA devices available'

kernel_match() { grep -m1 -E "$KERNEL_PATTERN"; }

# Vendor ID (first two bytes of config space) as 4 lowercase hex digits.
vendor_of() {
    timeout "$READ_TIMEOUT_SECONDS" od -An -tx2 -N2 "$1" 2>/dev/null | tr -d ' \n'
}

# TOTAL_ERR_<kind> from an AER counter file, or empty when not exposed.
aer_total() {
    timeout "$READ_TIMEOUT_SECONDS" awk -v k="$2" '$1 == k {print $2}' "$1" 2>/dev/null
}

case "${1:-}" in
    --test)
        hit=$(kernel_match < "$2")
        if [ -n "$hit" ]; then echo "TRIGGER: $hit"; else echo "no trigger"; fi
        exit 0 ;;
    --test-config)
        v=$(vendor_of "$2")
        if [ "$v" = "ffff" ]; then echo "TRIGGER: vendor ffff"; else echo "no trigger (vendor $v)"; fi
        exit 0 ;;
esac

CHECK_ONCE=0
BURROW_LOG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --check-once) CHECK_ONCE=1 ;;
        --burrow-log) BURROW_LOG="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

# NVIDIA display controllers on the bus now (class 0x03xxxx), each with its
# upstream port, and the AER totals both start from.
GPUS=()
declare -A UPSTREAM AER_BASE
for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x10de" ] || continue
    case "$(cat "$dev/class" 2>/dev/null)" in 0x03*) ;; *) continue ;; esac
    bdf=$(basename "$dev")
    GPUS+=("$bdf")
    UPSTREAM[$bdf]=$(basename "$(readlink -f "$dev/..")")
    for node in "$bdf" "${UPSTREAM[$bdf]}"; do
        for kind in FATAL NONFATAL; do
            file=/sys/bus/pci/devices/$node/aer_dev_${kind,,}
            AER_BASE[$node.$kind]=$(aer_total "$file" "TOTAL_ERR_$kind")
        done
    done
done
# The burrow log is read from where it ended when the watchdog started (it
# outlives reboots; older lines are other boots'): a mark of the reader's, moved
# on at each poll. A log not there yet is marked at its start (--absent-ok), so
# whatever the burrow writes once it appears is read, its first lines included.
# A poll the reader cannot answer keeps the mark and says so in the journal; a
# window the reader reports lost (exit 3: segments removed unread) is said and
# marked again. Never a reboot on a reader's failure, never on an old line.
# Without python3 or the reader installed the burrow check is OFF, said at start
# and in --check-once, and looked at again each poll: installed later, the check
# comes ON (said), marked from then. Every other check runs throughout. A mark
# the reader cannot make is said once (with the reason) and tried each poll.
BURROW_MARK=""
BURROW_CHECK_OFF=""
BURROW_MARK_FAILING=""
burrow_unready() {
    if ! command -v python3 >/dev/null 2>&1; then echo "no python3"
    elif [ ! -r "$LOG_READER" ]; then echo "no log reader at $LOG_READER (install tools/testset/daemon_log.py there)"
    fi
}
# The reader's stdout is the answer (a token, a window); its stderr is only ever the reason for a failure, kept
# apart so a warning on a success can never become part of a token or a window.
# Made by reader_err_ready, in THIS shell before each read (burrow_read itself runs in a $(...) subshell, where an
# assignment dies with it), on the burrow check's first read and never at start: a full /tmp costs the reasons of
# the reader's failures (said once), never the GPU checks.
READER_ERR=""
trap '[ -n "$READER_ERR" ] && [ "$READER_ERR" != /dev/null ] && rm -f "$READER_ERR"' EXIT
reader_err_ready() {
    [ -n "$READER_ERR" ] && return
    if ! READER_ERR=$(mktemp -t gpu-bus-watchdog.XXXXXX); then
        READER_ERR=/dev/null
        logger -t gpu-bus-watchdog -p user.warning "no temporary file for the log reader's messages: its failures are still said, without their reasons"
    fi
}
burrow_read() { timeout "$LOG_READ_TIMEOUT_SECONDS" python3 -I "$LOG_READER" "$@" 2>"$READER_ERR"; }
reader_reason() {
    local e=""
    [ "$READER_ERR" != /dev/null ] && e=$(head -c 300 "$READER_ERR")
    printf '%s' "${e:-no reason given}"
}
burrow_mark() {
    local out
    reader_err_ready
    if out=$(burrow_read mark --absent-ok "$BURROW_LOG"); then
        BURROW_MARK=$out
        if [ -n "$BURROW_MARK_FAILING" ]; then
            BURROW_MARK_FAILING=""
            logger -t gpu-bus-watchdog -p user.notice "burrow log marked again; lines written while it could not be are not read"
        fi
    else
        BURROW_MARK=""
        if [ -z "$BURROW_MARK_FAILING" ]; then
            BURROW_MARK_FAILING=1
            logger -t gpu-bus-watchdog -p user.warning "burrow log cannot be marked ($(reader_reason)); tried again each poll, the burrow check is blind meanwhile"
        fi
    fi
}
# Sets BURROW_CHECK_OFF from burrow_unready; says each change.
burrow_ready_check() {
    local why
    why=$(burrow_unready)
    if [ -n "$why" ] && [ -z "$BURROW_CHECK_OFF" ]; then
        BURROW_CHECK_OFF="burrow log check OFF: $why"
        BURROW_MARK=""
        logger -t gpu-bus-watchdog -p user.crit "$BURROW_CHECK_OFF"
        echo "$BURROW_CHECK_OFF" >&2
    elif [ -z "$why" ] && [ -n "$BURROW_CHECK_OFF" ]; then
        BURROW_CHECK_OFF=""
        logger -t gpu-bus-watchdog -p user.notice "burrow log check ON: the reader is installed; read from now"
        burrow_mark
    fi
}
if [ -n "$BURROW_LOG" ]; then
    burrow_ready_check
    [ -z "$BURROW_CHECK_OFF" ] && burrow_mark
fi

# Sets SIGNAL to the first bad signal found, or to "". Runs in this shell (not
# a $(...) subshell) so the burrow-log offset advances between polls.
SIGNAL=""
check_signals() {
    local bdf dev v ps width speed node kind file now base hit
    SIGNAL=""
    for bdf in "${GPUS[@]}"; do
        dev=/sys/bus/pci/devices/$bdf
        if [ ! -e "$dev" ]; then SIGNAL="$bdf removed from the PCI bus"; return; fi
        v=$(vendor_of "$dev/config")
        ps=$(cat "$dev/power_state" 2>/dev/null)
        if [ "$v" = "ffff" ] && [ "$ps" != "D3cold" ]; then
            SIGNAL="$bdf config space reads ffff (power_state $ps)"; return
        fi
        width=$(cat "$dev/current_link_width" 2>/dev/null)
        speed=$(cat "$dev/current_link_speed" 2>/dev/null)
        if [ "$width" = "0" ] || [[ "$speed" == Unknown* ]]; then
            SIGNAL="$bdf PCIe link down (width $width, speed $speed)"; return
        fi
        for node in "$bdf" "${UPSTREAM[$bdf]}"; do
            for kind in FATAL NONFATAL; do
                file=/sys/bus/pci/devices/$node/aer_dev_${kind,,}
                base=${AER_BASE[$node.$kind]}
                [ -n "$base" ] || continue
                now=$(aer_total "$file" "TOTAL_ERR_$kind")
                if [ -n "$now" ] && [ "$now" -gt "$base" ]; then
                    SIGNAL="$node AER $kind uncorrectable errors $base -> $now"; return
                fi
            done
        done
    done
    if [ "${#GPUS[@]}" -gt 0 ]; then
        local out rc listed
        out=$(timeout "$NVSMI_TIMEOUT_SECONDS" nvidia-smi -L 2>&1); rc=$?
        if [ "$rc" = 124 ]; then
            SIGNAL="nvidia-smi -L hung for ${NVSMI_TIMEOUT_SECONDS}s"; return
        fi
        hit=$(grep -m1 -iE "Unable to determine the device handle|Unknown Error|No devices were found|couldn't communicate with the NVIDIA driver" <<< "$out")
        if [ -n "$hit" ]; then SIGNAL="nvidia-smi: '$hit'"; return; fi
        if [ "$rc" != 0 ]; then SIGNAL="nvidia-smi -L exited $rc: '$(head -1 <<< "$out")'"; return; fi
        listed=$(grep -c '^GPU [0-9]' <<< "$out")
        if [ "$listed" -lt "${#GPUS[@]}" ]; then
            SIGNAL="nvidia-smi lists $listed of ${#GPUS[@]} GPUs"; return
        fi
    fi
    hit=$(journalctl -k -b 0 SYSLOG_FACILITY=0 --no-pager -q -o cat 2>/dev/null | kernel_match)
    if [ -n "$hit" ]; then SIGNAL="kernel: '$hit'"; return; fi
    [ -n "$BURROW_LOG" ] && burrow_ready_check
    if [ -n "$BURROW_LOG" ] && [ -z "$BURROW_CHECK_OFF" ]; then
        if [ -z "$BURROW_MARK" ]; then
            burrow_mark
        else
            local out rc
            reader_err_ready
            out=$(burrow_read advance "$BURROW_MARK" "$BURROW_LOG"); rc=$?
            if [ "$rc" = 0 ]; then
                BURROW_MARK=${out%%$'\n'*}
                hit=$(printf '%s' "${out#*$'\n'}" | grep -a -m1 -E "$BURROW_PATTERN")
                if [ -n "$hit" ]; then SIGNAL="burrow: '$hit'"; return; fi
            elif [ "$rc" = 3 ]; then
                logger -t gpu-bus-watchdog -p user.warning "burrow log window lost ($(reader_reason)); marking it again"
                burrow_mark
            else
                logger -t gpu-bus-watchdog -p user.warning "burrow log not read this poll (exit $rc: $(reader_reason)); the mark is kept"
            fi
        fi
    fi
}

describe="config space, link and AER of: ${GPUS[*]:-none}; nvidia-smi -L; kernel log${BURROW_LOG:+; burrow log $BURROW_LOG}${BURROW_CHECK_OFF:+ ($BURROW_CHECK_OFF)}"

if [ "$CHECK_ONCE" = 1 ]; then
    echo "checks: $describe"
    for node in "${!AER_BASE[@]}"; do echo "  AER baseline $node = ${AER_BASE[$node]:-not exposed}"; done
    check_signals
    if [ -n "$SIGNAL" ]; then echo "WOULD REBOOT: $SIGNAL"; else echo "healthy: no bad signal"; fi
    exit 0
fi

logger -t gpu-bus-watchdog "watching every ${POLL_SECONDS}s: $describe"

while true; do
    check_signals
    if [ -n "$SIGNAL" ]; then
        # user facility, never kern: this line quotes the trigger text.
        logger -t gpu-bus-watchdog -p user.crit "GPU lost: $SIGNAL -- sync + forced reboot"
        timeout "$SYNC_TIMEOUT_SECONDS" sync
        echo 1 > /proc/sys/kernel/sysrq
        echo b > /proc/sysrq-trigger
        sleep 60
    fi
    sleep "$POLL_SECONDS"
done
