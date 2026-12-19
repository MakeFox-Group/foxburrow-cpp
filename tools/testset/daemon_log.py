#!/usr/bin/env python3
"""The engine's log, read across its segments (plan 8.4; the engine side is src/log_sink.cpp).

The engine writes <dir>/foxburrowd-<RUN>-<SEQ>.log segments (RUN the process start in UTC, SEQ from 0001), points
the symlink <dir>/foxburrowd.log at the live one, and removes the oldest closed segments past its kept history.
This module is THE reader: every tool that marks the log and reads what was written since, or reads the current
run, does it here.

    mark(path) -> Mark          the end of the live file now (its fd kept open: a reaped segment stays readable)
    read_since(mark) -> str     everything written since, across rotations and restarts; WindowLost if a segment
                                inside the window was removed before it was read (the window is then not evidence)
    advance(mark) -> (str, Mark)  the same, and the mark of where it ended (for a reader that polls)
    iter_current_run(path)      every segment of the newest run, in order, as chunks of bytes; WindowLost if the
                                run's first segments were removed
    grep_current_run(re, path)  the current run's lines that match, streamed

A plain file (an acceptance-*.log, or the single log of an engine older than the segments) reads as one file. A
mark on the plain foxburrowd.log also follows into the runs that started after the mark (the first start of a
segmenting engine sets that file aside and starts a run): an in-process mark reads the set-aside file's rest
through its kept descriptor; a token mark of that file at an offset past 0 cannot find it again and says
WindowLost, while one at offset 0 (taken with --absent-ok before any log existed) loses nothing and follows.

A segment is read past only once it is closed: its own last engine line names its successor ("[log] segment
continues in <name>", written by log_sink.cpp rotate_locked_ after fds 1 and 2 moved, and owed until written),
or a later run exists (its writer is gone). Until then a
window ends in it, however many segments are listed after it.

CLI (for shell scripts):
    daemon_log.py mark [--absent-ok] [path]   prints a token (--absent-ok: a log not there yet is marked at its start)
    daemon_log.py since TOKEN [path]      prints what was written since the token
    daemon_log.py advance TOKEN [path]    prints the next token on the first line, then what was written since
    daemon_log.py run [path]              prints the current run
    daemon_log.py run --grep REGEX [path] prints the current run's lines that match (streamed, never held whole)
Exit status 3 (and the reason on stderr) when the window or the run is not whole. The default path is
<repo>/logs/foxburrowd.log, found from this file's place in the tree (never from the environment).
"""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator, Optional

# The segment name (src/log_sink.cpp is_segment_name: the same rule).
SEGMENT = re.compile(r"foxburrowd-([0-9]{8}T[0-9]{6}Z)-([0-9]{4,})\.log", re.ASCII)
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "logs" / "foxburrowd.log"
CHUNK = 1 << 20
# How far from a closed segment's end its footer is looked for: the engine writes the footer after fds 1 and 2
# moved, so only a raw write to fd 2 already under way at the move can land after it.
CLOSED_TAIL = 64 << 10


class WindowLost(RuntimeError):
    """A segment inside the window was removed before it was read: the window is incomplete."""


def _key(name: str) -> Optional[tuple[str, int]]:
    m = SEGMENT.fullmatch(name)
    return (m.group(1), int(m.group(2))) if m else None


def _utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


@dataclass
class Mark:
    directory: Path
    segment: str            # the marked file's name
    offset: int
    stamp: str              # when the mark was taken (UTC, a RUN's form): runs that started since follow it
    stream: Optional[BinaryIO] = field(default=None, repr=False)

    @property
    def token(self) -> str:
        return f"{self.segment}:{self.offset}:{self.stamp}"


def resolve(path: Path | str | None = None) -> Path:
    """The file a path names now: the live segment for the symlink, else the file itself."""
    p = Path(path) if path is not None else DEFAULT_PATH
    return p.resolve() if p.is_symlink() else p


def _segments(directory: Path) -> list[tuple[tuple[str, int], str]]:
    found = []
    for entry in os.listdir(directory):
        k = _key(entry)
        if k is not None:
            found.append((k, entry))
    found.sort()
    return found


# The stamp of a mark that follows every run of THIS boot: one taken where no segment existed yet. A run of another
# boot of this host is older than any mark taken in this one, whatever the clocks say (a log directory mounted, or
# restored, after the mark lists earlier boots' runs: a reader that reboots the host on a line must never read
# them), so such a mark follows only runs whose first segment's header names this boot (log_sink.cpp
# write_header_'s boot_id).
EVERY_RUN = "00000000T000000Z"
BOOT_ID = re.compile(rb" boot_id=(\S+) ")


def _this_boot() -> str:
    with open("/proc/sys/kernel/random/boot_id", "rb") as f:
        boot = f.read().strip().decode("ascii")
    if not boot:
        raise OSError("this host's boot_id cannot be read")
    return boot


# A header's longest line (an exe path is the only open-ended field). Past it the header is not one the engine wrote.
HEADER_MAX = 64 << 10


def _run_boot(directory: Path, name: str, newest: bool) -> Optional[str]:
    """The boot that wrote a run, from the header of `name`, its first listed segment (every segment opens with
    one, written whole by log_sink.cpp or the segment refused). None: the newest segment's header is not whole yet
    (the engine is writing it): asked again on the next read. WindowLost when it can never be proved: removed
    meanwhile, a header that names no boot, or one left unfinished by a writer a later segment proves gone."""
    try:
        with open(directory / name, "rb") as f:
            header = f.readline(HEADER_MAX)
    except FileNotFoundError:
        raise WindowLost(f"{name} was removed before its boot could be read")
    if not header.endswith(b"\n"):
        if newest and len(header) < HEADER_MAX:
            return None
        raise WindowLost(f"{name}'s header was never finished (its writer is gone): which boot wrote it cannot be "
                         "proved")
    found = BOOT_ID.search(header)
    if not found or found.group(1) == b"?":
        raise WindowLost(f"{name}'s header names no boot (an engine older than its boot_id, or one that could not "
                         "read it): which boot wrote it cannot be proved")
    return found.group(1).decode("ascii", errors="replace")


def _refused(directory: Path, later: list[tuple[tuple[str, int], str]],
             newest: Optional[str]) -> set[tuple[str, int]]:
    """The segments among `later` the engine abandoned and could not remove (log_sink.cpp: its header could not be
    written, or the move of the descriptors onto it failed, and the unlink failed too; the next rotation takes the
    next number). Such a file holds at most its header and no line of the log, and no footer names it: it is passed
    over, never read and never a gap. The newest segment is never one (its header may still be being written)."""
    out = set()
    for k, name in later:
        if name == newest:
            continue
        try:
            with open(directory / name, "rb") as f:
                header = f.readline(HEADER_MAX)
                size = os.fstat(f.fileno()).st_size
        except FileNotFoundError:
            continue   # (removed: the gap rules judge it)
        except OSError as e:
            raise WindowLost(f"{name} could not be read: {e}")
        # A file that holds at most its header and nothing after it holds no line of the log: a partial header is a
        # refusal (the header write failed), a whole one an orphan (the descriptor move failed and the unlink too;
        # a real segment that is not the newest always ends with its footer, written when the engine moved on).
        # A first line that fills HEADER_MAX, or bytes after the first line, is data, judged by the reads.
        if size == len(header) and (header.endswith(b"\n") or len(header) < HEADER_MAX):
            out.add(k)
    return out


def _this_boots_runs(directory: Path, listed: list[tuple[tuple[str, int], str]],
                     everything: list[tuple[tuple[str, int], str]], foreign: set[str]) -> list[tuple[tuple[str, int], str]]:
    """The listed segments of the runs this boot wrote; the runs of another boot are added to `foreign`. The newest
    segment of all (`everything`), when its header is still being written, ends the list: it is read on a later
    call, once it can be judged."""
    boot = _this_boot()
    newest = everything[-1][1] if everything else None
    judged: dict[str, bool] = {}
    kept = []
    for k, name in listed:
        if k[0] not in judged:
            run_boot = _run_boot(directory, name, name == newest)
            if run_boot is None:
                foreign.add(k[0])   # (not judged yet: no proof of anything, a writer gone included)
                break
            judged[k[0]] = run_boot == boot
            if not judged[k[0]]:
                foreign.add(k[0])
        if judged[k[0]]:
            kept.append((k, name))
    return kept


def mark(path: Path | str | None = None, absent_ok: bool = False) -> Mark:
    """absent_ok: a log not there yet is marked at its start: everything that appears from now on is in the
    window. Where no segment exists either, the mark follows every run that appears (never judged by this host's
    clock, which may be behind the last run's stamp); where segments exist without the link, at the newest one's
    end."""
    target = resolve(path)
    if absent_ok and not target.exists() and not target.is_symlink():
        listed = _segments(target.parent) if target.parent.is_dir() else []
        if not listed:
            return Mark(target.parent, target.name, 0, EVERY_RUN)
        target = target.parent / listed[-1][1]
    stream = open(target, "rb")
    offset = os.fstat(stream.fileno()).st_size
    return Mark(target.parent, target.name, offset, _utc_stamp(), stream)


def mark_from_token(token: str, path: Path | str | None = None) -> Mark:
    parts = token.rsplit(":", 2)
    if len(parts) != 3 or not re.fullmatch(r"[0-9]+", parts[1]) or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", parts[2]):
        raise ValueError(f"not a mark token: {token!r}")
    return Mark(resolve(path).parent, parts[0], int(parts[1]), parts[2])


def _check_runs(later: list[tuple[tuple[str, int], str]], after: Optional[tuple[str, int]],
                refused: frozenset[tuple[str, int]] = frozenset()) -> None:
    """Within a run SEQ has no gaps and a run starts at 0001: a gap is a removed segment (a refused one passed over,
    _refused, is not)."""
    expected = after
    for (run, seq), name in later:
        continuing = expected is not None and run == expected[0]
        want = expected[1] + 1 if continuing else 1
        while (run, want) in refused:
            want += 1
        if seq != want:
            since = f"{expected[0]}-{expected[1]:04d}" if expected else "the mark"
            raise WindowLost(f"segment(s) between {since} and {name} were removed before they were read")
        expected = (run, seq)


def _read_from(m: Mark) -> bytes:
    """The marked file from the mark's offset to its end now."""
    if m.stream is not None:
        m.stream.seek(m.offset)
        return m.stream.read()
    path = m.directory / m.segment
    if _key(m.segment) is None and (path.is_symlink() or not path.exists()):
        if m.offset == 0:
            return b""   # (marked before it held anything, or before it existed: nothing of it is missed)
        raise WindowLost(f"the plain log {m.segment} was set aside by the engine since the mark")
    try:
        with open(path, "rb") as f:
            f.seek(m.offset)
            return f.read()
    except FileNotFoundError:
        raise WindowLost(f"the marked file {m.segment} was removed before it was read")


def _closed(directory: Path, name: str, listed: list[tuple[tuple[str, int], str]]) -> bool:
    """Whether segment `name` takes no more lines: its last engine line names the next segment, or a later run
    exists (the process that wrote it is gone)."""
    k = _key(name)
    if k is None:
        return True
    if any(key[0] > k[0] for key, _ in listed):
        return True
    # (the successor named is any later segment of the run, not only seq + 1: a refused segment the engine could
    # not remove, or an orphan left by a failed descriptor move, keeps its number and the next one is named)
    # (a whole engine line in log_sink's pattern, "[time] [info] [log] segment continues in ...", never a copy of
    # one quoted inside another line)
    successor = re.compile(rb"(?m)^\[[^\]\n]*\] \[info\] \[log\] segment continues in foxburrowd-" +
                           re.escape(k[0].encode()) + rb"-([0-9]{4,})\.log\r?$")
    try:
        with open(directory / name, "rb") as f:
            start = max(0, os.fstat(f.fileno()).st_size - CLOSED_TAIL)
            f.seek(start)
            tail = f.read()
            if start > 0:
                tail = tail[tail.find(b"\n") + 1:] if b"\n" in tail else b""   # (the window began mid-line)
            return any(int(m.group(1)) > k[1] for m in successor.finditer(tail))
    except FileNotFoundError:
        return True   # (removed: closed long since; the gap rules judge the window)


def advance(m: Mark) -> tuple[str, Mark]:
    """Everything written after the mark up to the newest closed segment and the live one after it (by name: the
    symlink may lag a crash), and the mark of where it ended."""
    listed = _segments(m.directory)
    start = _key(m.segment)
    foreign: set[str] = set()   # runs another boot wrote: never this window's, and never proof of a writer gone
    newest_name = listed[-1][1] if listed else None
    refused = frozenset(_refused(m.directory, [(k, name) for k, name in listed if start is None or k > start],
                                 newest_name))
    listed = [(k, name) for k, name in listed if k not in refused]
    if start is None:
        later = [(k, name) for k, name in listed if k[0] >= m.stamp] if m.segment == DEFAULT_PATH.name else []
        if m.stamp == EVERY_RUN:
            later = _this_boots_runs(m.directory, later, listed, foreign)
        _check_runs(later, None, refused)
    else:
        later = [(k, name) for k, name in listed if k > start]
        # (the marked run's own segments are this boot's by the mark; a run after it is judged by its header, so
        # a run restored into the directory under a later name is never read as this boot's)
        rest_of_run = [(k, name) for k, name in later if k[0] == start[0]]
        later = rest_of_run + _this_boots_runs(m.directory, [(k, name) for k, name in later if k[0] != start[0]],
                                               listed, foreign)
        # Removal is oldest first: while the marked segment is listed nothing after it can be gone unnoticed;
        # once it was removed too (read through the kept fd), its run's later segments may be gone as well, and
        # a following run's 0001 does not prove they never existed.
        next_seq = start[1] + 1
        while (start[0], next_seq) in refused:
            next_seq += 1
        if later and not any(name == m.segment for _, name in listed) and later[0][0] != (start[0], next_seq):
            raise WindowLost(f"the marked segment {m.segment} and what followed it in its run were removed before "
                             "they were read")
        _check_runs(later, start, refused)
    # A window goes on into the next segment only past a closed one (its successor's lines come after its own).
    listed = [(k, name) for k, name in listed if k[0] not in foreign]
    if _key(m.segment) is not None and not _closed(m.directory, m.segment, listed):
        later = []
    else:
        for i, (_, name) in enumerate(later[:-1]):
            if not _closed(m.directory, name, listed):
                later = later[:i + 1]
                break
    first = _read_from(m)
    parts = [first]
    end = Mark(m.directory, m.segment, m.offset + len(first), m.stamp, m.stream)
    if later:
        # (a raw write to fd 2 already under way at the engine's move of its descriptors can land after the closing
        # line: read once more before the next segment's lines. One still in flight after this read is not seen.)
        parts.append(_read_from(end))
    for _, name in later:
        try:
            with open(m.directory / name, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            raise WindowLost(f"segment {name} was removed before it was read")
        parts.append(data)
        end = Mark(m.directory, name, len(data), m.stamp)
    if end.stream is None and m.stream is not None and end.segment != m.segment:
        m.stream.close()
    return b"".join(parts).decode("utf-8", errors="replace"), end


def read_since(m: Mark) -> str:
    return advance(m)[0]


def _current_run_files(path: Path | str | None) -> list[Path]:
    target = resolve(path)
    segments = _segments(target.parent) if _key(target.name) is not None else []
    files = [target]
    if segments:
        newest = max(k[0] for k, _ in segments)
        run = [(k, name) for k, name in segments if k[0] == newest]
        if run[0][0][1] != 1:
            raise WindowLost(f"run {newest}'s first segment(s) were removed (its history is longer than the "
                             "log's kept budget)")
        refused = frozenset(_refused(target.parent, run, segments[-1][1]))
        run = [(k, name) for k, name in run if k not in refused]
        _check_runs(run, None, refused)
        files = [target.parent / name for _, name in run]
    return files


def _chunks(p: Path) -> Iterator[bytes]:
    with open(p, "rb") as f:
        while chunk := f.read(CHUNK):
            yield chunk


def iter_current_run(path: Path | str | None = None) -> Iterator[bytes]:
    for p in _current_run_files(path):
        yield from _chunks(p)


def grep_current_run(pattern: str, path: Path | str | None = None) -> Iterator[str]:
    """The current run's lines that match a regular expression (Python's; the audit tests' patterns read the same
    as grep -E), streamed: the run is never held whole."""
    regex = re.compile(pattern)
    for p in _current_run_files(path):
        rest = b""   # per file: a segment's unterminated tail (a crash mid-line) never joins the next one's first line
        for chunk in _chunks(p):
            lines = (rest + chunk).split(b"\n")
            rest = lines.pop()
            for raw in lines:
                line = raw.decode("utf-8", errors="replace")
                if regex.search(line):
                    yield line
        if rest:
            line = rest.decode("utf-8", errors="replace")
            if regex.search(line):
                yield line


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("mark", "since", "advance", "run"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if argv[0] == "mark":
            absent_ok = "--absent-ok" in argv[1:]
            rest = [a for a in argv[1:] if a != "--absent-ok"]
            print(mark(rest[0] if rest else None, absent_ok).token)
        elif argv[0] in ("since", "advance"):
            if len(argv) < 2:
                print(f"{argv[0]} needs a token", file=sys.stderr)
                return 2
            text, end = advance(mark_from_token(argv[1], argv[2] if len(argv) > 2 else None))
            if argv[0] == "advance":
                sys.stdout.write(end.token + "\n")
            sys.stdout.write(text)
        elif len(argv) > 1 and argv[1] == "--grep":
            if len(argv) < 3:
                print("run --grep needs a pattern", file=sys.stderr)
                return 2
            for line in grep_current_run(argv[2], argv[3] if len(argv) > 3 else None):
                sys.stdout.write(line + "\n")
        else:
            for chunk in iter_current_run(argv[1] if len(argv) > 1 else None):
                sys.stdout.buffer.write(chunk)
    except WindowLost as e:
        print(f"daemon_log: WINDOW LOST: {e}", file=sys.stderr)
        return 3
    except (OSError, ValueError, re.error) as e:
        print(f"daemon_log: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
