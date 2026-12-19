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

A plain file (an acceptance-*.log, or the single log of an engine older than the segments) reads as one file; a
mark on the plain foxburrowd.log also follows into the runs that started after the mark (the first start of a
segmenting engine sets that file aside and starts a run).

CLI (for shell scripts):
    daemon_log.py mark [path]             prints a token
    daemon_log.py since TOKEN [path]      prints what was written since the token
    daemon_log.py advance TOKEN [path]    prints the next token on the first line, then what was written since
    daemon_log.py run [path]              prints the current run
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
SEGMENT = re.compile(r"^foxburrowd-(\d{8}T\d{6}Z)-(\d{4,})\.log$")
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "logs" / "foxburrowd.log"
CHUNK = 1 << 20


class WindowLost(RuntimeError):
    """A segment inside the window was removed before it was read: the window is incomplete."""


def _key(name: str) -> Optional[tuple[str, int]]:
    m = SEGMENT.match(name)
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


def mark(path: Path | str | None = None) -> Mark:
    target = resolve(path)
    stream = open(target, "rb")
    offset = os.fstat(stream.fileno()).st_size
    return Mark(target.parent, target.name, offset, _utc_stamp(), stream)


def mark_from_token(token: str, path: Path | str | None = None) -> Mark:
    parts = token.rsplit(":", 2)
    if len(parts) != 3 or not parts[1].isdigit() or not re.fullmatch(r"\d{8}T\d{6}Z", parts[2]):
        raise ValueError(f"not a mark token: {token!r}")
    return Mark(resolve(path).parent, parts[0], int(parts[1]), parts[2])


def _check_runs(later: list[tuple[tuple[str, int], str]], after: Optional[tuple[str, int]]) -> None:
    """Within a run SEQ has no gaps and a run starts at 0001: a gap is a removed segment."""
    expected = after
    for (run, seq), name in later:
        continuing = expected is not None and run == expected[0]
        if seq != (expected[1] + 1 if continuing else 1):
            since = f"{expected[0]}-{expected[1]:04d}" if expected else "the mark"
            raise WindowLost(f"segment(s) between {since} and {name} were removed before they were read")
        expected = (run, seq)


def _read_from(m: Mark) -> bytes:
    """The marked file from the mark's offset to its end now."""
    if m.stream is not None:
        m.stream.seek(m.offset)
        return m.stream.read()
    path = m.directory / m.segment
    if _key(m.segment) is None and path.is_symlink():
        raise WindowLost(f"the plain log {m.segment} was set aside by the engine since the mark")
    try:
        with open(path, "rb") as f:
            f.seek(m.offset)
            return f.read()
    except FileNotFoundError:
        raise WindowLost(f"the marked file {m.segment} was removed before it was read")


def advance(m: Mark) -> tuple[str, Mark]:
    """Everything written after the mark up to the newest segment (by name: the symlink may lag a crash), and the
    mark of where it ended."""
    # The listing first, the marked file after it: whatever the listing names after the marked file was closed
    # before the marked file is read, so nothing written to it before its successor began is missed.
    listed = _segments(m.directory)
    start = _key(m.segment)
    if start is None:
        later = [(k, name) for k, name in listed if k[0] >= m.stamp] if m.segment == DEFAULT_PATH.name else []
        _check_runs(later, None)
    else:
        later = [(k, name) for k, name in listed if k > start]
        # Removal is oldest first: while the marked segment is listed nothing after it can be gone unnoticed;
        # once it was removed too (read through the kept fd), its run's later segments may be gone as well, and
        # a following run's 0001 does not prove they never existed.
        if later and not any(name == m.segment for _, name in listed) and later[0][0] != (start[0], start[1] + 1):
            raise WindowLost(f"the marked segment {m.segment} and what followed it in its run were removed before "
                             "they were read")
        _check_runs(later, start)
    first = _read_from(m)
    parts = [first]
    end = Mark(m.directory, m.segment, m.offset + len(first), m.stamp, m.stream)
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


def iter_current_run(path: Path | str | None = None) -> Iterator[bytes]:
    target = resolve(path)
    segments = _segments(target.parent) if _key(target.name) is not None else []
    files = [target]
    if segments:
        newest = max(k[0] for k, _ in segments)
        run = [(k, name) for k, name in segments if k[0] == newest]
        if run[0][0][1] != 1:
            raise WindowLost(f"run {newest}'s first segment(s) were removed (its history is longer than the "
                             "log's kept budget)")
        _check_runs(run, None)
        files = [target.parent / name for _, name in run]
    for p in files:
        with open(p, "rb") as f:
            while chunk := f.read(CHUNK):
                yield chunk


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("mark", "since", "advance", "run"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if argv[0] == "mark":
            print(mark(argv[1] if len(argv) > 1 else None).token)
        elif argv[0] in ("since", "advance"):
            if len(argv) < 2:
                print(f"{argv[0]} needs a token", file=sys.stderr)
                return 2
            text, end = advance(mark_from_token(argv[1], argv[2] if len(argv) > 2 else None))
            if argv[0] == "advance":
                sys.stdout.write(end.token + "\n")
            sys.stdout.write(text)
        else:
            for chunk in iter_current_run(argv[1] if len(argv) > 1 else None):
                sys.stdout.buffer.write(chunk)
    except WindowLost as e:
        print(f"daemon_log: WINDOW LOST: {e}", file=sys.stderr)
        return 3
    except (OSError, ValueError) as e:
        print(f"daemon_log: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
