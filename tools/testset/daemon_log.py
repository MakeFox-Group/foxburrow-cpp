#!/usr/bin/env python3
"""The engine's log, read across its segments (plan 8.4; the engine side is src/log_sink.cpp).

The engine writes <dir>/foxburrowd-<RUN>-<SEQ>.log segments (RUN the process start in UTC, SEQ from 0001), points
the symlink <dir>/foxburrowd.log at the live one, and removes the oldest closed segments past its kept history.
This module is THE reader: every tool that marks the log and reads what was written since, or reads the current
run, does it here.

    mark(path) -> Mark          the end of the live segment now (its fd kept open: a reaped segment stays readable)
    read_since(mark) -> str     everything written since, across rotations and restarts; WindowLost if a segment
                                between the mark's and the newest was removed (the window is then not evidence)
    current_run(path) -> str    every segment of the newest run, in order

A plain file (an acceptance-*.log, the legacy single log) reads as a one-segment log with no successors.

CLI (for shell scripts):
    daemon_log.py mark [path]           prints a token  segment:offset
    daemon_log.py since TOKEN [path]    prints what was written since the token
    daemon_log.py run [path]            prints the current run
The default path is <repo>/logs/foxburrowd.log, found from this file's place in the tree (never from the
environment).
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Optional

SEGMENT = re.compile(r"^foxburrowd-(\d{8}T\d{6}Z)-(\d{4,})\.log$")
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "logs" / "foxburrowd.log"


class WindowLost(RuntimeError):
    """A segment inside the window was removed before it was read: the window is incomplete."""


def _key(name: str) -> Optional[tuple[str, int]]:
    m = SEGMENT.match(name)
    return (m.group(1), int(m.group(2))) if m else None


@dataclass
class Mark:
    directory: Path
    segment: str            # the marked file's name
    offset: int
    stream: Optional[BinaryIO] = field(default=None, repr=False)

    @property
    def token(self) -> str:
        return f"{self.segment}:{self.offset}"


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
    return Mark(target.parent, target.name, offset, stream)


def mark_from_token(token: str, path: Path | str | None = None) -> Mark:
    segment, _, offset = token.rpartition(":")
    directory = resolve(path).parent
    return Mark(directory, segment, int(offset))


def read_since(m: Mark) -> str:
    """Everything written after the mark, up to the newest segment (by name: the symlink may lag a crash)."""
    if m.stream is not None:
        m.stream.seek(m.offset)
        first = m.stream.read()
    else:
        try:
            with open(m.directory / m.segment, "rb") as f:
                f.seek(m.offset)
                first = f.read()
        except FileNotFoundError:
            raise WindowLost(f"the marked segment {m.segment} was removed before it was read")
    parts = [first]
    start = _key(m.segment)
    if start is not None:
        listed = _segments(m.directory)
        later = [(k, name) for k, name in listed if k > start]
        # Within a run SEQ has no gaps; a run's first segment is 0001. A gap is a removed segment. Removal is
        # oldest first, so while the marked segment is still listed nothing after it can be gone unnoticed; once it
        # was removed too (read through the kept fd), the marked run's later segments may be gone as well, and a
        # following run's 0001 does not prove they never existed.
        if later and not any(name == m.segment for _, name in listed) and later[0][0] != (start[0], start[1] + 1):
            raise WindowLost(f"the marked segment {m.segment} and what followed it in its run were removed before "
                             "they were read")
        expected_run, expected_seq = start
        for k, name in later:
            run, seq = k
            gap = (run == expected_run and seq != expected_seq + 1) or (run != expected_run and seq != 1)
            if gap:
                raise WindowLost(f"segment(s) between {expected_run}-{expected_seq:04d} and {name} were removed "
                                 "before they were read")
            expected_run, expected_seq = run, seq
            with open(m.directory / name, "rb") as f:
                parts.append(f.read())
    return b"".join(parts).decode("utf-8", errors="replace")


def current_run(path: Path | str | None = None) -> str:
    target = resolve(path)
    k = _key(target.name)
    if k is None:
        return target.read_bytes().decode("utf-8", errors="replace")
    newest_run = max(key[0] for key, _ in _segments(target.parent))
    parts = [(target.parent / name).read_bytes() for key, name in _segments(target.parent) if key[0] == newest_run]
    return b"".join(parts).decode("utf-8", errors="replace")


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("mark", "since", "run"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if argv[0] == "mark":
            m = mark(argv[1] if len(argv) > 1 else None)
            print(m.token)
        elif argv[0] == "since":
            if len(argv) < 2:
                print("since needs a token", file=sys.stderr)
                return 2
            sys.stdout.write(read_since(mark_from_token(argv[1], argv[2] if len(argv) > 2 else None)))
        else:
            sys.stdout.write(current_run(argv[1] if len(argv) > 1 else None))
    except WindowLost as e:
        print(f"daemon_log: WINDOW LOST: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
