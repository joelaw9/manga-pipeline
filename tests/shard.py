"""Test shards (SPEC "Tests"): `--shard I/N` runs the I-th of N disjoint parts of the suite, for CI's parallel jobs.

A test's shard is the crc32 of its node id, never `hash()`: that is salted per process, and every xdist worker must
select the same tests.
"""

import argparse
import zlib


def parse_shard(text: str) -> tuple[int, int]:
    """Return (index, count) from `I/N` with 1 <= I <= N; anything else is a usage error."""
    index, sep, count = text.partition("/")
    if not sep or not index.isdecimal() or not count.isdecimal() or not 1 <= int(index) <= int(count):
        msg = f"--shard takes I/N with 1 <= I <= N, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return int(index), int(count)


def in_shard(nodeid: str, index: int, count: int) -> bool:
    """Return whether the test with this node id is in shard `index` of `count` (1-based)."""
    return zlib.crc32(nodeid.encode()) % count == index - 1
import os
