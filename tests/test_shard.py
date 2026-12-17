"""Test shards (SPEC "Tests"): `--shard I/N` splits the suite into N disjoint parts that together are all of it."""

import argparse

import pytest

from tests.shard import in_shard, parse_shard
from tests.timing import budget

IDS = [f"tests/test_{f}.py::test_{t}[{p}]" for f in range(7) for t in range(9) for p in ("a", "b", "c")]


@budget(load="pure")
@pytest.mark.parametrize("count", range(1, 7))
def test_shards_partition_the_tests(count):
    for nodeid in IDS:
        shards = [index for index in range(1, count + 1) if in_shard(nodeid, index, count)]
        assert len(shards) == 1, f"{nodeid} must be in exactly 1 of {count} shards, is in {shards}"
    for index in range(1, count + 1):
        assert any(in_shard(nodeid, index, count) for nodeid in IDS), f"shard {index} of {count} holds no test"


@budget(load="pure")
def test_a_shard_reads_index_and_count():
    assert parse_shard("2/4") == (2, 4), "I/N reads as (I, N)"


@budget(load="pure")
@pytest.mark.parametrize("text", ["0/4", "5/4", "4", "a/b", "1/0", "1/", "/4", "-1/4", "1/4/2"])
def test_a_malformed_shard_is_a_usage_error(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_shard(text)
