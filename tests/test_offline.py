"""Tests never open a network connection (SPEC "Tests"): conftest's guard refuses connects and non-loopback DNS."""

import socket
from contextlib import closing

import pytest

from manga_pipeline import db, workflow

from tests.builders import add_chapter, add_series, site_cfg
from tests.conftest import NetworkBlockedError
from tests.timing import budget


@budget(load="pure")
def test_network_connection_is_refused():
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("192.0.2.1", 80), timeout=1)  # TEST-NET-1: never routed


@budget(load="pure")
def test_connect_ex_and_non_loopback_dns_are_refused():
    """M28 + T16: connect_ex and non-loopback getaddrinfo/gethostbyname raise NetworkBlockedError."""
    with socket.socket() as sock, pytest.raises(NetworkBlockedError):
        sock.connect_ex(("192.0.2.1", 80))
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.invalid", 443)
    with pytest.raises(NetworkBlockedError):
        socket.gethostbyname("example.invalid")


@budget(load="db")
def test_network_blocked_error_escapes_workflow_work(tmp_path):
    """M28: NetworkBlockedError inherits from BaseException so workflow.work never swallows it."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(conn, sid, "c1", "junk", number=1)
        ctx = workflow.context(cfg, conn, "process")
        chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET status = 'claimed', claimed_by = %s, claim_count = 1 WHERE id = %s",
                (ctx.owner, cid),
            )
            chapter = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))

        def leaky_stage(_ctx, _ch):
            socket.getaddrinfo("example.invalid", 443)
            return workflow.Done()

        with pytest.raises(NetworkBlockedError):
            workflow.work(ctx, chapter, leaky_stage)
