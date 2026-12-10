"""`junk offer` (SPEC "Junk decisions", Units and Decision commands): a person offers any page of a page chapter.

The offer is a junk_offer row (chapter, page, the chapter's content digest), read by the junk scan (stages/junk.offers):
the page becomes a unit decided by page decisions only, while undecided a `page` candidate that no review lists, which
the person decides with `junk decide`. Offering or withdrawing deletes the chapter's junk scan, so it is scanned again.
Database only: the checks read the page's measures (`page` rows, after validate); what they cannot see yet, the scan
checks (chapter_scan.offer_problems).
"""

from collections.abc import Iterable

from manga_pipeline import db, strip, workflow
from manga_pipeline.junk import candidates, review, store

STAGES = ("discover", "validate", "junk")  # a chapter is offered on before its junk is done


DRY_RUN = "dry run: nothing written"


def offer(conn: db.Connection, chapter_id: int, page: int, review_limit: int, *, dry_run: bool) -> list[str]:
    """Record a person's offer of page `page` of a chapter, in 1 transaction; its lines.

    workflow.Refused, writing nothing, when it does not apply (SPEC "Junk decisions", Decision commands).
    review_limit: junk.review_limit (a candidate past it holds its chapter). dry_run: every check, the same lines,
    nothing written; conn is then a read-only connection (db.read_only), read in 1 snapshot.
    """
    _check_page(chapter_id, page)
    with conn.transaction() if dry_run else db.transaction(conn):
        chapter = _chapter(conn, chapter_id)
        if not chapter["content_digest"]:
            msg = f"chapter {chapter_id} has no content digest yet: offer once discover has read it"
            raise workflow.Refused(msg)
        series = db.one_row(
            conn,
            """SELECT s.id, s.rules_key, sc.layout FROM series s
            LEFT JOIN series_conversion sc ON sc.series_id = s.id WHERE s.id = %s""",
            (chapter["series_id"],),
        )
        held = _held(conn, chapter_id, page)
        if held is not None and held["content_digest"] == chapter["content_digest"]:
            msg = f"chapter {chapter_id}: page {page} is offered already"
            raise workflow.Refused(msg)
        if series["layout"] == "strip":
            msg = f"chapter {chapter_id}: its series is a strip: junk cut cuts strips"
            raise workflow.Refused(msg)
        lines = [f"chapter {chapter_id}: page {page} offered"]
        if held is not None:  # made for another download: the scan ignores it
            lines.append("it replaces an offer of the page made for another download")
        lines += [*_page_lines(conn, chapter, series, page, review_limit), _next_step(conn, chapter)]
        if dry_run:
            return [*lines, DRY_RUN]
        record(conn, chapter_id, [page], chapter["content_digest"])
    return lines


def record(conn: db.Connection, chapter_id: int, pages: Iterable[int], digest: str) -> None:
    """Write the offers of `pages` of a chapter for content digest `digest`, in the caller's transaction.

    An offer of a page made for another download is replaced; the chapter's junk scan is deleted (scanned again).
    `rewrite rebuild --offer` calls it as it inserts its chapter (conversions.rebuild).
    """
    at = db.now(conn)
    for page in pages:
        conn.execute(
            """INSERT INTO junk_offer (chapter_id, page, content_digest, offered_at) VALUES (%s, %s, %s, %s)
            ON CONFLICT (chapter_id, page) DO UPDATE
            SET content_digest = excluded.content_digest, offered_at = excluded.offered_at""",
            (chapter_id, page, digest, at),
        )
    _rescan(conn, chapter_id)


def series_layout(conn: db.Connection, series_id: int) -> str | None:
    """Return the series' stored layout (series_conversion), None when none is stored."""
    row = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    return None if row is None else row["layout"]


def withdraw(conn: db.Connection, chapter_id: int, page: int, *, dry_run: bool) -> list[str]:
    """Delete a person's offer of page `page` of a chapter, in 1 transaction; its lines (dry_run: as for offer)."""
    _check_page(chapter_id, page)
    with conn.transaction() if dry_run else db.transaction(conn):
        chapter = _chapter(conn, chapter_id)
        if _held(conn, chapter_id, page) is None:
            msg = f"chapter {chapter_id}: page {page} is not offered"
            raise workflow.Refused(msg)
        lines = [f"chapter {chapter_id}: page {page} withdrawn", _next_step(conn, chapter)]
        if dry_run:
            return [*lines, DRY_RUN]
        conn.execute("DELETE FROM junk_offer WHERE chapter_id = %s AND page = %s", (chapter_id, page))
        _rescan(conn, chapter_id)
    return lines


def _check_page(chapter_id: int, page: int) -> None:
    if page < 0:
        msg = f"chapter {chapter_id}: page {page} out of range (pages count from 0)"
        raise workflow.Refused(msg)


def _held(conn: db.Connection, chapter_id: int, page: int) -> db.Row | None:
    """Return the page's offer row (its content digest), or None."""
    return conn.execute(
        "SELECT content_digest FROM junk_offer WHERE chapter_id = %s AND page = %s", (chapter_id, page)
    ).fetchone()


def _rescan(conn: db.Connection, chapter_id: int) -> None:
    """Delete the chapter's junk scan: it is scanned again with the offers."""
    conn.execute("DELETE FROM junk_scan WHERE chapter_id = %s", (chapter_id,))


def _chapter(conn: db.Connection, chapter_id: int) -> db.Row:
    """Return the chapter an offer may name or withdraw from: before its junk is done, not deciding junk."""
    chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
    if chapter is None:
        msg = f"no chapter {chapter_id}"
        raise workflow.Refused(msg)
    if chapter["stage"] not in STAGES or chapter["status"] == "done":
        msg = f"chapter {chapter_id} is {chapter['status']} at {chapter['stage']}: past junk (rewrite rebuild its file)"
        raise workflow.Refused(msg)
    if chapter["stage"] == "junk" and chapter["status"] == "claimed":
        msg = f"chapter {chapter_id} is claimed at junk (it may be deciding): try again"
        raise workflow.Refused(msg)
    return chapter


def _page_lines(conn: db.Connection, chapter: db.Row, series: db.Row, page: int, review_limit: int) -> list[str]:
    """Return what the page's measures say of the offer; Refused for a page that can be no unit, or a kept one.

    Before validate the chapter has no measures: the scan checks the page.
    """
    rows = conn.execute(
        "SELECT page_index, name, junk_signature FROM page WHERE chapter_id = %s ORDER BY page_index",
        (chapter["id"],),
    ).fetchall()
    if not rows:
        return ["not measured yet: its junk scan checks the page"]
    names = [r["name"] for r in rows]
    if page >= len(names):
        msg = f"chapter {chapter['id']}: page {page} out of range (0..{len(names) - 1})"
        raise workflow.Refused(msg)
    if page not in strip.content_indexes(names):
        msg = f"chapter {chapter['id']}: page {page} is a cover page, never junk-checked"
        raise workflow.Refused(msg)
    sig = rows[page]["junk_signature"]
    if sig is None or store.unsignable("page", sig):
        msg = f"chapter {chapter['id']}: page {page} is uniform or unsignable: no decision can be written on it"
        raise workflow.Refused(msg)
    if not series["rules_key"]:
        msg = f"chapter {chapter['id']}: series {series['id']} has no folder yet: offer once it is admitted"
        raise workflow.Refused(msg)
    decisions = store.Decisions(conn, store.series_key(series))
    parsed = store.parse_key("page", sig)
    deciding = decisions.decide("page", parsed)
    if deciding is not None and deciding["verdict"] == "keep":
        msg = f"chapter {chapter['id']}: page {page} is kept: {review.covered_text(deciding, series['rules_key'])}"
        raise workflow.Refused(msg)
    if deciding is not None:
        return [f"decision {deciding['id']} (junk) drops it: no candidate needed"]
    found = candidates.find(conn, decisions, "page", sig)
    if found is None:
        return ["its scan offers it as a page candidate (decide it with junk decide ID junk|keep)"]
    holds = found["verdict"] == "unsure" or candidates.stuck(found, review_limit)
    held = " (it holds the chapter: decide it first)" if holds else ""
    return [f"it joins page candidate {found['id']}{held}"]


def _next_step(conn: db.Connection, chapter: db.Row) -> str:
    """Return what happens to the chapter next."""
    if chapter["status"] == "needs_human":
        return "next: the chapter is needs_human: retry it (a candidate holding it is decided first)"
    if conn.execute("SELECT 1 FROM junk_scan WHERE chapter_id = %s", (chapter["id"],)).fetchone() is None:
        return "next: process scans it with the offers"
    return "next: its junk scan is deleted; process scans it again with the offers"
