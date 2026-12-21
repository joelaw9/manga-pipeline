"""`junk offer` (Phase 5.1; junk-redesign-spec "Units", "What is stored", D18): person-named regions in both layouts.

Stores offers in the redesigned `offer` table (`region` JSON: `{"kind": "page"}` or `{"kind": "rows", "start": s,
"end": e}` in native page pixels). Supports both `pages` and `strip` chapters. Offering or withdrawing deletes the
chapter's open scans (`junk_scan` and `scan`) so the next process run evaluates the updated offers.

Temporary `# LEGACY (drop in PR 5.2 with band_cut.py)` shims (`held_offer`, `write_offer`) keep `band_cut.py` working
on `junk_offer` until PR 5.2 deletes `band_cut.py`.
"""

import json
from typing import TYPE_CHECKING, Literal, NamedTuple

from manga_pipeline import db, images, strip, workflow
from manga_pipeline.junk import decision_store, page_units, question_store

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

STAGES = ("discover", "validate", "junk")
DRY_RUN = "dry run: nothing written"
_RANGE_SEP = ":"


class OfferRegion(NamedTuple):
    """1 offered region on a chapter page (`page` whole, or native pixel rows `[start, end)`)."""

    kind: Literal["page", "rows"]
    start: int | None = None
    end: int | None = None


WHOLE_PAGE = OfferRegion("page")


class OfferRow(NamedTuple):
    """1 row of the redesigned `offer` table with `region` decoded."""

    id: int
    chapter_id: int | None
    published_file_id: int | None
    content_digest: str
    page: int
    region: OfferRegion
    offered_at: str


def parse_range(token: str) -> OfferRegion:
    """Parse a `START:END` native-pixel row range into an `OfferRegion`; `workflow.Refused` on bad input."""
    start_s, sep, end_s = token.partition(_RANGE_SEP)
    if not sep or not start_s.isdecimal() or not end_s.isdecimal():
        msg = f"offer range must be START:END (non-negative whole numbers), got {token!r}"
        raise workflow.Refused(msg)
    start, end = int(start_s), int(end_s)
    if start >= end:
        msg = f"offer range must have START < END, got {start}:{end}"
        raise workflow.Refused(msg)
    return OfferRegion("rows", start, end)


def _parse_region(raw_text: str) -> OfferRegion:
    raw: Json = json.loads(raw_text)
    if not isinstance(raw, dict):
        msg = f"offer.region must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    kind = raw.get("kind")
    if kind == "page":
        return OfferRegion("page")
    if kind == "rows":
        start, end = raw.get("start"), raw.get("end")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or not (0 <= start < end)
        ):
            msg = f"offer.region rows must have 0 <= start < end ints, got {raw!r}"
            raise ValueError(msg)
        return OfferRegion("rows", start, end)
    msg = f"offer.region.kind must be 'page' or 'rows', got {kind!r}"
    raise ValueError(msg)


def _region_json(region: OfferRegion) -> str:
    if region.kind == "page":
        return json.dumps({"kind": "page"})
    if region.start is None or region.end is None or not (0 <= region.start < region.end):
        msg = f"invalid rows offer region: {region!r}"
        raise ValueError(msg)
    return json.dumps({"kind": "rows", "start": region.start, "end": region.end})


def _region_label(region: OfferRegion) -> str:
    return "whole page" if region.kind == "page" else f"rows {region.start}:{region.end}"


def _row_from_db(raw: db.Row) -> OfferRow:
    return OfferRow(
        id=int(raw[0]),
        chapter_id=None if raw[1] is None else int(raw[1]),
        published_file_id=None if raw[2] is None else int(raw[2]),
        content_digest=str(raw[3]),
        page=int(raw[4]),
        region=_parse_region(str(raw[5])),
        offered_at=str(raw[6]),
    )


def chapter_offers(conn: db.Connection, chapter_id: int, content_digest: str) -> list[OfferRow]:
    """Return active `offer` rows for `chapter_id` matching `content_digest`, ordered by id."""
    rows = conn.execute(
        """SELECT id, chapter_id, published_file_id, content_digest, page, region, offered_at
        FROM offer WHERE chapter_id = %s AND content_digest = %s ORDER BY id""",
        (chapter_id, content_digest),
    ).fetchall()
    return [_row_from_db(r) for r in rows]


def _page_offers(conn: db.Connection, chapter_id: int, page: int) -> list[OfferRow]:
    rows = conn.execute(
        """SELECT id, chapter_id, published_file_id, content_digest, page, region, offered_at
        FROM offer WHERE chapter_id = %s AND page = %s ORDER BY id""",
        (chapter_id, page),
    ).fetchall()
    return [_row_from_db(r) for r in rows]


class OfferOptions(NamedTuple):
    """Options for `offer`: optional region (`WHOLE_PAGE` default) and `dry_run`."""

    region: OfferRegion = WHOLE_PAGE
    dry_run: bool = False


def offer(
    conn: db.Connection,
    chapter_id: int,
    page: int,
    review_limit: int,
    opts: OfferOptions | None = None,
) -> list[str]:
    """Record a person's offer of `region` on `page` of a chapter (both layouts), in 1 transaction."""
    region, dry_run = opts if opts is not None else OfferOptions()
    _check_page(chapter_id, page)
    if region.kind == "rows" and (region.start is None or region.end is None or not (0 <= region.start < region.end)):
        msg = f"chapter {chapter_id}: invalid row range {region!r}"
        raise workflow.Refused(msg)
    with conn.transaction() if dry_run else db.transaction(conn):
        chapter = chapter_for_offer(conn, chapter_id)
        series = db.one_row(
            conn,
            """SELECT s.id, s.rules_key, sc.layout FROM series s
            LEFT JOIN series_conversion sc ON sc.series_id = s.id WHERE s.id = %s""",
            (chapter["series_id"],),
        )
        existing = _page_offers(conn, chapter_id, page)
        same_digest = [o for o in existing if o.content_digest == chapter["content_digest"]]
        stale = [o for o in existing if o.content_digest != chapter["content_digest"]]
        for o in same_digest:
            if o.region == region:
                msg = f"chapter {chapter_id}: page {page} ({_region_label(region)}) is offered already"
                raise workflow.Refused(msg)
            if region.kind == "rows" and o.region.kind == "page":
                msg = f"chapter {chapter_id}: page {page} is already offered whole"
                raise workflow.Refused(msg)
        lines = [f"chapter {chapter_id}: page {page} ({_region_label(region)}) offered"]
        replaced_rows = [o for o in same_digest if region.kind == "page" and o.region.kind == "rows"]
        if replaced_rows:
            lines.append(f"it replaces {len(replaced_rows)} row offer(s) on the page")
        if stale:
            lines.append(f"it replaces {len(stale)} offer(s) made for another download")
        lines += [*_page_lines(conn, chapter, series, (page, region, review_limit)), _next_step(conn, chapter)]
        if dry_run:
            return [*lines, DRY_RUN]
        if stale:
            conn.execute("DELETE FROM offer WHERE id = ANY(%s)", ([o.id for o in stale],))
        if replaced_rows:
            conn.execute("DELETE FROM offer WHERE id = ANY(%s)", ([o.id for o in replaced_rows],))
        write_page_offer(conn, chapter_id, chapter["content_digest"], page, region)
        rescan(conn, chapter_id)
    return lines


def withdraw(
    conn: db.Connection,
    chapter_id: int,
    page: int,
    *,
    region: OfferRegion | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Delete matching offer row(s) on `page` of a chapter (or all offers on `page` when `region` is None)."""
    _check_page(chapter_id, page)
    with conn.transaction() if dry_run else db.transaction(conn):
        chapter = chapter_for_offer(conn, chapter_id, withdraw=True)
        existing = _page_offers(conn, chapter_id, page)
        targets = existing if region is None else [o for o in existing if o.region == region]
        if not targets:
            detail = "" if region is None else f" ({_region_label(region)})"
            msg = f"chapter {chapter_id}: page {page}{detail} is not offered"
            raise workflow.Refused(msg)
        what = f"withdrawn ({len(targets)} offer(s))" if region is None else f"withdrawn ({_region_label(region)})"
        lines = [f"chapter {chapter_id}: page {page} {what}", _next_step(conn, chapter)]
        if dry_run:
            return [*lines, DRY_RUN]
        conn.execute("DELETE FROM offer WHERE id = ANY(%s)", ([o.id for o in targets],))
        rescan(conn, chapter_id)
    return lines


def _check_page(chapter_id: int, page: int) -> None:
    if page < 0:
        msg = f"chapter {chapter_id}: page {page} out of range (pages count from 0)"
        raise workflow.Refused(msg)


def write_page_offer(
    conn: db.Connection,
    chapter_id: int,
    digest: str,
    page: int,
    region: OfferRegion = WHOLE_PAGE,
) -> int:
    """Insert 1 row into `offer` for `(chapter_id, page, digest, region)` and return its id."""
    db.require_transaction(conn, "write_page_offer")
    return int(
        db.one_row(
            conn,
            """INSERT INTO offer (chapter_id, content_digest, page, region, offered_at)
            VALUES (%s, %s, %s, %s, %s) RETURNING id""",
            (chapter_id, digest, page, _region_json(region), db.now(conn)),
        )[0]
    )


def rescan(conn: db.Connection, chapter_id: int) -> None:
    """Delete the chapter's open scans so it is scanned again with the updated offers."""
    conn.execute("DELETE FROM junk_scan WHERE chapter_id = %s", (chapter_id,))
    conn.execute("DELETE FROM scan WHERE chapter_id = %s", (chapter_id,))


def chapter_for_offer(conn: db.Connection, chapter_id: int, *, withdraw: bool = False) -> db.Row:
    """Return the chapter an offer may name: before its junk is done, with a content digest, not claimed at junk."""
    chapter = conn.execute("SELECT * FROM chapter WHERE id = %s", (chapter_id,)).fetchone()
    if chapter is None:
        msg = f"no chapter {chapter_id}"
        raise workflow.Refused(msg)
    if chapter["stage"] not in STAGES or chapter["status"] == "done":
        msg = f"chapter {chapter_id} is {chapter['status']} at {chapter['stage']}: past junk (rewrite rebuild its file)"
        raise workflow.Refused(msg)
    if not withdraw and not chapter["content_digest"]:
        msg = f"chapter {chapter_id} has no content digest yet: offer once discover has read it"
        raise workflow.Refused(msg)
    if chapter["stage"] == "junk" and chapter["status"] == "claimed":
        msg = f"chapter {chapter_id} is claimed at junk (it may be deciding): try again"
        raise workflow.Refused(msg)
    return chapter


def _page_lines(
    conn: db.Connection,
    chapter: db.Row,
    series: db.Row,
    target: tuple[int, OfferRegion, int],
) -> list[str]:
    """Return what stored page measures and decisions say of the offer (D18 accepts stored `content`)."""
    page, region, review_limit = target
    rows = conn.execute(
        "SELECT page_index, name, height, junk_signature FROM page WHERE chapter_id = %s ORDER BY page_index",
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
    if region.kind == "rows":
        page_h = rows[page]["height"]
        if page_h is not None and region.end is not None and region.end > int(page_h):
            msg = f"chapter {chapter['id']}: page {page} rows {region.start}:{region.end} exceed height {page_h}"
            raise workflow.Refused(msg)
        return ["its junk scan evaluates the offered rows as a block"]
    return _whole_page_lines(conn, series, rows[page]["junk_signature"], (chapter["id"], page, review_limit))


def _whole_page_lines(
    conn: db.Connection,
    series: db.Row,
    sig_text: object,
    target: tuple[int, int, int],
) -> list[str]:
    chapter_id, page, review_limit = target
    if sig_text is None:
        msg = f"chapter {chapter_id}: page {page} is uniform or unsignable: no decision can be written on it"
        raise workflow.Refused(msg)
    sig = images.sig_from_str(str(sig_text))
    if images.unsignable(sig):
        msg = f"chapter {chapter_id}: page {page} is uniform or unsignable: no decision can be written on it"
        raise workflow.Refused(msg)
    if not series["rules_key"]:
        msg = f"chapter {chapter_id}: series {series['id']} has no folder yet: offer once it is admitted"
        raise workflow.Refused(msg)
    unit_kind = "block" if series["layout"] == "strip" else "leaf"
    decisions = decision_store.Decisions(conn, decision_store.series_key(series))
    deciding = decisions.decide_unit(unit_kind, sig=sig)
    if deciding is not None and deciding.row.nature == "content":
        return [
            (
                f"decision {deciding.row.id} (content) currently covers it: "
                "its junk scan opens an unsure offered question (needs_human, D18)"
            )
        ]
    if deciding is not None and deciding.row.nature == "junk":
        return [f"decision {deciding.row.id} (junk) removes it: no question needed"]
    found = question_store.find_open(conn, decision_store.series_key(series), "signature", str(sig_text))
    if found is None:
        return ["its junk scan opens it as a question"]
    holds = found.unsure or found.reviews >= review_limit
    held = " (it holds the chapter: decide it first)" if holds else ""
    return [f"it joins question {found.id}{held}"]


def _next_step(conn: db.Connection, chapter: db.Row) -> str:
    """Return what happens to the chapter next."""
    if chapter["status"] == "needs_human":
        return "next: the chapter is needs_human: retry it (a question holding it is decided first)"
    if conn.execute("SELECT 1 FROM scan WHERE chapter_id = %s", (chapter["id"],)).fetchone() is None:
        return "next: process scans it with the offers"
    return "next: its scan is deleted; process scans it again with the offers"


def series_layout(conn: db.Connection, series_id: int) -> str | None:
    """Return the series' stored layout (series_conversion), None when none is stored."""
    row = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (series_id,)).fetchone()
    return None if row is None else row["layout"]


# ================================================================ LEGACY (drop in PR 5.2 with band_cut.py)


def held_offer(conn: db.Connection, chapter_id: int, page: int) -> db.Row | None:
    """LEGACY (drop in PR 5.2 with band_cut.py): return a page's legacy `junk_offer` row, or None."""
    return conn.execute(
        "SELECT content_digest, band_where, band_at FROM junk_offer WHERE chapter_id = %s AND page = %s",
        (chapter_id, page),
    ).fetchone()


def write_offer(conn: db.Connection, chapter: db.Row, page: int, band: page_units.BandOffer | None) -> None:
    """LEGACY (drop in PR 5.2 with band_cut.py): upsert a page's legacy `junk_offer` row."""
    where, at = (None, None) if band is None else (band.where, band.at)
    conn.execute(
        """INSERT INTO junk_offer (chapter_id, page, content_digest, offered_at, band_where, band_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (chapter_id, page) DO UPDATE
        SET content_digest = excluded.content_digest, offered_at = excluded.offered_at,
            band_where = excluded.band_where, band_at = excluded.band_at""",
        (chapter["id"], page, chapter["content_digest"], db.now(conn), where, at),
    )
