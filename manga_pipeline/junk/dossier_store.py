"""Dossier, judged_unit, and infill_audit storage (Phase 4.1).

Owns reads, writes, and unnamed-dossier garbage collection for `dossier`, `judged_unit`, and `infill_audit`.
`published_file.junk_dossier` is the 1 authoritative owner of a file's current dossier; `dossier.published_file_id`
is intentionally left NULL in Phase 4 so replace/join/restore never leave a stale pointer.
"""

import json
from typing import TYPE_CHECKING, NamedTuple

from manga_pipeline import db, edit, errors
from manga_pipeline.db import sql

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

KEY_KINDS = ("signature", "wording", "template")
NATURES = ("content", "junk", "contains junk")
DETERMINERS = ("rule", "ml", "claude", "human", "import", "agreement")
RESOLUTIONS = ("removed", "blanked", "infilled", "subtracted", "kept")
AUDIT_ANSWERS = ("ok", "bad")

_DOSSIER_COLS = sql.SQL(
    "id, series_key, chapter_id, published_file_id, content_digest, decided_at, rounds, units,"
    " proposals, natures, resolutions, segment_version, ocr_version, document"
)

# Materialized single-pass set of dossier ids that must be retained (no O(N^2) correlated JSONB scan).
# Note: `previous_values` and `pending_copy` are JSONB columns on `published_file`.
_REFERENCED_CTE = sql.SQL("""WITH referenced AS MATERIALIZED (
    SELECT junk_dossier AS id FROM published_file WHERE junk_dossier IS NOT NULL
    UNION
    SELECT (previous_values->'before'->>'junk_dossier')::bigint
        FROM published_file
        WHERE previous IS NOT NULL AND previous_values IS NOT NULL
            AND previous_values->'before'->>'junk_dossier' IS NOT NULL
    UNION
    SELECT (pending_copy->'values'->>'junk_dossier')::bigint
        FROM published_file
        WHERE pending_copy IS NOT NULL
            AND pending_copy->'values'->>'junk_dossier' IS NOT NULL
    UNION
    SELECT d.id FROM dossier d JOIN chapter c ON c.id = d.chapter_id WHERE c.status <> 'done'
)""")


class JudgedUnitDraft(NamedTuple):
    """1 row to insert into `judged_unit`."""

    unit_no: int
    key_kind: str
    key_value: str
    nature: str
    determiner: str
    decision_id: int | None = None
    rule: str | None = None
    resolution: str | None = None
    note: str | None = None


class InfillAuditDraft(NamedTuple):
    """1 row to insert into `infill_audit`."""

    unit_no: int
    decision_id: int
    images: str


class DossierDraft(NamedTuple):
    """1 completed dossier with its `judged_unit` and `infill_audit` rows."""

    series_key: str
    chapter_id: int | None
    content_digest: str
    decided_at: str
    rounds: int
    units: int
    proposals: int
    natures: dict[str, int]
    resolutions: dict[str, int]
    segment_version: int
    ocr_version: str | None
    document: dict[str, "Json"]
    judged_units: tuple[JudgedUnitDraft, ...] = ()
    infill_audits: tuple[InfillAuditDraft, ...] = ()


class DossierRow(NamedTuple):
    """1 decoded row from `dossier`."""

    id: int
    series_key: str
    chapter_id: int | None
    published_file_id: int | None
    content_digest: str
    decided_at: str
    rounds: int
    units: int
    proposals: int
    natures: dict[str, int]
    resolutions: dict[str, int]
    segment_version: int
    ocr_version: str | None
    document: dict[str, "Json"]


class JudgedUnitRow(NamedTuple):
    """1 decoded row from `judged_unit`."""

    dossier_id: int
    unit_no: int
    series_key: str
    key_kind: str
    key_value: str
    nature: str
    determiner: str
    decision_id: int | None
    rule: str | None
    resolution: str | None
    note: str | None


class InfillAuditRow(NamedTuple):
    """1 decoded row from `infill_audit`."""

    dossier_id: int
    unit_no: int
    decision_id: int
    images: str
    answer: str | None
    audited_at: str | None


class DossierSummary(NamedTuple):
    """Aggregated counts across current dossiers (`published_file.junk_dossier`) of confirmed published files."""

    dossiers: int
    units: int
    proposals: int
    rounds: int
    by_nature_determiner: tuple[tuple[str, str, int], ...]
    by_resolution: tuple[tuple[str, int], ...]
    kept_notes: tuple[tuple[str, int], ...]


def _parse_json_object(raw_text: str, label: str) -> dict[str, "Json"]:
    raw: Json = json.loads(raw_text)
    if not isinstance(raw, dict):
        msg = f"{label} must be a JSON object, got {type(raw).__name__}"
        raise ValueError(msg)
    return raw


def _parse_counts(raw_text: str, label: str) -> dict[str, int]:
    obj = _parse_json_object(raw_text, label)
    out: dict[str, int] = {}
    for k, v in obj.items():
        if type(v) is not int or v < 0:
            msg = f"{label}[{k!r}] must be a non-negative integer, got {v!r}"
            raise ValueError(msg)
        out[k] = v
    return out


def _check_resolution_rules(u: JudgedUnitDraft) -> None:
    if u.decision_id is not None and u.rule is not None:
        msg = "judged_unit cannot carry both decision_id and rule"
        raise ValueError(msg)
    if u.rule is not None and not u.rule:
        msg = "judged_unit.rule must be non-empty when set"
        raise ValueError(msg)
    if (u.determiner == "rule") != (u.rule is not None):
        msg = "judged_unit.rule must be set if and only if determiner == 'rule'"
        raise ValueError(msg)
    if u.nature == "content" and u.resolution is not None:
        msg = f"content judged_unit must have resolution=None, got {u.resolution!r}"
        raise ValueError(msg)
    if u.nature == "junk" and u.resolution is None:
        msg = "junk judged_unit must have a non-null resolution"
        raise ValueError(msg)
    if u.nature == "contains junk" and u.resolution not in (None, "kept"):
        msg = f"contains junk judged_unit resolution must be None or 'kept', got {u.resolution!r}"
        raise ValueError(msg)


def _validate_judged_unit(u: JudgedUnitDraft) -> None:
    if type(u.unit_no) is not int or u.unit_no < 0:
        msg = f"judged_unit.unit_no must be >= 0, got {u.unit_no!r}"
        raise ValueError(msg)
    if u.key_kind not in KEY_KINDS:
        msg = f"judged_unit.key_kind must be one of {KEY_KINDS}, got {u.key_kind!r}"
        raise ValueError(msg)
    if u.nature not in NATURES:
        msg = f"judged_unit.nature must be one of {NATURES}, got {u.nature!r}"
        raise ValueError(msg)
    if u.determiner not in DETERMINERS:
        msg = f"judged_unit.determiner must be one of {DETERMINERS}, got {u.determiner!r}"
        raise ValueError(msg)
    if u.resolution is not None and u.resolution not in RESOLUTIONS:
        msg = f"judged_unit.resolution must be one of {RESOLUTIONS}, got {u.resolution!r}"
        raise ValueError(msg)
    _check_resolution_rules(u)


def _check_nonneg_int(value: int, label: str, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        msg = f"{label} must be >= {minimum}, got {value!r}"
        raise ValueError(msg)


def _validate_counts(counts: dict[str, int], label: str) -> None:
    for k, v in counts.items():
        if type(v) is not int or v < 0:
            msg = f"{label}[{k!r}] must be a non-negative integer, got {v!r}"
            raise ValueError(msg)


def _validate_infill_audits(draft: DossierDraft) -> None:
    by_unit = {u.unit_no: u for u in draft.judged_units}
    for a in draft.infill_audits:
        _check_nonneg_int(a.unit_no, "infill_audit.unit_no")
        if not a.images:
            msg = "infill_audit.images must be non-empty"
            raise ValueError(msg)
        unit = by_unit.get(a.unit_no)
        if unit is None or unit.resolution != "infilled" or unit.decision_id != a.decision_id:
            msg = f"infill_audit unit {a.unit_no} must match an infilled judged_unit with decision_id {a.decision_id}"
            raise ValueError(msg)


def _validate_draft(draft: DossierDraft) -> None:
    if not draft.series_key:
        msg = "dossier.series_key must be non-empty"
        raise ValueError(msg)
    _check_nonneg_int(draft.rounds, "dossier.rounds", minimum=1)
    _check_nonneg_int(draft.units, "dossier.units")
    _check_nonneg_int(draft.proposals, "dossier.proposals")
    _check_nonneg_int(draft.segment_version, "dossier.segment_version", minimum=1)
    _validate_counts(draft.natures, "dossier.natures")
    _validate_counts(draft.resolutions, "dossier.resolutions")
    if "edit" not in draft.document:
        msg = "dossier.document must contain 'edit'"
        raise edit.EditError(msg)
    edit.validate_edit(draft.document["edit"])
    for u in draft.judged_units:
        _validate_judged_unit(u)
    _validate_infill_audits(draft)


def _row_to_dossier(row: db.Row) -> DossierRow:
    doc = _parse_json_object(str(row[13]), "dossier.document")
    return DossierRow(
        id=int(row[0]),
        series_key=str(row[1]),
        chapter_id=None if row[2] is None else int(row[2]),
        published_file_id=None if row[3] is None else int(row[3]),
        content_digest=str(row[4]),
        decided_at=str(row[5]),
        rounds=int(row[6]),
        units=int(row[7]),
        proposals=int(row[8]),
        natures=_parse_counts(str(row[9]), "dossier.natures"),
        resolutions=_parse_counts(str(row[10]), "dossier.resolutions"),
        segment_version=int(row[11]),
        ocr_version=None if row[12] is None else str(row[12]),
        document=doc,
    )


def save_dossier(conn: db.Connection, draft: DossierDraft) -> int:
    """Insert 1 `dossier` row plus its `judged_unit` and `infill_audit` rows in caller's transaction."""
    db.require_transaction(conn, "save_dossier")
    _validate_draft(draft)
    dossier_id = int(
        db.one_row(
            conn,
            """INSERT INTO dossier
                (series_key, chapter_id, published_file_id, content_digest, decided_at, rounds, units,
                 proposals, natures, resolutions, segment_version, ocr_version, document)
            VALUES (%s, %s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id""",
            (
                draft.series_key,
                draft.chapter_id,
                draft.content_digest,
                draft.decided_at,
                draft.rounds,
                draft.units,
                draft.proposals,
                json.dumps(draft.natures),
                json.dumps(draft.resolutions),
                draft.segment_version,
                draft.ocr_version,
                json.dumps(draft.document),
            ),
        )[0]
    )
    if draft.judged_units:
        db.executemany(
            conn,
            """INSERT INTO judged_unit
                (dossier_id, unit_no, series_key, key_kind, key_value, nature, determiner,
                 decision_id, rule, resolution, note)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            [
                (
                    dossier_id,
                    u.unit_no,
                    draft.series_key,
                    u.key_kind,
                    u.key_value,
                    u.nature,
                    u.determiner,
                    u.decision_id,
                    u.rule,
                    u.resolution,
                    u.note,
                )
                for u in draft.judged_units
            ],
        )
    if draft.infill_audits:
        db.executemany(
            conn,
            """INSERT INTO infill_audit (dossier_id, unit_no, decision_id, images)
            VALUES (%s, %s, %s, %s)""",
            [(dossier_id, a.unit_no, a.decision_id, a.images) for a in draft.infill_audits],
        )
    return dossier_id


def load_dossier(conn: db.Connection, dossier_id: int) -> DossierRow | None:
    """Return the decoded `DossierRow` for `dossier_id`, or None."""
    query = sql.SQL("SELECT {cols} FROM dossier WHERE id = %s").format(cols=_DOSSIER_COLS)
    row = conn.execute(query, (dossier_id,)).fetchone()
    return None if row is None else _row_to_dossier(row)


def latest_for_chapter(conn: db.Connection, chapter_id: int) -> DossierRow | None:
    """Return the newest `DossierRow` naming `chapter_id`, or None."""
    query = sql.SQL("SELECT {cols} FROM dossier WHERE chapter_id = %s ORDER BY id DESC LIMIT 1").format(
        cols=_DOSSIER_COLS
    )
    row = conn.execute(query, (chapter_id,)).fetchone()
    return None if row is None else _row_to_dossier(row)


def edit_for_chapter(conn: db.Connection, chapter_id: int) -> edit.Edit | None:
    """Return the validated `Edit` from `chapter_id`'s newest dossier, or None when no dossier exists."""
    row = latest_for_chapter(conn, chapter_id)
    if row is None:
        return None
    if "edit" not in row.document:
        msg = f"dossier {row.id} for chapter {chapter_id} has no 'edit' key"
        raise edit.EditError(msg)
    return edit.validate_edit(row.document["edit"])


def load_judged_units(conn: db.Connection, dossier_id: int) -> list[JudgedUnitRow]:
    """Return all `judged_unit` rows for `dossier_id`, ordered by `unit_no`."""
    rows = conn.execute(
        """SELECT dossier_id, unit_no, series_key, key_kind, key_value, nature, determiner,
                  decision_id, rule, resolution, note
        FROM judged_unit WHERE dossier_id = %s ORDER BY unit_no""",
        (dossier_id,),
    ).fetchall()
    return [
        JudgedUnitRow(
            dossier_id=int(r[0]),
            unit_no=int(r[1]),
            series_key=str(r[2]),
            key_kind=str(r[3]),
            key_value=str(r[4]),
            nature=str(r[5]),
            determiner=str(r[6]),
            decision_id=None if r[7] is None else int(r[7]),
            rule=None if r[8] is None else str(r[8]),
            resolution=None if r[9] is None else str(r[9]),
            note=None if r[10] is None else str(r[10]),
        )
        for r in rows
    ]


def load_infill_audits(conn: db.Connection, dossier_id: int) -> list[InfillAuditRow]:
    """Return all `infill_audit` rows for `dossier_id`, ordered by `unit_no`."""
    rows = conn.execute(
        """SELECT dossier_id, unit_no, decision_id, images, answer, audited_at
        FROM infill_audit WHERE dossier_id = %s ORDER BY unit_no""",
        (dossier_id,),
    ).fetchall()
    return [
        InfillAuditRow(
            dossier_id=int(r[0]),
            unit_no=int(r[1]),
            decision_id=int(r[2]),
            images=str(r[3]),
            answer=None if r[4] is None else str(r[4]),
            audited_at=None if r[5] is None else str(r[5]),
        )
        for r in rows
    ]


def open_infill_audits(conn: db.Connection) -> list[tuple[int, InfillAuditRow]]:
    """Return `(published_file_id, audit)` for unanswered `infill_audit` rows on confirmed files' current dossiers."""
    files = conn.execute(
        """SELECT pf.id, pf.junk_dossier FROM published_file pf
        WHERE pf.state = 'confirmed' AND pf.junk_dossier IS NOT NULL
          AND EXISTS (SELECT 1 FROM infill_audit a WHERE a.dossier_id = pf.junk_dossier AND a.answer IS NULL)
        ORDER BY pf.id"""
    ).fetchall()
    out: list[tuple[int, InfillAuditRow]] = []
    for pf_id, dossier_id in files:
        out.extend((int(pf_id), row) for row in load_infill_audits(conn, int(dossier_id)) if row.answer is None)
    return out


def answer_infill_audit(
    conn: db.Connection,
    dossier_id: int,
    unit_no: int,
    answer: str,
    at: str,
) -> InfillAuditRow:
    """Record `answer` (`'ok'` or `'bad'`) and `at` on an unanswered `infill_audit` row in caller's transaction."""
    db.require_transaction(conn, "answer_infill_audit")
    if answer not in AUDIT_ANSWERS:
        msg = f"infill audit answer must be one of {AUDIT_ANSWERS}, got {answer!r}"
        raise ValueError(msg)
    row = conn.execute(
        """SELECT dossier_id, unit_no, decision_id, images, answer, audited_at
        FROM infill_audit WHERE dossier_id = %s AND unit_no = %s""",
        (dossier_id, unit_no),
    ).fetchone()
    if row is None:
        msg = f"no infill audit for dossier {dossier_id} unit {unit_no}"
        raise errors.Refused(msg)
    if row[4] is not None:
        msg = f"infill audit for dossier {dossier_id} unit {unit_no} is already answered ({row[4]})"
        raise errors.Refused(msg)
    conn.execute(
        "UPDATE infill_audit SET answer = %s, audited_at = %s WHERE dossier_id = %s AND unit_no = %s",
        (answer, at, dossier_id, unit_no),
    )
    return InfillAuditRow(
        dossier_id=int(row[0]),
        unit_no=int(row[1]),
        decision_id=int(row[2]),
        images=str(row[3]),
        answer=answer,
        audited_at=at,
    )


def phase_summary(conn: db.Connection) -> DossierSummary:
    """Return aggregated dossier and `judged_unit` counts over confirmed files' distinct current dossiers.

    Aggregates `(nature, determiner)` from `judged_unit` joined through `published_file.junk_dossier`
    (not `dossier.natures`, which omits determiner).
    """
    totals = db.one_row(
        conn,
        """WITH cur AS MATERIALIZED (
            SELECT DISTINCT pf.junk_dossier AS id FROM published_file pf
            WHERE pf.state = 'confirmed' AND pf.junk_dossier IS NOT NULL
        )
        SELECT count(*), coalesce(sum(d.units), 0), coalesce(sum(d.proposals), 0), coalesce(sum(d.rounds), 0)
        FROM cur JOIN dossier d ON d.id = cur.id""",
    )
    natures = tuple(
        (str(n), str(det), int(c))
        for n, det, c in conn.execute(
            """WITH cur AS MATERIALIZED (
                SELECT DISTINCT pf.junk_dossier AS id FROM published_file pf
                WHERE pf.state = 'confirmed' AND pf.junk_dossier IS NOT NULL
            )
            SELECT ju.nature, ju.determiner, count(*)
            FROM cur JOIN judged_unit ju ON ju.dossier_id = cur.id
            GROUP BY ju.nature, ju.determiner
            ORDER BY ju.nature, ju.determiner"""
        ).fetchall()
    )
    resolutions = tuple(
        (str(res), int(c))
        for res, c in conn.execute(
            """WITH cur AS MATERIALIZED (
                SELECT DISTINCT pf.junk_dossier AS id FROM published_file pf
                WHERE pf.state = 'confirmed' AND pf.junk_dossier IS NOT NULL
            )
            SELECT ju.resolution, count(*)
            FROM cur JOIN judged_unit ju ON ju.dossier_id = cur.id
            WHERE ju.resolution IS NOT NULL
            GROUP BY ju.resolution
            ORDER BY ju.resolution"""
        ).fetchall()
    )
    kept_notes = tuple(
        (str(note), int(c))
        for note, c in conn.execute(
            """WITH cur AS MATERIALIZED (
                SELECT DISTINCT pf.junk_dossier AS id FROM published_file pf
                WHERE pf.state = 'confirmed' AND pf.junk_dossier IS NOT NULL
            )
            SELECT ju.note, count(*)
            FROM cur JOIN judged_unit ju ON ju.dossier_id = cur.id
            WHERE ju.resolution = 'kept' AND ju.note IS NOT NULL
            GROUP BY ju.note
            ORDER BY count(*) DESC, ju.note"""
        ).fetchall()
    )
    return DossierSummary(
        dossiers=int(totals[0]),
        units=int(totals[1]),
        proposals=int(totals[2]),
        rounds=int(totals[3]),
        by_nature_determiner=natures,
        by_resolution=resolutions,
        kept_notes=kept_notes,
    )


def delete_unnamed(conn: db.Connection) -> list[str]:
    """Delete dossiers referenced by no published file, previous version, pending copy, or open chapter.

    Runs 2 statements inside the caller's transaction: first collects `infill_audit.images` for unnamed dossiers,
    then deletes those dossiers (cascading `judged_unit` and `infill_audit`). Returns the audit image folders so the
    caller removes them from disk after commit.
    """
    db.require_transaction(conn, "delete_unnamed")
    images = [
        str(r[0])
        for r in conn.execute(
            sql.SQL(
                """{cte}
                SELECT a.images FROM infill_audit a
                WHERE NOT EXISTS (SELECT 1 FROM referenced r WHERE r.id = a.dossier_id)"""
            ).format(cte=_REFERENCED_CTE)
        ).fetchall()
    ]
    conn.execute(
        sql.SQL(
            """{cte}
            DELETE FROM dossier d
            WHERE NOT EXISTS (SELECT 1 FROM referenced r WHERE r.id = d.id)"""
        ).format(cte=_REFERENCED_CTE)
    )
    return images
