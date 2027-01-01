"""The non-junk checks run around the junk stage (chapter_checks.py; SPEC "Chapter stages").

Drives every check's branches through `process.STAGES["junk"]` and `process.wait_pass`, verifies transaction hook
ordering on `after_junk`, confirms direct `workflow.work(..., junk.run)` fails fast on `Finished`, and checks that
`stages/junk.py` imports none of the non-junk check modules.
"""

import ast
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from manga_pipeline import (
    chapter_checks,
    config,
    db,
    edit,
    handled,
    intake,
    library_copy,
    notices,
    process,
    workflow,
)
from manga_pipeline.stages import junk as junk_stage

from tests import builders
from tests.timing import budget
from tests.world import World, cbz


def _stub_chapter(**overrides):
    base = {
        "id": 7,
        "series_id": 1,
        "kind": "download",
        "stage": "junk",
        "status": "claimed",
        "identity": '["", null, "", "1", ""]',
        "content_digest": "abc123",
        "published_file_id": None,
        "download_path": "downloads/Src/S/Ch.1.cbz",
        "redownload": None,
        "notes": None,
        "take_file": None,
        "claim_count": 1,
        "claimed_by": "process@test",
        "attempts": 0,
    }
    return db.row(**{**base, **overrides})


def _stub_ctx() -> workflow.Context:
    return cast("workflow.Context", SimpleNamespace(cfg={}, conn=None))


def _empty_edit() -> edit.Edit:
    return edit.empty_edit()


@budget(load="pure")
def test_missing_content_digest_raises_before_any_check(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(handled, "renamed", lambda *_a: calls.append("renamed"))
    monkeypatch.setattr(handled, "put_aside", lambda *_a: calls.append("put_aside"))
    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: calls.append("earlier_copy"))
    monkeypatch.setattr(library_copy, "judge", lambda *_a: calls.append("judge"))
    monkeypatch.setattr(notices, "judge", lambda *_a: calls.append("notices"))
    monkeypatch.setattr(junk_stage, "run", lambda *_a: calls.append("junk"))

    ctx = _stub_ctx()
    with pytest.raises(ValueError, match="no content digest"):
        process.STAGES["junk"](ctx, _stub_chapter(content_digest=None))
    assert calls == []


@budget(load="pure")
def test_renamed_runs_first_and_skips_all_other_checks(monkeypatch):
    calls: list[str] = []

    def fake_renamed(*_a):
        calls.append("renamed")
        return "download renamed: chapter 2 has its pages at Ch.1.cbz"

    monkeypatch.setattr(handled, "renamed", fake_renamed)
    monkeypatch.setattr(handled, "put_aside", lambda *_a: calls.append("put_aside"))
    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: calls.append("earlier_copy"))
    monkeypatch.setattr(library_copy, "judge", lambda *_a: calls.append("judge"))
    monkeypatch.setattr(notices, "judge", lambda *_a: calls.append("notices"))
    monkeypatch.setattr(junk_stage, "run", lambda *_a: calls.append("junk"))

    ctx = _stub_ctx()
    out = process.STAGES["junk"](ctx, _stub_chapter())
    assert isinstance(out, workflow.Dropped)
    assert out.reason.startswith("download renamed:")
    assert calls == ["renamed"]


@budget(load="pure")
@pytest.mark.parametrize("published_file_id", [None, 42])
def test_before_junk_order_and_published_file_skips_put_aside_and_notices(monkeypatch, published_file_id):
    calls: list[str] = []
    monkeypatch.setattr(handled, "renamed", lambda *_a: calls.append("renamed") or None)
    monkeypatch.setattr(handled, "put_aside", lambda *_a: calls.append("put_aside") or None)
    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: calls.append("earlier_copy") or False)
    monkeypatch.setattr(library_copy, "judge", lambda *_a: calls.append("judge") or None)
    monkeypatch.setattr(notices, "judge", lambda *_a: calls.append("notices") or None)
    monkeypatch.setattr(library_copy, "confirmed_files", lambda *_a: [])
    monkeypatch.setattr(library_copy, "copy_limit", lambda *_a: None)
    monkeypatch.setattr(junk_stage, "run", lambda *_a: calls.append("junk") or workflow.Ready())

    ctx = _stub_ctx()
    out = process.STAGES["junk"](ctx, _stub_chapter(published_file_id=published_file_id))
    assert isinstance(out, workflow.Ready)
    expected = (
        ["renamed", "put_aside", "earlier_copy", "judge", "notices", "junk"]
        if published_file_id is None
        else ["renamed", "earlier_copy", "judge", "junk"]
    )
    assert calls == expected


@budget(load="pure")
def test_put_aside_earlier_copy_judge_and_notices_outcomes(monkeypatch):
    ctx = _stub_ctx()
    ch = _stub_chapter()

    monkeypatch.setattr(handled, "renamed", lambda *_a: None)
    monkeypatch.setattr(handled, "put_aside", lambda *_a: "same pages as handled")
    out = process.STAGES["junk"](ctx, ch)
    assert isinstance(out, workflow.Dropped)
    assert out.reason == "same pages as handled"

    monkeypatch.setattr(handled, "put_aside", lambda *_a: None)
    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: True)
    out = process.STAGES["junk"](ctx, ch)
    assert isinstance(out, workflow.Waiting)
    assert out.on == "open_copy"

    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: False)
    monkeypatch.setattr(library_copy, "judge", lambda *_a: workflow.NeedsHuman("2 files"))
    out = process.STAGES["junk"](ctx, ch)
    assert isinstance(out, workflow.NeedsHuman)
    assert out.reason == "2 files"

    monkeypatch.setattr(library_copy, "judge", lambda *_a: None)
    monkeypatch.setattr(notices, "judge", lambda *_a: workflow.Dropped("short notice"))
    out = process.STAGES["junk"](ctx, ch)
    assert isinstance(out, workflow.Dropped)
    assert out.reason == "short notice"


@budget(load="pure")
@pytest.mark.parametrize(
    ("copy_result", "expected_type", "expected_order"),
    [
        (workflow.Dropped("dup"), workflow.Dropped, ["closed", "copy"]),
        (workflow.NeedsHuman("ambiguous"), workflow.NeedsHuman, ["closed", "copy"]),
        ("needs_human_no_record", workflow.NeedsHuman, ["closed"]),
        ("take", workflow.Done, ["take", "done"]),
        (None, workflow.Done, ["done"]),
    ],
    ids=["dropped", "needs_human", "needs_human_no_record", "take", "none"],
)
def test_after_junk_record_hook_ordering(monkeypatch, copy_result, expected_type, expected_order):
    events: list[str] = []

    def fake_copy(*_a):
        if copy_result == "take":
            return library_copy.Take(record=lambda _conn: events.append("take"))
        if copy_result == "needs_human_no_record":
            return workflow.NeedsHuman("no-record")
        if isinstance(copy_result, workflow.Dropped):
            return workflow.Dropped(copy_result.reason, record=lambda _conn: events.append("copy"))
        if isinstance(copy_result, workflow.NeedsHuman):
            return workflow.NeedsHuman(copy_result.reason, record=lambda _conn: events.append("copy"))
        return None

    monkeypatch.setattr(handled, "renamed", lambda *_a: None)
    monkeypatch.setattr(handled, "put_aside", lambda *_a: None)
    monkeypatch.setattr(library_copy, "earlier_copy", lambda *_a: False)
    monkeypatch.setattr(library_copy, "judge", lambda *_a: None)
    monkeypatch.setattr(notices, "judge", lambda *_a: None)
    monkeypatch.setattr(library_copy, "after_junk", fake_copy)
    monkeypatch.setattr(library_copy, "confirmed_files", lambda *_a: [])
    monkeypatch.setattr(library_copy, "copy_limit", lambda *_a: None)

    done = workflow.Done(record=lambda _conn: events.append("done"))
    finished = junk_stage.Finished(_empty_edit(), done, lambda _conn: events.append("closed"))
    monkeypatch.setattr(junk_stage, "run", lambda *_a: finished)

    ctx = _stub_ctx()
    out = process.STAGES["junk"](ctx, _stub_chapter())
    assert isinstance(out, expected_type)
    assert isinstance(out, workflow.RECORDED)
    assert out.record is not None
    out.record(cast("db.Connection", None))
    assert events == expected_order


@budget(load="db", seconds=5)
def test_wait_pass_wakes_open_copy_via_chapter_checks(tmp_path, monkeypatch):
    cfg = builders.site_cfg(tmp_path)
    checked: list[int] = []
    monkeypatch.setattr(
        chapter_checks,
        "open_copy_over",
        lambda _ctx, ch: checked.append(int(ch["id"])) or True,
    )
    with closing(db.connect(cfg)) as conn:
        sid = builders.add_series(conn, "S")
        ch_id = builders.add_chapter(conn, sid, "c1", "junk", status="waiting", waiting_on="open_copy", number=1)
        ctx = workflow.context(cfg, conn, "process")
        process.wait_pass(ctx)
        status = db.one_row(conn, "SELECT status, waiting_on FROM chapter WHERE id = %s", (ch_id,))
    assert checked == [ch_id]
    assert (status["status"], status["waiting_on"]) == ("ready", None)


@budget(load="db", seconds=5)
def test_direct_workflow_work_with_junk_run_raises_type_error_on_finished(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling")
    manga_id = world.manga("Solo Leveling")
    world.download(manga_id, "Chapter 5", data=cbz(seed="ch5"))
    world.run(intake)

    finished = junk_stage.Finished(_empty_edit(), workflow.Done(), lambda _conn: None)
    monkeypatch.setattr(junk_stage, "run", lambda *_a: finished)

    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "process")
        ch = builders.present(workflow.claim(ctx, ("junk",)))
        with pytest.raises(TypeError, match="not an outcome"):
            workflow.work(ctx, ch, cast("workflow.Stage", junk_stage.run))


@budget(load="fs")
def test_stages_junk_imports_no_non_junk_check_modules():
    path = Path(config.ROOT) / "manga_pipeline" / "stages" / "junk.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden = {"handled", "library_copy", "notices", "chapter_checks"}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found |= {part for part in alias.name.split(".") if part in forbidden}
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module in {"manga_pipeline", ""}:
                found |= {alias.name for alias in node.names if alias.name in forbidden}
            else:
                found |= {part for part in module.split(".") if part in forbidden}
    assert found == set(), f"stages/junk.py must not import non-junk check modules: {sorted(found)}"
