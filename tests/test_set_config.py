"""scripts/set_config.py: config.yaml keys set from the command line, comments and formatting kept (SPEC "Config")."""

import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from manga_pipeline import config
from scripts import set_config

from tests.timing import budget

SHOWN = "zq-shown-81734"  # a value no message may show
REWRITES = "  rewrites_open: 50   # at most"  # the start of the example's spool.rewrites_open line
# Sections the tests edit, added to the shipped example: 2 whole numbers with comments, and a list.
SECTIONS = """
spool:
  retention_days: 7   # days
  rewrites_open: 50   # at most this many

titles:
  only: []   # none = all
"""


@pytest.fixture
def cfg_file(tmp_path, monkeypatch):
    """Return a copy of the example as config.yaml (it passes the config check); the example holds SECTIONS too."""
    example = tmp_path / "config.yaml.example"
    example.write_bytes(config.EXAMPLE.read_bytes() + SECTIONS.encode())
    monkeypatch.setattr(config, "EXAMPLE", example)
    path = tmp_path / "config.yaml"
    path.write_bytes(example.read_bytes())
    return path


def run(path, *items):
    return set_config.main(["--config", str(path), *items])


def loaded(path):
    """Return the file as the program loads it, with SECTIONS, which config.MachineConfig does not name."""
    return cast("dict[str, dict[str, object]]", config.load_machine(path, env={}))


def replace_line(text, start, line):
    """Return the text with the 1 line starting with `start` replaced by `line` (None drops it)."""
    lines = text.split("\n")
    i = next(n for n, old in enumerate(lines) if old.startswith(start))
    lines[i : i + 1] = [] if line is None else [line]
    return "\n".join(lines)


@budget(load="fs")
def test_a_value_is_replaced_and_its_trailing_comment_kept(cfg_file, capsys):
    before = cfg_file.read_text(encoding="utf-8")
    old = next(line for line in before.split("\n") if line.startswith(REWRITES))
    assert run(cfg_file, "spool.rewrites_open=0") == 0
    expected = replace_line(before, REWRITES, old.replace("rewrites_open: 50", "rewrites_open: 0"))
    assert cfg_file.read_bytes() == expected.encode(), "only the value's text changes; the comment stays"
    assert capsys.readouterr().out == "set spool.rewrites_open\n"


@budget(load="fs")
def test_a_missing_key_is_added_at_its_sections_end_with_its_indent(cfg_file, capsys):
    full = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_bytes(replace_line(full, REWRITES, None).encode())
    assert run(cfg_file, "spool.rewrites_open=3") == 0
    expected = replace_line(full, REWRITES, "  rewrites_open: 3")
    assert cfg_file.read_bytes() == expected.encode(), "1 new line after the section's last entry, nothing else"
    assert capsys.readouterr().out == "added spool.rewrites_open\n"


@budget(load="fs")
def test_several_keys_are_set_in_1_run(cfg_file, capsys):
    assert run(cfg_file, "preflight.min_free_mb=12345", "spool.rewrites_open=0") == 0
    cfg = loaded(cfg_file)
    assert cfg["preflight"]["min_free_mb"] == 12345, "the first key is set"
    assert cfg["spool"]["rewrites_open"] == 0, "the second key is set"
    assert capsys.readouterr().out == "set preflight.min_free_mb\nset spool.rewrites_open\n"


@pytest.mark.parametrize("items", ["    - A\n    - B  # b", "  - A\n  - B  # b"], ids=["indented", "indentless"])
@budget(load="fs")
def test_a_block_list_is_replaced_whole_after_its_keys_colon(cfg_file, items):
    full = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_bytes(replace_line(full, "  only: []", f"  only:\n{items}").encode())
    assert run(cfg_file, "titles.only=[C]") == 0
    expected = replace_line(full, "  only: []", "  only: [C]  # b")
    assert cfg_file.read_bytes() == expected.encode(), "the value on the key's line, the items gone, the rest kept"
    assert loaded(cfg_file)["titles"]["only"] == ["C"], "the new list loads"


@budget(load="fs")
def test_a_comment_on_a_block_lists_key_line_is_kept(cfg_file):
    full = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_bytes(replace_line(full, "  only: []", "  only:   # keep\n  - A\n  - B").encode())
    assert run(cfg_file, "titles.only=[C]") == 0
    expected = replace_line(full, "  only: []", "  only: [C]   # keep")
    assert cfg_file.read_bytes() == expected.encode(), "the key line's comment stays, after the new value"


@pytest.mark.parametrize(
    ("items", "code"),
    [
        (["spool.nope=1"], 2),  # a key config.yaml.example lacks
        (["spool=1"], 2),  # a section, not a value
        (["paths.kavita_path_map={}"], 2),  # a mapping
        (["spool.rewrites_open"], 2),  # no =
        (["spool..rewrites_open=1"], 2),  # an empty key part
        (["spool.rewrites_open=[1"], 2),  # not YAML
        (["spool.rewrites_open=abc"], 1),  # fails the config check: not an int
        (["spool.retention_days=1", "spool.nope=1"], 2),  # all or nothing
    ],
)
@budget(load="fs")
def test_a_refused_edit_leaves_the_file_untouched(cfg_file, items, code, capsys):
    before = cfg_file.read_bytes()
    assert run(cfg_file, *items) == code, "refused with its exit code"
    assert cfg_file.read_bytes() == before, "the file is untouched"
    assert not cfg_file.with_name("config.yaml.part").exists(), "no .part left behind"
    assert "untouched" in capsys.readouterr().err, "the refusal says the file is untouched"


@budget(load="fs")
def test_a_key_whose_section_is_missing_is_refused(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8")
    for start in ("spool:", "  retention_days:", REWRITES):
        text = replace_line(text, start, None)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "spool.rewrites_open=1") == 2, "a section is never created"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "section spool is missing" in capsys.readouterr().err, "the refusal names the section"


@budget(load="fs")
def test_an_equal_value_is_unchanged_and_the_file_not_written(cfg_file, capsys):
    before = cfg_file.stat().st_mtime_ns
    assert run(cfg_file, "spool.rewrites_open=50") == 0
    assert capsys.readouterr().out == "unchanged spool.rewrites_open\n"
    assert cfg_file.stat().st_mtime_ns == before, "nothing to write"


@budget(load="fs")
def test_line_endings_stay_lf(cfg_file):
    assert run(cfg_file, "spool.rewrites_open=0", "kavita.api_key=abc") == 0
    data = cfg_file.read_bytes()
    assert b"\r" not in data, "written LF, never CRLF"
    assert data.count(b"\n") == config.EXAMPLE.read_bytes().count(b"\n"), "no line added or lost"


@pytest.mark.parametrize(
    "item",
    [f"kavita.api_key={SHOWN}", f"spool.rewrites_open={SHOWN}", f"spool.nope={SHOWN}", SHOWN],
)
@budget(load="fs")
def test_no_value_or_argument_is_printed(cfg_file, item, capsys):
    run(cfg_file, item)
    run(cfg_file, f"kavita.api_key={SHOWN}")  # the old value, now SHOWN, overwritten
    run(cfg_file, "kavita.api_key=other")
    out, err = capsys.readouterr()
    assert SHOWN not in out + err, "a value, old or new, or an argument lacking its = is never printed"


def refused_by_the_edit_check(cfg_file, text, item, capsys):
    """Assert the item is refused with exit 1 by the edit check on a file holding the text, left untouched."""
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, item) == 1, "the edit check fails"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "does not load as the original" in capsys.readouterr().err, "the edit check names its failure"


@budget(load="fs")
def test_a_duplicate_key_is_refused_by_the_edit_check(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8")
    old = next(line for line in text.split("\n") if line.startswith(REWRITES))
    text = replace_line(text, REWRITES, f"{old}\n  rewrites_open: 50")
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=0", capsys)


@budget(load="fs")
def test_a_repeated_section_is_refused_by_the_edit_check(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8") + "spool:\n  retention_days: 7\n  rewrites_open: 50\n"
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=0", capsys)


@budget(load="fs")
def test_an_add_through_an_alias_is_refused_by_the_edit_check(cfg_file, capsys):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), "notify:", "notify: &n")
    for start in ("spool:", "  retention_days:", REWRITES):
        text = replace_line(text, start, None)
    refused_by_the_edit_check(cfg_file, text + "spool: *n\n", "spool.retention_days=7", capsys)


@budget(load="fs")
def test_an_edit_through_an_alias_is_refused_by_the_edit_check(cfg_file, capsys):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), "  retention_days:", "  retention_days: &d 7")
    text = replace_line(text, REWRITES, "  rewrites_open: *d")
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=0", capsys)


@budget(load="fs")
def test_a_value_breaking_its_flow_mapping_is_refused_by_the_edit_check(cfg_file, capsys):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), "  retention_days:", None)
    text = replace_line(text, REWRITES, None)
    text = replace_line(text, "spool:", "spool: {retention_days: 7, rewrites_open: 50}")
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=1, 2", capsys)


@pytest.mark.parametrize("empty", ["  rewrites_open:", "  rewrites_open:   # c"])
@budget(load="fs")
def test_an_empty_value_is_set(cfg_file, empty, capsys):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), REWRITES, empty)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "spool.rewrites_open=5") == 0
    expected = replace_line(text, empty, empty.replace("rewrites_open:", "rewrites_open: 5"))
    assert cfg_file.read_bytes() == expected.encode(), "the value written after the colon, the comment kept"
    assert capsys.readouterr().out == "set spool.rewrites_open\n"


@budget(load="fs")
def test_an_added_line_in_a_crlf_file_ends_crlf(cfg_file):
    full = cfg_file.read_text(encoding="utf-8")
    cfg_file.write_bytes(replace_line(full, REWRITES, None).replace("\n", "\r\n").encode())
    assert run(cfg_file, "spool.rewrites_open=3") == 0
    expected = replace_line(full, REWRITES, "  rewrites_open: 3").replace("\n", "\r\n")
    assert cfg_file.read_bytes() == expected.encode(), "the file keeps CRLF, the added line too"


@budget(load="fs")
def test_a_key_is_added_after_a_block_scalar_ending_its_section(cfg_file):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), '  url: "http://localhost:5000"', None)
    text = replace_line(text, "  api_key:", "  url: >-\n    http://localhost:5000")
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "kavita.api_key=abc") == 0
    block = "  url: >-\n    http://localhost:5000\n"
    expected = text.replace(block, f"{block}  api_key: abc\n")
    assert cfg_file.read_bytes() == expected.encode(), "the new line right after the block's text, at the indent"


@budget(load="fs")
def test_a_block_scalar_value_is_refused(cfg_file, capsys):
    text = replace_line(cfg_file.read_text(encoding="utf-8"), REWRITES, "  rewrites_open: |\n    50")
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "spool.rewrites_open=0") == 2, "a block scalar is edited by hand"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "block scalar" in capsys.readouterr().err, "the refusal says why"


@budget(load="fs")
def test_a_refusal_mid_pass_applies_no_key(cfg_file):
    text = cfg_file.read_text(encoding="utf-8")
    for start in ("notify:", "  discord_webhook:"):
        text = replace_line(text, start, None)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "spool.rewrites_open=0", "notify.discord_webhook=null") == 2, "the 2nd section is missing"
    assert cfg_file.read_bytes() == text.encode(), "the 1st key is not applied either"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@budget(load="fs")
def test_the_files_mode_is_kept(cfg_file):
    cfg_file.chmod(0o600)
    assert run(cfg_file, "spool.rewrites_open=0") == 0
    assert cfg_file.stat().st_mode & 0o777 == 0o600, "a private file stays private"


@budget(load="fs")
def test_a_failed_replace_leaves_the_file_and_no_part(cfg_file, monkeypatch, capsys):
    before = cfg_file.read_bytes()

    def in_use(*_):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(Path, "replace", in_use)
    assert run(cfg_file, "spool.rewrites_open=0") == 1, "a write failure exits 1"
    assert cfg_file.read_bytes() == before, "the file is untouched"
    assert not cfg_file.with_name("config.yaml.part").exists(), "no .part left behind"
    assert "cannot write" in capsys.readouterr().err, "the failure says what failed"


@budget(load="subprocess")
def test_the_script_runs_as_a_module(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_bytes(config.EXAMPLE.read_bytes())
    done = subprocess.run(
        [sys.executable, "-m", "scripts.set_config", "--config", str(cfg_file), "convert.workers=3"],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, "set convert.workers\n"), done.stderr
    assert loaded(cfg_file)["convert"]["workers"] == 3, "the file is written"


@budget(load="fs")
def test_an_unchanged_1st_copy_of_a_duplicate_key_is_refused(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8")
    old = next(line for line in text.split("\n") if line.startswith(REWRITES))
    text = replace_line(text, REWRITES, f"{old}\n  rewrites_open: 7")
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=50", capsys)


@budget(load="fs")
def test_an_unchanged_key_in_a_repeated_section_is_refused(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8") + "spool:\n  retention_days: 7\n  rewrites_open: 7\n"
    refused_by_the_edit_check(cfg_file, text, "spool.rewrites_open=50", capsys)


@budget(load="fs")
def test_a_read_only_file_is_refused_up_front(cfg_file, capsys):
    before = cfg_file.read_bytes()
    cfg_file.chmod(stat.S_IREAD)
    try:
        assert run(cfg_file, "spool.rewrites_open=0") == 2, "a read-only file is bad input"
    finally:
        cfg_file.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert cfg_file.read_bytes() == before, "the file is untouched"
    assert not cfg_file.with_name("config.yaml.part").exists(), "no .part made"
    assert "read-only" in capsys.readouterr().err, "the refusal says why"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX owners")
@budget(load="fs")
def test_the_files_owner_is_kept(cfg_file, monkeypatch):
    assert sys.platform != "win32"
    before = cfg_file.stat()
    calls: list[tuple[Path, int, int]] = []
    real_chown = os.chown

    def spy_chown(path, uid, gid):
        calls.append((Path(path), uid, gid))
        real_chown(path, uid, gid)

    monkeypatch.setattr(os, "chown", spy_chown)
    assert run(cfg_file, "spool.rewrites_open=0") == 0
    assert calls == [(cfg_file.with_name("config.yaml.part"), before.st_uid, before.st_gid)], (
        "chown transfers the original uid/gid onto the staged .part file before replace"
    )
    after = cfg_file.stat()
    assert (after.st_uid, after.st_gid) == (before.st_uid, before.st_gid), "the owner stays"


@budget(load="fs")
def test_the_program_check_sees_the_environment(cfg_file, monkeypatch, capsys):
    monkeypatch.setenv("MANGA_PIPELINE_KAVITA_API_KEY", "from-env")
    text = replace_line(cfg_file.read_text(encoding="utf-8"), "  api_key:", None)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "spool.rewrites_open=0") == 0, "a secret only the environment holds passes the check"
    assert capsys.readouterr().out == "set spool.rewrites_open\n"


@budget(load="fs")
def test_the_program_checks_error_names_the_file_not_its_part(cfg_file, capsys):
    assert run(cfg_file, "spool.rewrites_open=abc") == 1
    err = capsys.readouterr().err
    assert ".part" not in err, "the error names the config file"
    assert str(cfg_file) in err, "the error names the config file"


OLD = '  avifdec: "/opt/libavif/avifdec"   # a tool the program dropped'
AFTER = '  avifenc: "/opt/libavif/avifenc"'  # the example's line OLD is placed after


def with_lines(cfg_file, lines, *, crlf=False):
    """Write the example with the lines placed after its tools.avifenc line; return (example text, written text)."""
    full = cfg_file.read_text(encoding="utf-8")
    text = full.replace(f"{AFTER}\n", f"{AFTER}\n{lines}\n", 1)
    if crlf:
        full, text = full.replace("\n", "\r\n"), text.replace("\n", "\r\n")
    cfg_file.write_bytes(text.encode())
    return full, text


@budget(load="fs")
def test_a_removed_keys_line_and_its_comment_go(cfg_file, capsys):
    full, _ = with_lines(cfg_file, OLD)
    assert run(cfg_file, "--remove", "tools.avifdec") == 0
    assert cfg_file.read_bytes() == full.encode(), "the key's line goes, its comment with it, every other byte stays"
    assert capsys.readouterr().out == "removed tools.avifdec\n"


@budget(load="fs")
def test_a_removed_block_lists_items_go_and_comment_lines_around_it_stay(cfg_file):
    full, _ = with_lines(cfg_file, "  # before\n  old_list:   # c\n    - a\n    # between\n    - b\n  # after")
    assert run(cfg_file, "--remove", "tools.old_list") == 0
    expected = full.replace(f"{AFTER}\n", f"{AFTER}\n  # before\n  # after\n", 1)
    assert cfg_file.read_bytes() == expected.encode(), "the key line and its items go; the comment lines around stay"


@pytest.mark.parametrize("key", ["tools.avifdec", "gone.key"], ids=["key", "section"])
@budget(load="fs")
def test_an_absent_key_is_no_edit(cfg_file, key, capsys):
    before = cfg_file.stat().st_mtime_ns
    assert run(cfg_file, "--remove", key) == 0
    assert capsys.readouterr().out == f"absent {key}\n"
    assert cfg_file.stat().st_mtime_ns == before, "nothing to write"


@pytest.mark.parametrize(
    ("lines", "args"),
    [
        (OLD, ["--remove", "tools.avifdec=x"]),  # a KEY=VALUE, not a key
        (OLD, ["--remove", "tools..avifdec"]),  # an empty key part
        (OLD, ["--remove", "tools.avifdec", "--remove", "tools.avifdec"]),  # named twice
        (OLD, ["--remove", "spool.rewrites_open"]),  # the example has it
        (OLD, ["--remove", "spool"]),  # the example has it as a section
        (OLD, ["--remove", "paths.kavita_path_map./manga"]),  # under an empty example mapping: a live entry
        (OLD, ["--remove", "spool.rewrites_open.x"]),  # under an example value
        ("  oldmap:\n    a: 1", ["--remove", "tools.oldmap"]),  # a mapping in the file
        ("  old: |\n    x", ["--remove", "tools.old"]),  # a block scalar
        ("  old:\n    - a\n    - |\n      x\n  # c", ["--remove", "tools.old"]),  # a block list ending in one
        ("  ? old\n  : 1", ["--remove", "tools.old"]),  # the key does not start its line
        ("  avifdec: &a x\n  other: *a", ["--remove", "tools.other"]),  # an alias
    ],
    ids=[
        "equals",
        "empty-part",
        "twice",
        "example-key",
        "example-section",
        "free-mapping",
        "under-value",
        "mapping",
        "block-scalar",
        "list-ending-block-scalar",
        "explicit-key",
        "alias",
    ],
)
@budget(load="fs")
def test_a_refused_removal_leaves_the_file_untouched(cfg_file, lines, args, capsys):
    _, text = with_lines(cfg_file, lines)
    assert run(cfg_file, *args) == 2, "refused as bad input"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "untouched" in capsys.readouterr().err, "the refusal says the file is untouched"


@pytest.mark.parametrize(
    ("tail", "key"),
    [("oldsec:\n  k: 1\n", "oldsec.k"), ("oldsec: {k: 1, j: 2}\n", "oldsec.k")],
    ids=["only-key", "flow-section"],
)
@budget(load="fs")
def test_a_removal_its_section_cannot_take_is_refused(cfg_file, tail, key, capsys):
    text = cfg_file.read_text(encoding="utf-8") + tail
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "--remove", key) == 2, "refused as bad input"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "untouched" in capsys.readouterr().err


@budget(load="fs")
def test_removing_the_1st_copy_of_a_duplicate_key_is_refused_by_the_edit_check(cfg_file, capsys):
    _, text = with_lines(cfg_file, f"{OLD}\n  avifdec: x")
    refused_by_the_edit_check(cfg_file, text, "--remove=tools.avifdec", capsys)


@budget(load="fs")
def test_removing_an_aliased_value_is_refused_by_the_edit_check(cfg_file, capsys):
    _, text = with_lines(cfg_file, "  avifdec: &a x\n  other: *a")
    refused_by_the_edit_check(cfg_file, text, "--remove=tools.avifdec", capsys)


@budget(load="fs")
def test_a_removal_and_a_set_make_1_checked_write(cfg_file, capsys):
    _, text = with_lines(cfg_file, OLD)
    cfg_file.write_bytes(replace_line(text, "  claude_path:", None).encode())
    # --remove after the KEY=VALUE: either order is taken
    assert run(cfg_file, "junk.claude_path=''", "--remove", "tools.avifdec") == 0, "the whole change passes the check"
    assert capsys.readouterr().out == "removed tools.avifdec\nadded junk.claude_path\n", "removals print first"
    cfg = loaded(cfg_file)
    assert "avifdec" not in cfg["tools"], "the dropped key is gone"
    assert cfg["junk"]["claude_path"] == "", "the new key is added"


@budget(load="fs")
def test_a_removal_in_a_crlf_file_keeps_crlf(cfg_file):
    full, _ = with_lines(cfg_file, OLD, crlf=True)
    assert run(cfg_file, "--remove", "tools.avifdec") == 0
    assert cfg_file.read_bytes() == full.encode(), "the line and its CRLF go; the rest keeps CRLF"


@budget(load="fs")
def test_a_removed_value_or_a_removal_argument_is_never_printed(cfg_file, capsys):
    with_lines(cfg_file, f"  avifdec: {SHOWN}")
    run(cfg_file, "--remove", f"tools.avifdec={SHOWN}")
    run(cfg_file, "--remove", "tools.avifdec")
    out, err = capsys.readouterr()
    assert SHOWN not in out + err, "a removed value, or an argument holding =, is never printed"


@budget(load="fs")
def test_a_run_with_nothing_to_do_is_a_usage_error(cfg_file):
    with pytest.raises(SystemExit) as exit_info:
        run(cfg_file)
    assert exit_info.value.code == 2, "argparse's usage error"


SECTION = "old:   # c\n  a: 1   # x\n  # inner\n  b: [1, 2]\n  c:\n    - x\n    - y\n"


def with_section(cfg_file):
    """Write the example with the block section `old` placed before its spool section; return (example, written)."""
    full = cfg_file.read_text(encoding="utf-8")
    text = full.replace("\nspool:", f"\n{SECTION}spool:", 1)
    assert text != full, "the example has a spool section to place it before"
    cfg_file.write_bytes(text.encode())
    return full, text


@budget(load="fs")
def test_remove_drops_a_section_the_example_lacks(cfg_file, capsys):
    full, _ = with_section(cfg_file)
    assert run(cfg_file, "--remove", "old") == 0
    assert cfg_file.read_bytes() == full.encode(), (
        "the section, its comments and items go; the next section stays intact"
    )
    assert capsys.readouterr().out == "removed old\n"


@budget(load="fs")
def test_remove_refuses_a_section_the_example_has(cfg_file, capsys):
    before = cfg_file.read_bytes()
    assert run(cfg_file, "--remove", "spool") == 2, "refused as bad input"
    assert cfg_file.read_bytes() == before, "the file is untouched"
    assert "untouched" in capsys.readouterr().err


@budget(load="fs")
def test_remove_section_absent_is_no_edit(cfg_file, capsys):
    before = cfg_file.stat().st_mtime_ns
    assert run(cfg_file, "--remove", "old") == 0
    assert capsys.readouterr().out == "absent old\n"
    assert cfg_file.stat().st_mtime_ns == before, "nothing to write"


@budget(load="fs")
def test_remove_refuses_a_flow_section(cfg_file, capsys):
    text = cfg_file.read_text(encoding="utf-8").replace("\nspool:", "\nold: {a: 1}\nspool:", 1)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, "--remove", "old") == 2, "a flow mapping is edited by hand"
    assert cfg_file.read_bytes() == text.encode(), "the file is untouched"
    assert "untouched" in capsys.readouterr().err


@budget(load="fs")
def test_a_shared_setting_is_refused_naming_the_command_that_changes_it(cfg_file, capsys):
    before = cfg_file.read_bytes()
    assert run(cfg_file, "export.rewrites_open=0") == 2, "bad input"
    assert cfg_file.read_bytes() == before, "the file is untouched"
    assert "settings set KEY=VALUE" in capsys.readouterr().err


@budget(load="fs")
def test_adds_all_8_phase_3_machine_keys_atomically(cfg_file, capsys):
    keys = (
        ("convert.gpu", "  gpu:", 0),
        ("convert.score_threads", "  score_threads:", 2),
        ("convert.page_threads", "  page_threads:", 4),
        ("convert.inpaint_threads", "  inpaint_threads:", 4),
        ("convert.run_budget_minutes", "  run_budget_minutes:", 180),
        ("junk.review_timeout_minutes", "  review_timeout_minutes:", 15),
        ("junk.resolve_timeout_minutes", "  resolve_timeout_minutes:", 180),
        ("junk.resolve_budget_minutes", "  resolve_budget_minutes:", 50),
    )
    text = cfg_file.read_text(encoding="utf-8")
    for _key, prefix, _val in keys:
        text = replace_line(text, prefix, None)
    cfg_file.write_bytes(text.encode())
    assert run(cfg_file, *(f"{key}={val}" for key, _prefix, val in keys)) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [f"added {key}" for key, _prefix, _val in keys]
    cfg = loaded(cfg_file)
    for key, _prefix, val in keys:
        section, name = key.split(".")
        assert cfg[section][name] == val
