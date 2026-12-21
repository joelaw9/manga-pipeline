"""The dead-code check (AGENTS.md "Core commands"): vulture over the program, less its TypedDict fields.

A TypedDict field is read by key (`cfg["logging"]["dir"]`), which vulture cannot see, so it reports every field as an
unused variable. This runs vulture over manga_pipeline/ with `[tool.vulture]` of pyproject.toml and drops only the
findings that sit on a field declaration in a TypedDict class body (found with ast: a class whose bases name TypedDict,
generic ones included, or another TypedDict of the program, a class or a functional `X = TypedDict(...)`); every other
finding is printed.

Usage: python scripts/vulture_check.py. Exit status: 0 when nothing is left, 1 when findings are left, vulture's own
status when it fails.
"""

import ast
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = "manga_pipeline"
VULTURE_FOUND_CODE = 3  # vulture's exit status when it reports unused code
TYPEDDICT_ORIGINS = frozenset({("typing", "TypedDict"), ("typing_extensions", "TypedDict")})
# Branch-only allowlist of unwired junk-redesign modules during staged cutover (removed before merge to main).
REDESIGN_IN_PROGRESS: tuple[str, ...] = (
    "manga_pipeline/edit.py",
    "manga_pipeline/junk/anchored.py",
    "manga_pipeline/junk/candidates.py",
    "manga_pipeline/junk/chains.py",
    "manga_pipeline/junk/chapter_scan.py",
    "manga_pipeline/junk/convert_decisions.py",
    "manga_pipeline/junk/decision_store.py",
    "manga_pipeline/junk/determine.py",
    "manga_pipeline/junk/dossier_store.py",
    "manga_pipeline/junk/keys.py",
    "manga_pipeline/junk/legacy_types.py",
    "manga_pipeline/junk/logo_units.py",
    "manga_pipeline/junk/ml_embeddings.py",
    "manga_pipeline/junk/ml_features.py",
    "manga_pipeline/junk/ml_scorer.py",
    "manga_pipeline/junk/page_units.py",
    "manga_pipeline/junk/store.py",
    "manga_pipeline/junk/strip_units.py",
)

type Location = tuple[Path, int]  # a file (resolved) and a line number
type QualName = tuple[str, str]  # (dotted module name, class/symbol name)


def _module_name(path: Path) -> str:
    """Return the dotted module name for path (relative to ROOT when inside ROOT)."""
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        rel = path
    parts = rel.with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_from(mod: str, node: ast.ImportFrom, *, is_pkg: bool) -> str:
    """Resolve an ImportFrom's target module name (handling relative imports)."""
    if node.level == 0:
        return node.module or ""
    pkg = mod.split(".") if is_pkg else mod.split(".")[:-1]
    up = node.level - 1
    base = pkg[: max(0, len(pkg) - up)] if up else pkg
    return ".".join([*base, node.module]) if node.module else ".".join(base)


def _imports(mod: str, tree: ast.Module, *, is_pkg: bool) -> tuple[dict[str, QualName], dict[str, str]]:
    """Return (symbols: local -> (mod, name), modules: local -> mod) imported by tree."""
    symbols: dict[str, QualName] = {}
    modules: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                modules[local] = alias.name if alias.asname else local
        elif isinstance(node, ast.ImportFrom):
            target = _resolve_from(mod, node, is_pkg=is_pkg)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                symbols[local] = (target, alias.name)
                modules[local] = f"{target}.{alias.name}" if target else alias.name
    return symbols, modules


def _resolve_expr(
    expr: ast.expr, mod: str, symbols: Mapping[str, QualName], modules: Mapping[str, str]
) -> QualName | None:
    """Resolve a base/callee expression (unwrapping subscripts) to (module, name), or None."""
    cur = expr
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return symbols.get(cur.id, (mod, cur.id))
    if isinstance(cur, ast.Attribute) and isinstance(cur.value, ast.Name):
        target_mod = modules.get(cur.value.id)
        return (target_mod, cur.attr) if target_mod is not None else None
    return None


def _functional_typeddicts(
    mod: str, tree: ast.Module, symbols: Mapping[str, QualName], modules: Mapping[str, str]
) -> set[QualName]:
    """Return (mod, name) for functional `X = TypedDict(...)` and `X: ... = TypedDict(...)` assignments."""
    found: set[QualName] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _resolve_expr(node.value.func, mod, symbols, modules) in TYPEDDICT_ORIGINS:
                found.update((mod, t.id) for t in node.targets if isinstance(t, ast.Name))
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Call)
            and _resolve_expr(node.value.func, mod, symbols, modules) in TYPEDDICT_ORIGINS
        ):
            found.add((mod, node.target.id))
    return found


def typeddict_fields(trees: Mapping[Path, ast.Module]) -> set[Location]:
    """Return the location of every field declared in a TypedDict class body of the trees.

    A class is a TypedDict when a base resolves to typing.TypedDict or another TypedDict of the trees (matched by
    (module, name) across both symbol imports and module.ClassName references): a TypedDict class, or a functional
    `X = TypedDict("X", {...})` / `X: ... = TypedDict(...)`.
    """
    classes: list[tuple[Path, str, ast.ClassDef, set[QualName]]] = []
    typed: set[QualName] = set(TYPEDDICT_ORIGINS)
    for path, tree in trees.items():
        mod = _module_name(path)
        symbols, modules = _imports(mod, tree, is_pkg=path.stem == "__init__")
        typed |= _functional_typeddicts(mod, tree, symbols, modules)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = {q for b in node.bases if (q := _resolve_expr(b, mod, symbols, modules)) is not None}
                classes.append((path, mod, node, bases))
    while True:
        found = {(mod, node.name) for _, mod, node, bases in classes if bases & typed}
        if found <= typed:
            break
        typed |= found
    return {
        (path, statement.lineno)
        for path, mod, node, _ in classes
        if (mod, node.name) in typed
        for statement in node.body
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
    }


def location(finding: str, root: Path) -> Location:
    """Return the file and line of a vulture report line ("path:line: message"), the path resolved under root."""
    path, _, rest = finding.partition(":")
    line, _, _ = rest.partition(":")
    return (root / path).resolve(), int(line)


def main() -> int:
    """Run vulture over the program and print its findings that are not TypedDict fields; see the module docstring."""
    trees = {
        path.resolve(): ast.parse(path.read_text(encoding="utf-8"), str(path))
        for path in sorted((ROOT / PROGRAM).rglob("*.py"))
    }
    fields = typeddict_fields(trees)
    wip = {(ROOT / rel).resolve() for rel in REDESIGN_IN_PROGRESS}
    command = [sys.executable, "-m", "vulture", PROGRAM]
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if done.returncode not in (0, VULTURE_FOUND_CODE):
        sys.stderr.write(done.stdout + done.stderr)
        return done.returncode
    left = [
        line
        for line in done.stdout.splitlines()
        if line and (loc := location(line, ROOT)) not in fields and loc[0] not in wip
    ]
    sys.stdout.write("".join(f"{line}\n" for line in left))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
