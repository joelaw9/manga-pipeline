"""Mine strictly pure junk scanlator/aggregator domains from decided `info.json` files (read-only).

Prints a Python tuple ready for review and paste into `manga_pipeline/junk/junk_domains.py`.
Usage: python scripts/mine_junk_domains.py [--min-series 3]
"""

import argparse
import functools
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from manga_pipeline import config, db, settings
from manga_pipeline.junk import auto_rules, decision_store, question_store

# Official platforms and generic social networks are never pure-junk domains (author social links stay).
EXCLUDED_DOMAINS = frozenset(
    {
        "facebook.com",
        "instagram.com",
        "twitter.com",
        "x.com",
        "youtube.com",
        "tiktok.com",
        "naver.com",
        "kakao.com",
        "kakaopage.com",
        "tapas.io",
        "webtoons.com",
        "tappytoon.com",
        "manta.net",
        "lezhin.com",
        "patreon.com",
        "ko-fi.com",
        "paypal.com",
    }
)


def _load_text(decided_root: Path, cand_root: Path, row: db.Row) -> tuple[str, str, str] | None:
    folder = row["images"]
    if not folder:
        return None
    for root in (decided_root, cand_root):
        dest = root / folder
        if (dest / "info.json").exists():
            try:
                info = question_store.read_info(dest)
            except (OSError, ValueError):
                return None
            if "text" not in info:
                return None
            txt = info["text"].strip()
            if not txt:
                return None
            return str(row["series_key"]), str(row["nature"]), " ".join(txt.lower().split())
    return None


def main() -> None:
    """Write domains seen in >= min_series distinct series with 0 keeps on active non-search decisions to stdout."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-series", type=int, default=3)
    args = ap.parse_args()
    cfg = settings.load(config.load_machine())
    cand_root = config.abs_path(cfg["paths"]["candidates"])
    decided_root = cand_root / question_store.DECIDED

    with db.read_only(cfg) as conn:
        rows = conn.execute(
            db.sql.SQL(
                "SELECT series_key, nature, images FROM decision "
                "WHERE {} AND found_by IS DISTINCT FROM 'search' AND images IS NOT NULL AND images <> ''"
            ).format(decision_store.ACTIVE)
        ).fetchall()

    junk_ser: dict[str, set[str]] = defaultdict(set)
    keep_ser: dict[str, set[str]] = defaultdict(set)
    loader = functools.partial(_load_text, decided_root, cand_root)
    with ThreadPoolExecutor(max_workers=24) as pool:
        for res in pool.map(loader, rows):
            if res is None:
                continue
            sk, nature, text = res
            if nature == "contains junk":
                continue
            for tok in set(auto_rules.DOMAIN_TOKEN.findall(text)):
                if tok in EXCLUDED_DOMAINS:
                    continue
                (junk_ser if nature == "junk" else keep_ser)[tok].add(sk)

    pure = sorted(d for d, s in junk_ser.items() if len(s) >= args.min_series and not keep_ser[d])
    lines = [
        f"# Found {len(pure)} strictly pure domains (>= {args.min_series} series, 0 keeps):",
        "PURE_JUNK_DOMAINS: tuple[str, ...] = (",
        *[f"    {d!r},  # {len(junk_ser[d])} series" for d in pure],
        ")",
    ]
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
