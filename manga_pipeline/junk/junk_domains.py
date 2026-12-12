"""Empirically verified pure-junk scanlator/aggregator domains (SPEC "Junk decisions").

Refreshed offline by `scripts/mine_junk_domains.py` (domains seen in >= 3 series with 0 keeps on blocks or probes,
excluding generic social/official platforms). Kept as a Python module inside `manga_pipeline/` so `fleet._program()`
hashes it across machines and `mutmut` copies it with no extra reader.
"""

PURE_JUNK_DOMAINS: tuple[str, ...] = (
    "asura.gg",
    "asuracomic.net",
    "bato.to",
    "bynyxscans.com",
    "casacomic.com",
    "casurascans.com",
    "crowscans.xyz",
    "demonicscans.org",
    "discord.gg/68awfw3zru",
    "discord.gg/7uqpjrxspm",
    "discord.gg/a57e8burph",
    "discord.gg/asuran",
    "discord.gg/asurascans",
    "discord.gg/bhjx7saxhj",
    "discord.gg/ezmanga",
    "discord.gg/fmp9em9mgd",
    "discord.gg/jrfkvwy4mg",
    "discord.gg/kvrm3xuz5w",
    "discord.gg/ntuc9zbybd",
    "discord.gg/ptpbmjfxcj",
    "discord.gg/pwpscyf887",
    "discord.gg/qbb73vubtd",
    "discord.gg/shojoscans",
    "discord.gg/v5hbakvg3j",
    "discoro.gg",
    "fropi.net",
    "isekaiscan.com",
    "kagane.org",
)
