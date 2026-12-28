"""Run the CLI in its own process against a dumped test world: python -m tests.world_run WORLD_JSON CLI_ARGS...

The clients' from_config return the world's fakes, rebuilt from the file (tests/world.py fakes_from), the metadata
sources are empty fakes, and the image tools and scorer are fakes (tests/fakes/convert.py), so a part run as a real
process reaches no network and no GPU. WORLD_HOST in the environment is this process's host name, so 2 of them run as 2
machines.
"""

import os
import socket
import sys
from pathlib import Path

from manga_pipeline import cli
from manga_pipeline.clients import discord, kavita, suwayomi
from manga_pipeline.junk import ocr
from manga_pipeline.metadata import sources as metadata_sources

from tests.conftest import block_network
from tests.fakes import convert as fake_convert
from tests.fakes.sources import fake_sources
from tests.world import fakes_from

if __name__ == "__main__":
    block_network(setattr)
    if host := os.environ.get("WORLD_HOST"):
        socket.gethostname = lambda: host
    fake_suwayomi, fake_kavita = fakes_from(Path(sys.argv[1]))
    suwayomi.from_config = lambda _cfg: fake_suwayomi
    kavita.from_config = lambda _cfg: fake_kavita
    discord.from_config = lambda _cfg: None
    fakes = fake_sources()
    metadata_sources.new_sources = lambda: fakes
    fake_convert.install(setattr)
    ocr.text = lambda *_args, **_kwargs: ""
    ocr.texts = lambda ims, *_args, **_kwargs: [""] * len(ims)
    sys.exit(cli.main(sys.argv[2:]))
