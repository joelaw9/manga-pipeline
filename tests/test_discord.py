"""clients.discord: the posted body, the webhook URL never shown (SPEC "Services", "Needs human")."""

import json
import logging

import pytest

from manga_pipeline.clients import discord, http
from manga_pipeline.errors import Unreachable

from tests import base_cfg
from tests.fakes.http import Clock, Reply, Transport, http_error
from tests.timing import budget

WEBHOOK = "https://discord.invalid/api/webhooks/123/secret-token"


@pytest.fixture
def transport(monkeypatch):
    def script(*items):
        opener = Transport(*items)
        monkeypatch.setattr(http.urllib3.PoolManager, "request", opener)
        return opener

    monkeypatch.setattr(http, "time", Clock())
    return script


@budget(load="pure")
def test_a_post_sends_plain_text_that_pings_no_one_and_embeds_no_link(transport):
    sent = transport(Reply(b"", status=204))
    discord.Discord(WEBHOOK).post("series 5 (Name): reason -> retry --series 5")
    request = sent.requests[0]
    assert request.get_method() == "POST"
    assert request.full_url == WEBHOOK
    assert request.get_header("User-agent") == "manga_pipeline", "SPEC 'Services': Discord's User-Agent"
    body = json.loads(request.data)
    assert body == {
        "content": "series 5 (Name): reason -> retry --series 5",
        "allowed_mentions": {"parse": []},
        "flags": 4,
    }, "SPEC 'Needs human': plain text, no pings, no link previews"
    assert sent.timeouts == [discord.TIMEOUT], "a silent Discord holds export's lock briefly"


@budget(load="pure")
def test_a_refused_post_never_shows_the_webhook(transport, caplog):
    transport(http_error(503), http_error(404, b'{"message": "Unknown Webhook"}'))
    with caplog.at_level(logging.DEBUG, logger="manga_pipeline"), pytest.raises(http.HttpError) as refused:
        discord.Discord(WEBHOOK).post("text")
    assert "secret-token" not in str(refused.value), "SPEC 'Services': the webhook URL is a secret whole"
    assert "123" not in str(refused.value)
    assert "discord webhook" in str(refused.value)
    assert "secret-token" not in caplog.text, "no log line carries the webhook"
    assert "retry 1 of 1" in caplog.text, "1 retry"


@budget(load="pure")
def test_an_unreachable_discord_never_shows_the_webhook(transport, caplog):
    transport(http_error(503), http_error(503))
    with caplog.at_level(logging.DEBUG, logger="manga_pipeline"), pytest.raises(Unreachable) as down:
        discord.Discord(WEBHOOK).post("text")
    assert "secret-token" not in str(down.value)
    assert "secret-token" not in caplog.text


@budget(load="pure")
def test_no_webhook_means_no_client():
    cfg = base_cfg()
    cfg["notify"]["discord_webhook"] = None
    assert discord.from_config(cfg) is None, "Discord off"
    cfg["notify"]["discord_webhook"] = WEBHOOK
    assert isinstance(discord.from_config(cfg), discord.Discord)


@budget(load="pure")
def test_discord_500_exhausting_waits_marks_discord_unreachable(transport):
    """A 500 on Discord webhook marks Discord down so later posts in the run fail fast."""
    sent = transport(http_error(500), http_error(500), Reply(b"", status=204))
    client = discord.Discord(WEBHOOK)
    with pytest.raises(http.HttpError) as err:
        client.post("first")
    assert err.value.status == 500
    with pytest.raises(Unreachable, match="HTTP 500"):
        client.post("second")
    assert len(sent.requests) == 2, "second post sends no HTTP request"
