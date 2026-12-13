"""clients.http: retries, back-off, Retry-After, the minimum gap, what is unreachable, redaction (SPEC "Services")."""

import json
import logging
import socket

import pytest
import urllib3
import urllib3.connection
import urllib3.exceptions

from manga_pipeline.clients import http
from manga_pipeline.errors import Unreachable
from manga_pipeline.metadata import sources

from tests.fakes.http import Clock, Reply, Transport, http_error
from tests.timing import budget

URL = "http://service.invalid/api/thing"


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    return clock


def scripted(monkeypatch, *script):
    transport = Transport(*script)
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    return transport


@budget(load="pure")
def test_reply_is_returned_with_status_headers_and_body(monkeypatch, clock):
    urlopen = scripted(monkeypatch, Reply({"a": 1}))
    got = http.Service("svc").request("POST", URL, json={"q": 2}, headers={"X-Extra": "1"}, timeout=7)
    assert (got.status, got.parse(json.loads), got.headers.get("content-type")) == (200, {"a": 1}, "application/json")
    sent = urlopen.requests[0]
    assert (sent.get_method(), sent.full_url, sent.data) == ("POST", URL, b'{"q": 2}')
    assert sent.get_header("Content-type") == "application/json"
    assert sent.get_header("X-extra") == "1"
    assert urlopen.timeouts == [7], "the caller's timeout reaches the transport"
    assert clock.sleeps == [], "a first-time success never sleeps"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_a_reply_that_is_not_json_fails_naming_service_status_and_content_type(monkeypatch):
    page = b"<html><title>MangaDex - Browser verification</title></html>"
    scripted(monkeypatch, Reply(page, header_values={"Content-Type": "text/html"}))
    got = http.Service("svc").request("GET", URL)
    with pytest.raises(
        http.NotJsonError, match=r"^svc: HTTP 200 reply is not JSON \(Content-Type text/html\)$"
    ) as caught:
        got.parse(json.loads)
    assert isinstance(caught.value, http.HttpError), "a reply that is not JSON is a failure of the request"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_a_service_sends_its_own_user_agent_else_the_browser_one(monkeypatch):
    urlopen = scripted(monkeypatch, Reply(), Reply())
    http.Service("named", user_agent="manga-pipeline").request("GET", URL)
    http.Service("plain").request("GET", URL)
    sent = [r.get_header("User-agent") for r in urlopen.requests]
    assert sent == ["manga-pipeline", http.USER_AGENT], "a Service's user_agent replaces the default"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_mangadex_is_asked_with_a_user_agent_naming_the_client(monkeypatch):
    urlopen = scripted(monkeypatch, Reply({"data": {}}), Reply(b"image"))
    client = sources.MangaDex()
    client.manga("abc")
    client.cover_image("abc", "c.jpg")
    sent = [(r.host, r.get_header("User-agent")) for r in urlopen.requests]
    assert sent == [("api.mangadex.org", "manga-pipeline"), ("uploads.mangadex.org", "manga-pipeline")], (
        "MangaDex answers a browser User-Agent with a bot check, on both hosts"
    )


def _max_retry(url, reason):
    pool = urllib3.HTTPConnectionPool("service.invalid")
    return urllib3.exceptions.MaxRetryError(pool, url, reason=reason)


@budget(load="pure")
@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timed out"),
        urllib3.exceptions.ReadTimeoutError(urllib3.HTTPConnectionPool("service.invalid"), URL, "timed out"),
        _max_retry(URL, ConnectionRefusedError("refused")),
        urllib3.exceptions.ProtocolError("broken"),
        ConnectionResetError("reset"),
        http_error(429),
        http_error(500),
        http_error(503),
    ],
    ids=["timeout", "read-timeout", "refused", "protocol", "reset", "429", "500", "503"],
)
def test_a_failed_request_is_sent_again_and_its_answer_returned(monkeypatch, clock, failure):
    urlopen = scripted(monkeypatch, failure, Reply({"ok": True}))
    assert http.Service("svc").request("GET", URL).parse(json.loads) == {"ok": True}, "SPEC 'Services': retried"
    assert len(urlopen.requests) == 2
    assert clock.sleeps == [2]


@budget(load="pure")
def test_back_off_doubles_over_4_retries_then_the_service_is_unreachable(monkeypatch, clock):
    urlopen = scripted(monkeypatch, *[TimeoutError("timed out")] * 5)
    service = http.Service("svc")
    with pytest.raises(Unreachable) as e:
        service.request("GET", URL + "?apiKey=hunter2")
    assert e.value.service == "svc"
    assert "timed out" in str(e.value)
    assert "hunter2" not in str(e.value)
    assert len(urlopen.requests) == 5, "SPEC 'Services': 4 retries, 2 4 8 16 s"
    assert clock.sleeps == [2, 4, 8, 16], "SPEC 'Services': 4 retries, 2 4 8 16 s"


@budget(load="pure")
def test_a_request_waits_its_own_list_and_its_last_try_counts(monkeypatch, clock):
    urlopen = scripted(monkeypatch, *[http_error(503)] * 5, Reply({"ok": True}))
    got = http.Service("svc").request("GET", URL, waits=(10, 20, 60, 180, 300))
    assert got.parse(json.loads) == {"ok": True}, "the answer after the last wait is returned"
    assert len(urlopen.requests) == 6
    assert clock.sleeps == [10, 20, 60, 180, 300], "SPEC 'Services': each retry waits its own list's seconds"


@budget(load="pure")
def test_no_waits_send_once(monkeypatch, clock):
    urlopen = scripted(monkeypatch, http_error(503))
    with pytest.raises(Unreachable, match="HTTP 503"):
        http.Service("svc").request("GET", URL, waits=())
    assert len(urlopen.requests) == 1, "waits=() sends the request once"
    assert clock.sleeps == [], "and waits for nothing"


@budget(load="pure")
@pytest.mark.parametrize("status", [429, 502, 503, 504])
@pytest.mark.usefixtures("clock")
def test_these_statuses_after_the_retries_are_unreachable(monkeypatch, status):
    scripted(monkeypatch, *[http_error(status) for _ in range(5)])
    with pytest.raises(Unreachable, match=f"HTTP {status}"):
        http.Service("svc").request("GET", URL)


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_http_500_after_waits_marks_service_unreachable_while_no_wait_does_not(monkeypatch):
    """Default 500 does not mark down; mark_down_on_5xx=True marks down after waits, not waits=()/(0,)."""
    urlopen = scripted(monkeypatch, *[http_error(500, b"boom") for _ in range(5)])
    service = http.Service("svc")
    with pytest.raises(http.HttpError) as e:
        service.request("GET", URL)
    assert (e.value.status, e.value.body) == (500, b"boom")
    assert len(urlopen.requests) == 5
    scripted(monkeypatch, Reply())
    assert service.request("GET", URL).status == 200, "default mark_down_on_5xx=False leaves the service usable"

    svc_down = http.Service("svc-down")
    scripted(monkeypatch, *[http_error(500, b"boom") for _ in range(5)])
    with pytest.raises(http.HttpError) as e2:
        svc_down.request("GET", URL, mark_down_on_5xx=True)
    assert (e2.value.status, e2.value.body) == (500, b"boom")
    followup = scripted(monkeypatch, Reply())
    with pytest.raises(Unreachable, match="HTTP 500"):
        svc_down.request("GET", URL)
    assert followup.requests == [], "mark_down_on_5xx=True after waits marks the service unreachable for later calls"

    for waits in ((), (0,)):
        svc = http.Service("svc-nowait")
        scripted(monkeypatch, *[http_error(500, b"boom") for _ in range(len(waits) + 1)])
        with pytest.raises(http.HttpError) as err:
            svc.request("GET", URL, waits=waits, mark_down_on_5xx=True)
        assert err.value.status == 500
        scripted(monkeypatch, Reply())
        assert svc.request("GET", URL).status == 200, f"waits={waits!r} does not mark the service unreachable"


@budget(load="pure")
@pytest.mark.parametrize("status", [501, 505, 507])
@pytest.mark.usefixtures("clock")
def test_other_statuses_of_500_or_above_fail_after_their_retries(monkeypatch, status):
    urlopen = scripted(monkeypatch, *[http_error(status) for _ in range(5)])
    with pytest.raises(http.HttpError) as e:
        http.Service("svc").request("GET", URL)
    assert e.value.status == status, "SPEC 'Services': 500 or above is retried"
    assert len(urlopen.requests) == 5, "SPEC 'Services': 500 or above is retried"


@budget(load="pure")
def test_a_truncated_or_unreadable_reply_is_retried(monkeypatch, clock):
    urlopen = scripted(monkeypatch, urllib3.exceptions.ProtocolError("incomplete read"), Reply())
    assert http.Service("svc").request("GET", URL).status == 200
    assert len(urlopen.requests) == 2
    assert clock.sleeps == [2]


@budget(load="pure")
@pytest.mark.parametrize("url", ["localhost:5000/api", "file:///etc/passwd", "kavita.invalid/api?apiKey=hunter2"])
def test_a_url_that_is_not_http_is_refused_at_once(monkeypatch, clock, url):
    urlopen = scripted(monkeypatch)
    service = http.Service("svc")
    with pytest.raises(ValueError, match="not an http or https URL") as e:
        service.request("GET", url)
    assert urlopen.requests == [], "a wrong setting is not a service that is down"
    assert clock.sleeps == [], "a wrong setting is not a service that is down"
    assert "hunter2" not in str(e.value)
    scripted(monkeypatch, Reply())
    assert service.request("GET", URL).status == 200, "the service is not marked unreachable"


@budget(load="pure")
@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_other_4xx_fail_at_once(monkeypatch, clock, status):
    urlopen = scripted(monkeypatch, http_error(status, b"why"))
    with pytest.raises(http.HttpError) as e:
        http.Service("svc").request("GET", URL + "?token=abc")
    assert e.value.status == status
    assert len(urlopen.requests) == 1
    assert clock.sleeps == []
    assert "why" in str(e.value), "the message shows the reply, never a secret"
    assert "abc" not in str(e.value), "the message shows the reply, never a secret"


@budget(load="pure")
def test_retry_after_seconds_replace_the_back_off(monkeypatch, clock):
    scripted(monkeypatch, http_error(429, header_values={"Retry-After": "7"}), Reply())
    http.Service("svc").request("GET", URL)
    assert clock.sleeps == [7]


@budget(load="pure")
def test_retry_after_as_a_date_keeps_the_back_off(monkeypatch, clock):
    scripted(monkeypatch, http_error(503, header_values={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), Reply())
    http.Service("svc").request("GET", URL)
    assert clock.sleeps == [2]


@budget(load="pure")
def test_retry_after_above_the_cap_is_unreachable_at_once(monkeypatch, clock):
    urlopen = scripted(monkeypatch, http_error(429, header_values={"Retry-After": "61"}))
    with pytest.raises(Unreachable, match="Retry-After 61"):
        http.Service("svc").request("GET", URL)
    assert len(urlopen.requests) == 1, "SPEC 'Services': above 60 s, at once"
    assert clock.sleeps == [], "SPEC 'Services': above 60 s, at once"


@budget(load="pure")
def test_retry_after_at_the_cap_is_waited(monkeypatch, clock):
    scripted(monkeypatch, http_error(429, header_values={"Retry-After": "60"}), Reply())
    http.Service("svc").request("GET", URL)
    assert clock.sleeps == [60]


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_an_unreachable_service_is_not_asked_again(monkeypatch):
    urlopen = scripted(monkeypatch, *[TimeoutError("timed out")] * 5)
    service = http.Service("svc")
    with pytest.raises(Unreachable):
        service.request("GET", URL)
    with pytest.raises(Unreachable, match="timed out"):
        service.request("GET", URL)
    assert len(urlopen.requests) == 5, "SPEC 'Services': the run does not ask it again"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_another_service_object_is_asked(monkeypatch):
    scripted(monkeypatch, *[TimeoutError("timed out")] * 5, Reply())
    with pytest.raises(Unreachable):
        http.Service("svc").request("GET", URL)
    assert http.Service("svc").request("GET", URL).status == 200, "the mark belongs to 1 run's Service object"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_a_client_can_mark_the_service_unreachable(monkeypatch):
    urlopen = scripted(monkeypatch)
    service = http.Service("svc")
    error = service.mark_unreachable("HTTP 401 twice")
    assert (error.service, error.reason) == ("svc", "HTTP 401 twice")
    with pytest.raises(Unreachable, match="HTTP 401 twice"):
        service.request("GET", URL)
    assert urlopen.requests == []


@budget(load="pure")
@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timed out"),
        urllib3.exceptions.ReadTimeoutError(urllib3.HTTPConnectionPool("service.invalid"), URL, "timed out"),
        _max_retry(
            URL, urllib3.exceptions.ConnectTimeoutError(urllib3.HTTPConnectionPool("service.invalid"), URL, "t")
        ),
    ],
    ids=["builtin", "read", "connect"],
)
def test_a_timeout_not_to_be_retried_raises_timeout_and_marks_nothing(monkeypatch, clock, failure):
    urlopen = scripted(monkeypatch, failure, Reply())
    service = http.Service("svc")
    with pytest.raises(http.HttpTimeoutError):
        service.request("GET", URL, retry_timeout=False)
    assert len(urlopen.requests) == 1
    assert clock.sleeps == []
    assert service.request("GET", URL).status == 200, "the service is still asked"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_other_failures_are_still_retried_without_timeout_retry(monkeypatch):
    urlopen = scripted(monkeypatch, ConnectionResetError("reset"), Reply())
    assert http.Service("svc").request("GET", URL, retry_timeout=False).status == 200
    assert len(urlopen.requests) == 2


@budget(load="pure")
def test_minimum_gap_is_waited_between_requests(monkeypatch, clock):
    scripted(monkeypatch, Reply(), Reply(), Reply())
    service = http.Service("svc", min_gap=2.0)
    service.request("GET", URL)
    assert clock.sleeps == [], "the first request does not wait"
    clock.now += 0.5
    service.request("GET", URL)
    assert clock.sleeps == [1.5], "the rest of the gap is waited"
    clock.now += 5
    service.request("GET", URL)
    assert clock.sleeps == [1.5], "a gap already passed is not waited"


@budget(load="pure")
def test_no_gap_never_sleeps(monkeypatch, clock):
    scripted(monkeypatch, Reply(), Reply())
    service = http.Service("svc")
    service.request("GET", URL)
    service.request("GET", URL)
    assert clock.sleeps == []


@budget(load="pure")
@pytest.mark.parametrize(
    ("url", "want"),
    [
        ("http://h/a?apiKey=s3cret&pluginName=x", "http://h/a?apiKey=REDACTED&pluginName=x"),
        ("http://h/a?APIKEY=s3cret", "http://h/a?APIKEY=REDACTED"),
        ("http://h/a?access_token=t&page=2", "http://h/a?access_token=REDACTED&page=2"),
        ("http://h/a?Password=p&sig=q&auth=r", "http://h/a?Password=REDACTED&sig=REDACTED&auth=REDACTED"),
        ("http://user:pw@h:8080/a?x=1", "http://h:8080/a?x=1"),
        ("http://h/a", "http://h/a"),
        ("http://h/a?seriesId=5&empty=", "http://h/a?seriesId=5&empty="),
    ],
)
def test_redact_url(url, want):
    assert http.redact_url(url) == want


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_requests_are_logged_at_debug_without_secrets(monkeypatch, caplog):
    scripted(monkeypatch, http_error(503), Reply(b"12345"))
    with caplog.at_level(logging.DEBUG, logger="manga_pipeline"):
        http.Service("svc").request("GET", URL + "?apiKey=hunter2")
    assert "hunter2" not in caplog.text, "SPEC 'Services': no log line carries a secret"
    assert "GET http://service.invalid/api/thing?apiKey=REDACTED -> 503" in caplog.text
    assert "-> 200 5 B" in caplog.text
    assert "retry 1 of 4 in 2 s" in caplog.text


@budget(load="pure")
def test_a_mangabaka_search_waits_its_longer_gap_after_any_mangabaka_request(monkeypatch, clock):
    scripted(monkeypatch, Reply({"data": {"id": 1}}), Reply({"data": []}))
    client = sources.MangaBaka()
    client.series("1")
    client.search("Solo Leveling")
    assert clock.sleeps == [pytest.approx(2.1)], (
        "MangaBaka is 1 service: its search keeps 2.1 s from the record call before it"
    )


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_mangabaka_found_unreachable_by_a_search_is_unreachable_for_its_records(monkeypatch):
    urlopen = scripted(monkeypatch, *[http_error(503) for _ in range(len(http.WAITS) + 1)])
    client = sources.MangaBaka()
    with pytest.raises(Unreachable):
        client.search("Solo Leveling")
    with pytest.raises(Unreachable):
        client.series("1")
    assert len(urlopen.requests) == len(http.WAITS) + 1, "MangaBaka found unreachable is asked nothing more in the run"


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_max_retry_error_never_leaks_url_secrets(monkeypatch, caplog):
    secret_url = URL + "?apiKey=hunter2"
    scripted(monkeypatch, *[_max_retry(secret_url, ConnectionRefusedError("refused")) for _ in range(5)])
    with caplog.at_level(logging.DEBUG, logger="manga_pipeline"), pytest.raises(Unreachable) as down:
        http.Service("svc").request("GET", secret_url)
    assert "hunter2" not in str(down.value), "MaxRetryError's raw URL must not leak into Unreachable"
    assert "hunter2" not in caplog.text, "MaxRetryError's raw URL must not leak into logs"
    assert "ConnectionRefusedError" in str(down.value)


@budget(load="pure")
def test_service_reuses_one_pool_manager_per_service_and_disables_transport_retries(monkeypatch, clock):
    pools = []
    retries_seen = []

    def fake_request(pool, _method, _url, **kwargs):
        pools.append(pool)
        retries_seen.append(kwargs.get("retries"))
        return Reply({"ok": True})

    monkeypatch.setattr(http.urllib3.PoolManager, "request", fake_request)
    first = http.Service("svc-a")
    second = http.Service("svc-b")
    first.request("GET", URL)
    first.request("GET", URL)
    second.request("GET", URL)
    assert pools[0] is pools[1], "1 Service reuses 1 PoolManager across requests"
    assert pools[0] is not pools[2], "separate Services own separate PoolManagers"
    assert isinstance(pools[0], urllib3.PoolManager)
    assert all(r is http.REDIRECTS for r in retries_seen)
    assert (http.REDIRECTS.connect, http.REDIRECTS.read, http.REDIRECTS.status, http.REDIRECTS.redirect) == (
        0,
        0,
        0,
        10,
    )
    assert clock.sleeps == []


@budget(load="pure")
@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        (
            urllib3.exceptions.NewConnectionError(urllib3.connection.HTTPConnection("service.invalid"), "refused"),
            "NewConnectionError",
        ),
        (
            urllib3.exceptions.NameResolutionError(
                "service.invalid", urllib3.connection.HTTPConnection("service.invalid"), socket.gaierror("dns")
            ),
            "NameResolutionError",
        ),
    ],
    ids=["new-conn", "name-resolution"],
)
def test_new_connection_and_dns_errors_are_not_misclassified_as_timeouts(monkeypatch, clock, reason, kind):
    scripted(monkeypatch, _max_retry(URL, reason), Reply({"ok": True}))
    assert http.Service("svc").request("GET", URL, retry_timeout=False).parse(json.loads) == {"ok": True}
    assert clock.sleeps == [2], "NewConnectionError/NameResolutionError must retry even with retry_timeout=False"
    scripted(monkeypatch, *[_max_retry(URL, reason) for _ in range(5)])
    with pytest.raises(Unreachable) as down:
        http.Service("svc").request("GET", URL)
    assert kind in str(down.value), "must report the connection/DNS error class, not 'timed out'"
    assert "timed out" not in str(down.value)


@budget(load="pure")
@pytest.mark.parametrize("status", [301, 302, 304])
def test_unfollowed_3xx_responses_fail_as_http_error(monkeypatch, clock, status):
    urlopen = scripted(monkeypatch, Reply(b"redirect", status=status))
    with pytest.raises(http.HttpError) as err:
        http.Service("svc").request("GET", URL)
    assert err.value.status == status
    assert len(urlopen.requests) == 1
    assert clock.sleeps == []


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_malformed_url_and_request_errors_never_leak_secrets(monkeypatch, caplog):
    bad_port = "https://discord.invalid:99999/api/webhooks/123/secret-token"
    service = http.Service("discord", shown=lambda _u: "discord webhook")
    with pytest.raises(ValueError, match="discord webhook") as bad:
        service.request("POST", bad_port)
    assert "secret-token" not in str(bad.value)

    secret_url = URL + "?apiKey=hunter2"
    scripted(monkeypatch, urllib3.exceptions.LocationParseError(secret_url))
    with pytest.raises(http.InvalidRedirectError, match="invalid URL") as redir:
        http.Service("svc").request("GET", secret_url)
    assert "hunter2" not in str(redir.value)

    scripted(monkeypatch, *[_max_retry(secret_url, None) for _ in range(5)])
    with caplog.at_level(logging.DEBUG, logger="manga_pipeline"), pytest.raises(Unreachable) as down:
        http.Service("svc").request("GET", secret_url)
    assert "hunter2" not in str(down.value)
    assert "hunter2" not in caplog.text


@budget(load="pure")
@pytest.mark.usefixtures("clock")
def test_invalid_redirect_raises_invalid_redirect_http_error(monkeypatch):
    """M17: urllib3 LocationValueError from _send raises InvalidRedirectError (an HttpError subclass, status=0)."""
    scripted(monkeypatch, urllib3.exceptions.LocationParseError("linewebtoon://episode"))
    with pytest.raises(http.InvalidRedirectError) as err:
        http.Service("svc").request("GET", URL)
    assert isinstance(err.value, http.HttpError)
    assert err.value.status == 0
    assert err.value.body == b""


@budget(load="pure")
def test_retry_after_parses_fractional_ascii_and_rejects_invalid_values(monkeypatch, clock):
    """Minor #19: Retry-After parses fractional ASCII seconds via ceil and ignores invalid values."""
    scripted(monkeypatch, Reply(b"", status=429, header_values={"Retry-After": "3.5"}), Reply())
    http.Service("svc").request("GET", URL, waits=(2,))
    assert clock.sleeps == [4], "fractional Retry-After rounds up via ceil"

    scripted(monkeypatch, Reply(b"", status=429, header_values={"Retry-After": "65.2"}))
    with pytest.raises(Unreachable, match="Retry-After 66 s"):
        http.Service("svc").request("GET", URL, waits=(2,))

    for bad in ("-5", "nan", "inf", "9" * 400, "\uff11\uff10", "Wed, 21 Oct 2026 07:28:00 GMT"):
        clock.sleeps.clear()
        scripted(monkeypatch, Reply(b"", status=429, header_values={"Retry-After": bad}), Reply())
        http.Service("svc").request("GET", URL, waits=(2,))
        assert clock.sleeps == [2], f"invalid Retry-After={bad!r} falls back to default wait"


@budget(load="pure")
def test_http_error_formatting_bad_utf8_and_not_json_error_attributes(monkeypatch, clock):
    """Checks HttpError empty/non-UTF-8 body formatting and NotJsonError status/body attributes."""
    empty_err = http.HttpError(500, "https://example.invalid/p", b"")
    assert str(empty_err) == "HTTP 500 from https://example.invalid/p"

    bad_utf8 = http.HttpError(502, "https://example.invalid/p", b"\xffbad")
    assert "\ufffdbad" in str(bad_utf8)

    scripted(monkeypatch, Reply(b"not-json", status=200))
    resp = http.Service("svc").request("GET", URL)
    with pytest.raises(http.NotJsonError) as err:
        resp.parse(json.loads)
    assert err.value.status == 200
    assert err.value.body == b"not-json"
    assert clock.sleeps == []


@budget(load="pure")
def test_service_default_timeout_is_60_and_sub_second_min_gap_sleeps(monkeypatch, clock):
    """Verifies Service.request defaults timeout to 60s and sleeps for sub-second min_gap (> 0)."""
    urlopen = scripted(monkeypatch, Reply(), Reply())
    svc = http.Service("svc", min_gap=0.5)
    svc.request("GET", URL)
    svc.request("GET", URL)
    assert urlopen.timeouts == [60, 60]
    assert clock.sleeps == [0.5]


@budget(load="pure")
def test_http_500_respects_mark_down_on_5xx_and_retry_after_waits(monkeypatch, clock):
    """Retry-After > 0 on waits=(0,) counts as waited and marks down only when mark_down_on_5xx=True."""
    svc = http.Service("svc-default")
    scripted(monkeypatch, http_error(500, header_values={"Retry-After": "5"}), http_error(500))
    with pytest.raises(http.HttpError) as err:
        svc.request("GET", URL, waits=(0,))
    assert err.value.status == 500
    assert clock.sleeps == [5], "Retry-After waited 5 s"
    scripted(monkeypatch, Reply())
    assert svc.request("GET", URL).status == 200, "default mark_down_on_5xx=False keeps service up even after wait"

    clock.sleeps.clear()
    svc2 = http.Service("svc-ra")
    scripted(monkeypatch, http_error(500, header_values={"Retry-After": "5"}), http_error(500))
    with pytest.raises(http.HttpError):
        svc2.request("GET", URL, waits=(0,), mark_down_on_5xx=True)
    assert clock.sleeps == [5], "Retry-After waited 5 s"
    with pytest.raises(Unreachable, match="HTTP 500"):
        svc2.request("GET", URL)
