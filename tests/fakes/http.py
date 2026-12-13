"""Stand-ins for the HTTP transport: a clock, PoolManager replies, and a Service that answers from canned replies."""

import json
import urllib.parse
from dataclasses import dataclass

import urllib3

from manga_pipeline.clients import http
from manga_pipeline.errors import Unreachable


class Clock:
    """Stands in for the time module in clients.http: sleep advances monotonic."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def headers(values=None):
    return urllib3.HTTPHeaderDict(values or {})


class Reply:
    """What urllib3.PoolManager.request returns: status, headers and data."""

    def __init__(self, body: object = b"{}", status=200, header_values=None):
        self.status = status
        self.headers = headers({"Content-Type": "application/json", **(header_values or {})})
        self.data = body if isinstance(body, bytes) else json.dumps(body).encode()


def http_error(status, body=b"", header_values=None):
    return Reply(body, status=status, header_values=header_values)


@dataclass(frozen=True)
class SentRequest:
    method: str
    full_url: str
    data: bytes | None
    headers: urllib3.HTTPHeaderDict

    @property
    def host(self):
        return urllib.parse.urlsplit(self.full_url).netloc

    def get_method(self):
        return self.method

    def get_header(self, name):
        return self.headers.get(name)


class Transport:
    """Stands in for urllib3.PoolManager.request.

    Answers each call with the next scripted item (a Reply to return or an exception to raise) and records the
    requests and timeouts.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.timeouts = []

    def __call__(self, method, url, **kwargs):
        self.requests.append(
            SentRequest(method, url, kwargs.get("body"), urllib3.HTTPHeaderDict(kwargs.get("headers") or {}))
        )
        self.timeouts.append(kwargs.get("timeout"))
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def reply(value, header_values=None, service="canned"):
    """Return an http.Response of service carrying value: bytes as they are, anything else as JSON."""
    body = value if isinstance(value, bytes) else json.dumps(value).encode()
    content_type = "application/octet-stream" if isinstance(value, bytes) else "application/json"
    return http.Response(service, 200, headers({"Content-Type": content_type, **(header_values or {})}), body)


class Each(list):
    """Answers of a CannedService entry, 1 per request in order."""


class CannedService(http.Service):
    """A Service that sends nothing.

    Each request is recorded in `sent` as (method, path with query, json) and answered by the first entry of `answers`
    ({path prefix: value}) its path starts with. A value is the reply's JSON, bytes for a raw body, an http.Response, an
    exception to raise, or a callable(method, path, json) returning one of those; an Each is used up 1 item per request.
    No entry = AssertionError.
    """

    def __init__(self, name, answers=None):
        super().__init__(name)
        self.answers = answers or {}
        self.sent = []
        self.options = []  # (timeout, retry_timeout) per request
        self.waits = []
        self.min_gaps = []

    def request(  # noqa: PLR0913  # mirrors the real Service.request signature
        self,
        method,
        url,
        *,
        headers=None,
        json=None,
        timeout=60,
        retry_timeout=True,
        waits=http.WAITS,
        min_gap=None,
        mark_down_on_5xx=False,
    ):
        del mark_down_on_5xx
        if self._down is not None:
            raise Unreachable(self.name, self._down)
        self._prepare(method, url, headers, json)
        parts = urllib.parse.urlsplit(url)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        self.sent.append((method, path, json))
        self.options.append((timeout, retry_timeout))
        self.waits.append(waits)
        self.min_gaps.append(min_gap)
        self.headers = headers
        for prefix, answer in self.answers.items():
            if path.startswith(prefix):
                value = answer.pop(0) if isinstance(answer, Each) else answer
                if callable(value):
                    value = value(method, path, json)
                if isinstance(value, BaseException):
                    raise value
                return value if isinstance(value, http.Response) else reply(value, service=self.name)
        msg = f"CannedService {self.name}: no answer for {method} {path}"
        raise AssertionError(msg)


class NoNetwork(http.Service):
    """The Service of a fake client: any request means the fake misses an override."""

    def request(self, method, url, **_kwargs):
        msg = f"{self.name} fake: unexpected request {method} {http.redact_url(url)}"
        raise AssertionError(msg)
