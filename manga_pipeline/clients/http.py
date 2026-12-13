"""The HTTP layer of every service call (SPEC "Services").

Retries, the per-service minimum gap, what counts as unreachable, and logging without secrets.

A client owns 1 Service per run. The Service remembers that it was found unreachable, so the run asks it no more.
"""

import json as jsonlib
import logging
import math
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus

import urllib3
import urllib3.exceptions
import urllib3.util

from manga_pipeline.errors import Unreachable

log = logging.getLogger(__name__)
WAITS = (2, 4, 8, 16)  # seconds before each retry of a failed request; their count is the retries
MAX_RETRY_AFTER = 60  # seconds; a service asking for longer is unreachable at once
UNREACHABLE_STATUS = frozenset({429, 502, 503, 504})
SECRET_WORDS = ("key", "token", "secret", "pass", "auth", "sig")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
BODY_SHOWN = 200  # characters of an error reply shown in its message
# Follow redirects without urllib3 retrying network/status errors; Service.request owns retries and backoff.
REDIRECTS = urllib3.Retry(total=None, connect=0, read=0, status=0, other=0, redirect=10, raise_on_redirect=False)


class HttpError(Exception):
    """The service answered with a status that is a failure of the request (SPEC "Services")."""

    def __init__(self, status: int, url: str, body: bytes) -> None:
        """Store the reply's status and body; the message names the status, the redacted URL and the body's start."""
        text = body.decode("utf-8", "replace").strip()[:BODY_SHOWN]
        super().__init__(f"HTTP {status} from {redact_url(url)}" + (f": {text}" if text else ""))
        self.status = status
        self.body = body


class HttpTimeoutError(Exception):
    """A request sent with retry_timeout=False timed out; the service is not marked unreachable."""


class NotJsonError(HttpError):
    """A reply read as JSON is not JSON (SPEC "Services"): a bot check's HTML page, say.

    A failure of the request, as an HttpError is; its status is the reply's own.
    """

    def __init__(self, service: str, status: int, content_type: str | None, body: bytes) -> None:
        """Store the reply's status and body; the message names the service, the status and the content type."""
        Exception.__init__(self, f"{service}: HTTP {status} reply is not JSON (Content-Type {content_type})")
        self.status = status
        self.body = body


class InvalidRedirectError(HttpError):
    """A remote redirect Location header could not be parsed by urllib3."""

    def __init__(self, service: str, url: str, error_type: str) -> None:
        """Store status 0 and empty body; the message names the service, redacted URL and error type."""
        Exception.__init__(self, f"{service}: invalid URL from {url} ({error_type})")
        self.status = 0
        self.body = b""


@dataclass(frozen=True)
class Response:
    """A service's reply to 1 request: the service's name, the status, the headers and the body."""

    service: str  # the name of the Service that got it
    status: int
    headers: urllib3.HTTPHeaderDict  # the reply's headers: get(name) ignores case
    body: bytes

    def parse[T](self, read: Callable[[bytes], T]) -> T:
        """Return the body as read by `read`, the reader of the reply's JSON shape (it loads the body).

        NotJsonError naming the service, status and content type when the body is not JSON.
        """
        try:
            return read(self.body)
        except ValueError:
            raise NotJsonError(self.service, self.status, self.headers.get("Content-Type"), self.body) from None


def redact_url(url: str) -> str:
    """Return the URL without credentials.

    User info is dropped, and the value of every query parameter whose name contains a SECRET_WORDS word (in any case)
    replaced.
    """
    parts = urllib.parse.urlsplit(url)
    query = [
        (name, "REDACTED" if any(word in name.lower() for word in SECRET_WORDS) else value)
        for name, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    ]
    netloc = parts.netloc.rpartition("@")[2]
    return urllib.parse.urlunsplit(parts._replace(netloc=netloc, query=urllib.parse.urlencode(query)))


@dataclass(frozen=True)
class _Send:
    """1 outgoing HTTP request prepared by Service.request."""

    method: str
    url: str
    shown: str
    headers: Mapping[str, str]
    body: bytes | None


class Service:
    """1 service as 1 run sees it.

    Its name (what Unreachable carries), its minimum gap between requests in seconds, the User-Agent it sends, how its
    messages and logs show a URL (redact_url, or a function hiding a URL that is a secret whole), when it was last
    asked, and whether it was found unreachable.
    """

    def __init__(
        self, name: str, min_gap: float = 0.0, user_agent: str = USER_AGENT, shown: Callable[[str], str] = redact_url
    ) -> None:
        """Store the service's name, minimum gap, User-Agent and URL display; it starts never asked, not unreachable."""
        self.name = name
        self.min_gap = min_gap
        self.user_agent = user_agent
        self.shown = shown
        self._last: float | None = None
        self._down: str | None = None
        self._pool = urllib3.PoolManager()

    def mark_unreachable(self, reason: str) -> Unreachable:
        """Remember the service as unreachable for the rest of the run; returns the Unreachable to raise."""
        self._down = reason
        return Unreachable(self.name, reason)

    def request(  # noqa: PLR0913  # a request's own options, each passed by some caller
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Mapping[str, object] | None = None,
        timeout: float = 60,
        retry_timeout: bool = True,
        waits: tuple[float, ...] = WAITS,
        min_gap: float | None = None,
        mark_down_on_5xx: bool = False,
    ) -> Response:
        """Send 1 request, retried as SPEC "Services" says, and return its Response.

        Raises Unreachable (and marks the service), HttpError, or HttpTimeoutError for a timeout when retry_timeout is
        false. waits are the seconds before each retry; a 5xx reply other than UNREACHABLE_STATUS raises HttpError and,
        when mark_down_on_5xx is true (service-wide calls) and any retry actually waited (> 0 s), also marks the service
        unreachable so later calls in the run do not wait again. waits=() sends it once: a 5xx reply other than
        UNREACHABLE_STATUS is then an HttpError without marking the service. min_gap, when given, replaces the service's
        gap before this request (a call the service limits more). ValueError for a URL that is not http or https: a
        wrong setting, never retried.
        """
        if self._down is not None:
            raise Unreachable(self.name, self._down)
        prepared = self._prepare(method, url, headers, json)
        failed: tuple[int, bytes] | None = None  # bound here: the checker cannot see the loop runs
        problem = ""  # bound here for the same reason
        retries = len(waits)
        waited = False
        for attempt in range(retries + 1):
            self._wait_for_gap(self.min_gap if min_gap is None else min_gap)
            wait = waits[attempt] if attempt < retries else 0
            failed = None  # (status, body) of an HTTP failure; None for a network one
            try:
                reply = self._send(prepared, timeout)
            except urllib3.exceptions.LocationValueError as e:
                raise InvalidRedirectError(self.name, prepared.shown, type(e).__name__) from None
            except (OSError, urllib3.exceptions.HTTPError) as e:
                problem = _network_problem(e, f"{method} {prepared.shown}", timeout, retry_timeout=retry_timeout)
            else:
                if HTTPStatus.OK <= reply.status < HTTPStatus.MULTIPLE_CHOICES:
                    return reply
                failed = (reply.status, reply.body)
                asked = self._asked_wait(reply, prepared.shown)
                problem = f"HTTP {reply.status}"
                if asked is not None:
                    wait = asked
            if attempt < retries:
                retry = f"retry {attempt + 1} of {retries} in {wait} s"
                log.info("%s: %s from %s; %s", self.name, problem, prepared.shown, retry)
                waited |= wait > 0
                time.sleep(wait)
        msg = f"{problem} from {prepared.shown} after {retries} retries"
        raise self._exhausted(failed, prepared.shown, msg, mark_down=mark_down_on_5xx and waited)

    def _exhausted(
        self, failed: tuple[int, bytes] | None, shown: str, msg: str, *, mark_down: bool
    ) -> HttpError | Unreachable:
        if failed is not None and failed[0] not in UNREACHABLE_STATUS:
            if mark_down:
                self.mark_unreachable(msg)
            return HttpError(failed[0], shown, failed[1])
        return self.mark_unreachable(msg)

    def _prepare(
        self, method: str, url: str, headers: Mapping[str, str] | None, json: Mapping[str, object] | None
    ) -> _Send:
        shown = self.shown(url)
        try:
            parsed = urllib3.util.parse_url(url)
        except urllib3.exceptions.LocationParseError:
            msg = f"{self.name}: not a valid http or https URL: {shown}"
            raise ValueError(msg) from None
        if parsed.scheme not in ("http", "https") or not parsed.host:
            msg = f"{self.name}: not an http or https URL: {shown}"
            raise ValueError(msg)
        merged = {"User-Agent": self.user_agent, "Accept": "application/json", **(headers or {})}
        data = None
        if json is not None:
            data = jsonlib.dumps(json).encode()
            merged["Content-Type"] = "application/json"
        return _Send(method, url, shown, merged, data)

    def _asked_wait(self, reply: Response, shown: str) -> int | None:
        """Return the seconds a retried HTTP failure's Retry-After asks for, None when it names none.

        HttpError for a status that is the request's failure (below 500, 429 aside); Unreachable (and the service
        marked) for a Retry-After above MAX_RETRY_AFTER.
        """
        if reply.status != HTTPStatus.TOO_MANY_REQUESTS and reply.status < HTTPStatus.INTERNAL_SERVER_ERROR:
            raise HttpError(reply.status, shown, reply.body)
        asked = _retry_after(reply.headers)
        if asked is not None and asked > MAX_RETRY_AFTER:
            msg = f"HTTP {reply.status} from {shown}, Retry-After {asked} s"
            raise self.mark_unreachable(msg)
        return asked

    def _wait_for_gap(self, min_gap: float) -> None:
        if self._last is not None:
            wait = self._last + min_gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last = time.monotonic()

    def _send(self, req: _Send, timeout: float) -> Response:
        """Send 1 request through this service's pool, logged at debug under its shown (redacted) URL."""
        start = time.monotonic()
        outcome, size = None, 0
        try:
            reply = self._pool.request(
                req.method, req.url, body=req.body, headers=dict(req.headers), timeout=timeout, retries=REDIRECTS
            )
            raw = reply.data
            outcome, size = reply.status, len(raw)
            return Response(self.name, reply.status, reply.headers, raw)
        except Exception as e:
            outcome = type(e).__name__
            raise
        finally:
            log.debug("%s %s -> %s %d B %.3f s", req.method, req.shown, outcome, size, time.monotonic() - start)


def _is_timeout(error: object) -> bool:
    """Return whether error is a real timeout (urllib3's NewConnectionError/NameResolutionError are not)."""
    if isinstance(error, urllib3.exceptions.NewConnectionError):
        return False
    return isinstance(error, (TimeoutError, urllib3.exceptions.TimeoutError))


def _network_problem(
    error: OSError | urllib3.exceptions.HTTPError, sent: str, timeout: float, *, retry_timeout: bool
) -> str:
    """Return how the log names a network failure of the request sent ("METHOD shown URL").

    HttpTimeoutError for a timeout when retry_timeout is false. Unwraps MaxRetryError and omits raw URLs carried on
    RequestError subclasses so query secrets or webhook tokens never enter logs or Unreachable messages.
    """
    reason = error.reason if isinstance(error, urllib3.exceptions.MaxRetryError) else getattr(error, "reason", None)
    timed_out = _is_timeout(error) or _is_timeout(reason)
    if timed_out and not retry_timeout:
        msg = f"{sent} timed out after {timeout} s"
        raise HttpTimeoutError(msg) from None
    if timed_out:
        return f"timed out after {timeout} s"
    detail = reason if isinstance(error, urllib3.exceptions.MaxRetryError) and reason is not None else error
    if isinstance(detail, urllib3.exceptions.RequestError):
        return type(detail).__name__
    return f"{type(detail).__name__}: {detail}"


_RETRY_AFTER_RE = re.compile(r"\d+(?:\.\d+)?", re.ASCII)


def _retry_after(headers: urllib3.HTTPHeaderDict | None) -> int | None:
    """Return the seconds a Retry-After header names (rounded up); None when absent, a date, or invalid."""
    value = (headers.get("Retry-After") or "").strip() if headers is not None else ""
    if not _RETRY_AFTER_RE.fullmatch(value):
        return None
    parsed = float(value)
    return math.ceil(parsed) if math.isfinite(parsed) else None
