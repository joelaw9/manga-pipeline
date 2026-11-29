"""Stand-in for the Discord webhook client: records each posted text, or raises what a test sets."""

from manga_pipeline.clients import discord, http

from tests.fakes.http import NoNetwork

MAX_UTF16 = 2000


class FakeDiscord(discord.Discord):
    """A Discord client that sends nothing.

    Each post is recorded in `posts`; while `failure` is set, a post raises it instead (and records nothing).
    """

    def __init__(self):
        super().__init__("https://discord.invalid/api/webhooks/0/fake", NoNetwork("discord"))
        self.posts: list[str] = []
        self.failure: BaseException | None = None

    def post(self, text):
        if self.failure is not None:
            raise self.failure
        if not text or not text.strip() or len(text.encode("utf-16-le")) // 2 > MAX_UTF16:
            raise http.HttpError(400, self.url, b'{"content":["Must be 1..2000 characters."]}')
        self.posts.append(text)
