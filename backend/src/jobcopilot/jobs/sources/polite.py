"""HTTP fetching for scrapers: robots.txt on every hop, a pause between requests.

The rules from CLAUDE.md are enforced here, not left to each scraper:

* every URL, including each redirect target, is checked against the site's
  robots.txt before it is requested (a redirect into a disallowed path is refused).
  Matching follows RFC 9309 via protego: the most specific rule wins. Python's
  urllib.robotparser uses the first matching rule instead, so "Allow: /" followed by
  "Disallow: /jobs/search?" (devjobs.at) would wrongly allow the search pages;
* requests to a site are spaced at least `delay_s` apart;
* redirects may not leave the site;
* the User-Agent is the honest, generic client name.
"""

import time
from collections.abc import Callable
from urllib.parse import urljoin, urlsplit

import httpx
from protego import Protego

from jobcopilot.jobs.sources.base import USER_AGENT, JobSourceError

MIN_DELAY_S = 2.0
_MAX_REDIRECTS = 5


class RobotsDisallowedError(JobSourceError):
    pass


class PoliteFetcher:
    def __init__(
        self,
        base_url: str,
        *,
        delay_s: float = 3.0,
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._host = urlsplit(self.base_url).netloc
        self.delay_s = max(delay_s, MIN_DELAY_S)
        self._client = client or httpx.Client(timeout=timeout_s)
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self._robots: Protego | None = None
        self.requests = 0

    def get(self, path_or_url: str) -> str:
        """GET a page on this site and return its HTML. Raises JobSourceError."""
        url = urljoin(self.base_url + "/", path_or_url)
        for _ in range(_MAX_REDIRECTS + 1):
            self._check_allowed(url)
            response = self._request(url)
            if response.is_redirect:
                target = urljoin(url, response.headers.get("location", ""))
                if urlsplit(target).netloc != self._host:
                    raise JobSourceError(f"{url} redirects off-site to {target}")
                url = target
                continue
            if response.status_code != 200:
                raise JobSourceError(f"{url} returned HTTP {response.status_code}")
            return response.text
        raise JobSourceError(f"{url}: too many redirects")

    def allowed(self, url: str) -> bool:
        return self._robots_parser().can_fetch(url, USER_AGENT)

    def _check_allowed(self, url: str) -> None:
        if urlsplit(url).netloc != self._host:
            raise JobSourceError(f"{url} is not on {self._host}")
        if not self.allowed(url):
            raise RobotsDisallowedError(f"robots.txt of {self._host} disallows {url}")

    def _robots_parser(self) -> Protego:
        if self._robots is None:
            response = self._request(f"{self.base_url}/robots.txt")
            if response.status_code == 200:
                parser = Protego.parse(response.text)
            elif 400 <= response.status_code < 500:
                parser = Protego.parse("")  # no robots.txt: everything is allowed
            else:
                raise JobSourceError(
                    f"cannot read robots.txt of {self._host} (HTTP {response.status_code})"
                )
            self._robots = parser
        return self._robots

    def _request(self, url: str) -> httpx.Response:
        if self._last_request is not None:
            wait = self.delay_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        try:
            response = self._client.get(
                url, headers={"User-Agent": USER_AGENT}, follow_redirects=False
            )
        except httpx.HTTPError as exc:
            raise JobSourceError(f"request to {url} failed: {exc}") from exc
        finally:
            self._last_request = self._clock()
            self.requests += 1
        return response
