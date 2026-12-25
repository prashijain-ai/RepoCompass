"""Day 2 - GitHub REST helpers. Public data only; free with or without a token.

Unauthenticated: ~60 requests/hour. With a free personal access token in GITHUB_TOKEN
(no scopes needed for public repos): ~5,000/hour.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

API = "https://api.github.com"
# Tried in order until we have enough issues. Repos name these labels differently.
LABELS = ("good first issue", "good-first-issue", "help wanted", "beginner")
CACHE_TTL_SECONDS = 15 * 60
BODY_CHARS = 600


class GitHubError(RuntimeError):
    pass


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    url: str
    labels: tuple[str, ...]
    body: str
    comments: int


def _get_json(url: str, token: str | None = None, timeout: int = 15):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "RepoCompass/0.1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            raise GitHubError("GitHub API rate limit reached (a free GITHUB_TOKEN raises it to 5,000/hour)") from e
        if e.code == 404:
            raise GitHubError("repo not found, or not public") from e
        raise GitHubError(f"GitHub API error {e.code}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise GitHubError(f"could not reach GitHub: {e}") from e


_cache: dict[tuple[str, str], tuple[float, list[Issue]]] = {}


def fetch_good_first_issues(owner: str, name: str, token: str | None = None, limit: int = 10) -> list[Issue]:
    """Open, unassigned, non-PR issues with a beginner-friendly label, newest activity first."""
    key = (owner.lower(), name.lower())
    cached = _cache.get(key)
    if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1][:limit]

    token = token or os.environ.get("GITHUB_TOKEN")
    found: dict[int, Issue] = {}
    for label in LABELS:
        qs = urllib.parse.urlencode(
            {"state": "open", "labels": label, "sort": "updated", "direction": "desc", "per_page": 30}
        )
        for item in _get_json(f"{API}/repos/{owner}/{name}/issues?{qs}", token):
            if "pull_request" in item or item.get("assignee"):  # PRs show up here; assigned = taken
                continue
            found.setdefault(
                item["number"],
                Issue(
                    number=item["number"],
                    title=item["title"],
                    url=item["html_url"],
                    labels=tuple(lb["name"] for lb in item.get("labels", [])),
                    body=(item.get("body") or "")[:BODY_CHARS],
                    comments=item.get("comments", 0),
                ),
            )
        if len(found) >= limit:
            break

    issues = list(found.values())[:limit]
    _cache[key] = (time.time(), issues)
    return issues
