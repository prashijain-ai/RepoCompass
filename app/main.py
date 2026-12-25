"""Day 2 - FastAPI service.   Run:  uvicorn app.main:app --reload

Env (all optional except one LLM key unless callers bring their own):
  GEMINI_API_KEY, GROQ_API_KEY   free-tier keys
  GITHUB_TOKEN                   raises GitHub API limit from 60 to 5,000 requests/hour
  MAX_CHUNKS (8000)              repos bigger than this are refused (free CPU embeds slowly)
  RATE_LIMIT_PER_HOUR (30)       per-IP limit for callers that use the server's keys
  PREINDEX_REPOS                 comma-separated owner/repo list to index at startup (max 3, so
                                 demo visitors don't wait for a clone + embedding run)
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse

from .github_api import GitHubError, fetch_good_first_issues
from .ingest import clone_repo, ingest, parse_github_url
from .llm import LLMClient, LLMUnavailable
from .rag import answer_question
from .retriever import HybridRetriever
from .schemas import AskRequest, IssueSummary, PrepareRequest, RepoAnswer, RepoStatus

log = logging.getLogger("RepoCompass")
logging.basicConfig(level=logging.INFO)

MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS", "8000"))
MAX_CACHED_REPOS = 3
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_HOUR", "30"))
BUILD_LIMIT = int(os.environ.get("BUILD_LIMIT_PER_HOUR", "8"))
STATIC_DIR = Path(__file__).parent / "static"
PAGE_HEADERS = {
    # The page loads only its own script/styles plus Google Fonts, and talks only to this server.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
}

def _preindex(repos: list[str]) -> None:
    for r in repos[:MAX_CACHED_REPOS]:
        try:
            get_index(f"https://github.com/{r}")
            log.info("pre-indexed %s", r)
        except Exception as e:  # a bad name or a flaky network must never stop the server starting
            log.warning("pre-index failed for %s: %s", r, e)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    repos = [r.strip() for r in os.environ.get("PREINDEX_REPOS", "").split(",") if r.strip()]
    if repos:  # background thread: the server answers /health immediately while indexing runs
        threading.Thread(target=_preindex, args=(repos,), daemon=True).start()
    yield


app = FastAPI(title="RepoCompass", version="0.1", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Per-repo index cache (in memory; a free Space restarts often, that's fine)
# --------------------------------------------------------------------------- #
@dataclass
class RepoIndex:
    retriever: HybridRetriever
    issues: list
    root: Path


_indexes: "OrderedDict[str, RepoIndex]" = OrderedDict()
_build_lock = threading.Lock()


def get_index(repo_url: str, progress=None) -> RepoIndex:
    step = progress or (lambda _stage: None)  # stages: cloning, chunking, issues, embedding
    owner, name = parse_github_url(repo_url)  # ValueError on anything but a plain GitHub URL
    key = f"{owner}/{name}".lower()
    idx = _indexes.get(key)
    if idx:
        return idx
    with _build_lock:  # one build at a time: keeps a free CPU from thrashing
        idx = _indexes.get(key)
        if idx:
            return idx
        step("cloning")
        root = clone_repo(f"https://github.com/{owner}/{name}")
        step("chunking")
        chunks = ingest(root)
        if not chunks:
            shutil.rmtree(root, ignore_errors=True)
            raise HTTPException(422, "No indexable text files found in that repo.")
        if len(chunks) > MAX_CHUNKS:
            shutil.rmtree(root, ignore_errors=True)
            raise HTTPException(
                413, f"Repo has {len(chunks)} chunks (limit {MAX_CHUNKS}); try a smaller repo or a pre-indexed one."
            )
        step("issues")
        try:
            issues = fetch_good_first_issues(owner, name)
        except GitHubError as e:
            log.warning("issue fetch failed for %s: %s", key, e)
            issues = []
        step("embedding")
        retriever = HybridRetriever(chunks)
        retriever.warm()
        idx = RepoIndex(retriever, issues, root)
        _indexes[key] = idx
        while len(_indexes) > MAX_CACHED_REPOS:  # FIFO eviction, and free the disk too
            _, old = _indexes.popitem(last=False)
            shutil.rmtree(old.root, ignore_errors=True)
        return idx


# --------------------------------------------------------------------------- #
# Tiny per-IP limiter so a shared link can't drain the free quota
# --------------------------------------------------------------------------- #
_calls: dict[str, deque] = {}


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def _check_rate_limit(ip: str) -> None:
    now = time.time()
    q = _calls.setdefault(ip, deque())
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, f"Limit of {RATE_LIMIT} questions/hour reached. Send your own free key in the X-Gemini-Key or X-Groq-Key header to continue.")
    q.append(now)


# --------------------------------------------------------------------------- #
# Background indexing: lets the UI show progress instead of one very long request,
# which a hosting proxy may cut off.
# --------------------------------------------------------------------------- #
_status: dict[str, dict] = {}
_status_lock = threading.Lock()
_builds: dict[str, deque] = {}


def _repo_key(repo_url: str) -> str:
    owner, name = parse_github_url(repo_url)  # ValueError -> caller maps to 400
    return f"{owner}/{name}".lower()


def _check_build_limit(ip: str) -> None:
    now = time.time()
    q = _builds.setdefault(ip, deque())
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= BUILD_LIMIT:
        raise HTTPException(429, f"Limit of {BUILD_LIMIT} newly indexed repositories per hour reached. "
                                 "Pick a repository that is already indexed, or try again later.")
    q.append(now)


def _set_status(key: str, **fields) -> None:
    with _status_lock:
        _status.setdefault(key, {"state": "idle", "stage": "", "error": None}).update(fields)


def _snapshot(key: str) -> RepoStatus:
    if key in _indexes:
        return RepoStatus(state="ready", stage="ready")
    with _status_lock:
        cur = dict(_status.get(key) or {})
    if cur.get("state") in ("building", "error"):  # a stale "ready" (evicted repo) counts as idle
        return RepoStatus(**cur)
    return RepoStatus(state="idle")


def _build_in_background(repo_url: str, key: str) -> None:
    try:
        get_index(repo_url, lambda stage: _set_status(key, stage=stage))
        _set_status(key, state="ready", stage="ready", error=None)
    except HTTPException as e:
        _set_status(key, state="error", error=str(e.detail))
    except (ValueError, RuntimeError) as e:
        _set_status(key, state="error", error=str(e))
    except Exception:  # never leave a repo stuck in "building"
        log.exception("indexing %s crashed", key)
        _set_status(key, state="error", error="Unexpected error while indexing this repository.")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html", headers=PAGE_HEADERS)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "cached_repos": list(_indexes)}


@app.post("/prepare", response_model=RepoStatus)
def prepare(req: PrepareRequest, request: Request) -> RepoStatus:
    """Start indexing a repo in the background (no-op if it is ready or already being built)."""
    try:
        key = _repo_key(req.repo_url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    snap = _snapshot(key)
    if snap.state in ("ready", "building"):
        return snap
    _check_build_limit(_client_ip(request))
    with _status_lock:
        cur = _status.get(key)
        if cur and cur["state"] == "building":  # another request won the race
            return RepoStatus(**cur)
        _status[key] = {"state": "building", "stage": "queued", "error": None}
    owner, name = key.split("/", 1)
    threading.Thread(target=_build_in_background, args=(f"https://github.com/{owner}/{name}", key),
                     daemon=True).start()
    return _snapshot(key)


@app.get("/status", response_model=RepoStatus)
def status(repo_url: str) -> RepoStatus:
    try:
        return _snapshot(_repo_key(repo_url))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/issues", response_model=list[IssueSummary])
def issues(repo_url: str) -> list[IssueSummary]:
    """Good-first-issue list only (no clone, no LLM). Handy for checking the GitHub side."""
    try:
        owner, name = parse_github_url(repo_url)
        found = fetch_good_first_issues(owner, name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except GitHubError as e:
        raise HTTPException(502, str(e))
    return [IssueSummary(number=i.number, title=i.title, url=i.url, labels=list(i.labels)) for i in found]


@app.post("/ask", response_model=RepoAnswer)
def ask(
    req: AskRequest,
    request: Request,
    x_gemini_key: Optional[str] = Header(default=None),
    x_groq_key: Optional[str] = Header(default=None),
) -> RepoAnswer:
    if not (x_gemini_key or x_groq_key):  # bring-your-own-key callers don't spend the shared quota
        _check_rate_limit(_client_ip(request))
    try:
        idx = get_index(req.repo_url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:  # clone failed
        raise HTTPException(502, str(e))
    try:
        result, provider = answer_question(
            req.question, req.skills, idx.retriever, idx.issues, LLMClient(x_gemini_key, x_groq_key)
        )
    except LLMUnavailable as e:
        raise HTTPException(503, f"LLM unavailable: {e}")
    log.info("answered via %s (%d cited files)", provider, len(result.cited_files))
    return result
