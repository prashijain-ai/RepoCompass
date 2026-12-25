"""Tests for background indexing (/prepare, /status) and the served page. Offline.

Needs fastapi; skipped otherwise. Run with `python tests/test_prepare.py` (or pytest).
"""
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Skip(Exception):
    pass


def _main():
    try:
        import fastapi  # noqa: F401
    except ImportError:
        raise Skip("fastapi not installed")
    from app import main
    return main


def _http_status(fn):
    try:
        fn()
    except Exception as e:  # HTTPException
        return getattr(e, "status_code", None)
    return None


def _reset(main):
    main._indexes.clear()
    main._status.clear()
    main._builds.clear()


def _wait_for(main, url, want, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        st = main.status(url)
        if st.state == want:
            return st
        time.sleep(0.02)
    raise AssertionError(f"never reached state {want!r}; last: {st}")


REQ = types.SimpleNamespace(headers={"x-forwarded-for": "7.7.7.7"}, client=None)
URL = "https://github.com/Owner/Repo"


def test_prepare_builds_in_background_and_reports_stages():
    main = _main()
    from app.schemas import PrepareRequest
    _reset(main)
    release = threading.Event()

    def fake_get_index(repo_url, progress=None):
        progress("cloning")
        progress("embedding")
        release.wait(5)
        main._indexes["owner/repo"] = object()

    with patch.object(main, "get_index", fake_get_index):
        first = main.prepare(PrepareRequest(repo_url=URL), REQ)
        assert first.state == "building"
        st = None
        end = time.time() + 5
        while time.time() < end:
            st = main.status(URL)
            if st.stage == "embedding":
                break
            time.sleep(0.02)
        assert st.state == "building" and st.stage == "embedding"
        again = main.prepare(PrepareRequest(repo_url=URL), REQ)   # no second build while one is running
        assert again.state == "building" and len(main._builds["7.7.7.7"]) == 1
        release.set()
        assert _wait_for(main, URL, "ready").stage == "ready"
    _reset(main)


def test_prepare_for_a_cached_repo_is_instant_and_free():
    main = _main()
    from app.schemas import PrepareRequest
    _reset(main)
    main._indexes["owner/repo"] = object()

    def boom(*a, **k):
        raise AssertionError("must not build a cached repo")

    with patch.object(main, "get_index", boom):
        assert main.prepare(PrepareRequest(repo_url=URL), REQ).state == "ready"
    assert not main._builds
    _reset(main)


def test_build_errors_are_reported_and_a_retry_is_allowed():
    main = _main()
    from app.schemas import PrepareRequest
    _reset(main)

    def too_big(repo_url, progress=None):
        raise main.HTTPException(413, "Repo has 9000 chunks (limit 8000)")

    with patch.object(main, "get_index", too_big):
        main.prepare(PrepareRequest(repo_url=URL), REQ)
        st = _wait_for(main, URL, "error")
        assert "9000 chunks" in st.error

    def works(repo_url, progress=None):
        main._indexes["owner/repo"] = object()

    with patch.object(main, "get_index", works):
        # The fake build can finish before prepare() returns, so "ready" is also a valid answer here.
        assert main.prepare(PrepareRequest(repo_url=URL), REQ).state in ("building", "ready")
        _wait_for(main, URL, "ready")
    _reset(main)


def test_unexpected_crash_does_not_leave_repo_stuck_building():
    main = _main()
    from app.schemas import PrepareRequest
    _reset(main)

    def crash(repo_url, progress=None):
        raise KeyError("boom")

    with patch.object(main, "get_index", crash):
        main.prepare(PrepareRequest(repo_url=URL), REQ)
        st = _wait_for(main, URL, "error")
        assert "Unexpected error" in st.error and "boom" not in st.error  # no internals leaked
    _reset(main)


def test_bad_urls_and_build_limit():
    main = _main()
    from app.schemas import PrepareRequest
    _reset(main)
    assert _http_status(lambda: main.prepare(PrepareRequest(repo_url="https://evil.com/a/b"), REQ)) == 400
    assert _http_status(lambda: main.status("not a url")) == 400
    assert main.status("https://github.com/a/b").state == "idle"

    with patch.object(main, "get_index", lambda u, p=None: None), patch.object(main, "BUILD_LIMIT", 1):
        main.prepare(PrepareRequest(repo_url="https://github.com/a/one"), REQ)
        assert _http_status(lambda: main.prepare(PrepareRequest(repo_url="https://github.com/a/two"), REQ)) == 429
    time.sleep(0.1)
    _reset(main)


def test_evicted_repo_is_idle_not_stale_ready():
    main = _main()
    _reset(main)
    main._status["owner/repo"] = {"state": "ready", "stage": "ready", "error": None}  # was built, then evicted
    assert main.status(URL).state == "idle"
    _reset(main)


def test_home_serves_the_page_with_a_content_security_policy():
    main = _main()
    resp = main.home()
    assert Path(resp.path).name == "index.html" and Path(resp.path).exists()
    csp = resp.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "connect-src 'self'" in csp
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    html = Path(resp.path).read_text(encoding="utf-8")
    assert "innerHTML" not in html  # server text must only ever be inserted as text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except Skip as why:
                print("skip", name, f"({why})")
