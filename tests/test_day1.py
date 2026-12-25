"""Day 1 checks. Run with `python tests/test_day1.py` (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest import chunk_file, clone_repo  # noqa: E402
from app.retriever import rrf_fuse, tokenize  # noqa: E402

SRC = '''import os

X = 1


def alpha():
    return 1


@decorator
def beta():
    return 2


class Gamma:
    def method(self):
        return 3
'''


def test_python_split_on_def_and_class():
    chunks = chunk_file("m.py", SRC, min_chars=0)
    assert [c.kind for c in chunks] == ["module", "function", "function", "class"]
    assert [c.symbol for c in chunks] == ["", "alpha", "beta", "Gamma"]
    assert chunks[2].text.startswith("@decorator")  # decorator stays with its function
    assert "def method" in chunks[3].text           # methods stay inside their class


def test_small_segments_merge_by_default():
    chunks = chunk_file("m.py", SRC)
    assert len(chunks) == 1 and chunks[0].kind == "block"


def test_oversized_function_falls_back_to_windows():
    big = "def big():\n" + "\n".join(f"    x{i} = {i}" for i in range(400)) + "\n"
    chunks = chunk_file("big.py", big, max_chars=500, overlap=60)
    assert len(chunks) > 1
    assert all(c.kind == "function" and c.symbol == "big" for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 401
    for a, b in zip(chunks, chunks[1:]):
        assert a.start_line < b.start_line <= a.end_line + 1


def test_non_python_is_plain_text():
    chunks = chunk_file("README.md", "# Title\n\nSome text.\n")
    assert len(chunks) == 1 and chunks[0].kind == "text"


def test_clone_rejects_non_github_urls():
    for bad in ["git@github.com:a/b.git", "https://evil.com/a/b", "file:///etc/passwd", "--upload-pack=x"]:
        try:
            clone_repo(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_tokenize_splits_identifiers_and_drops_stopwords():
    assert {"getusername", "get", "user", "name"} <= set(tokenize("getUserName"))
    assert {"parse", "http", "response"} <= set(tokenize("parse_http_response"))
    assert {"http", "server"} <= set(tokenize("HTTPServer"))
    assert tokenize("where is the parser") == ["parser"]


def test_rrf_rewards_agreement_between_rankers():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 9]])
    assert sorted(fused, key=fused.get, reverse=True) == [1, 3, 2, 9]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
