"""Day 3 checks: eval metrics, question validation, table output. Offline, no models needed.

Run with `python tests/test_day3.py` (or pytest).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest import Chunk  # noqa: E402
from app.retriever import Hit  # noqa: E402
from eval.run_eval import (  # noqa: E402
    evaluate, format_misses, format_table, score_question, summarize, validate_questions,
)


def test_score_question_hit_recall_and_rank():
    s = score_question(["x.py", "a.py", "y.py"], ["a.py", "b.py"])
    assert s == {"hit": True, "recall": 0.5, "rr": 0.5}
    s = score_question(["a.py", "b.py"], ["a.py", "b.py"])
    assert s == {"hit": True, "recall": 1.0, "rr": 1.0}
    s = score_question(["x.py"], ["a.py"])
    assert s == {"hit": False, "recall": 0.0, "rr": 0.0}
    assert score_question([], ["a.py"])["hit"] is False


def test_summarize_handles_empty_and_averages():
    assert summarize([])["n"] == 0
    rows = [score_question(["a.py"], ["a.py"]), score_question(["z.py"], ["a.py"])]
    s = summarize(rows)
    assert (s["n"], s["hits"], s["hit_at_k"], s["recall_at_k"], s["mrr"]) == (2, 1, 0.5, 0.5, 0.5)


class FakeRetriever:
    """Returns chunks from a fixed script so the metric plumbing can be checked exactly."""

    def __init__(self, script):
        self.script = script

    def search(self, query, k=5, mode="hybrid"):
        paths = self.script[mode][query][:k]
        return [Hit(Chunk(f"{p}:1-2", p, 1, 2, "function", "f", "t"), 1.0, i + 1) for i, p in enumerate(paths)]


def test_evaluate_collapses_chunks_to_distinct_files_in_rank_order():
    qs = [{"question": "q one is long", "expected_files": ["b.py"]}]
    r = FakeRetriever({"bm25": {"q one is long": ["a.py", "a.py", "b.py", "c.py"]}})
    rows = evaluate(r, qs, "bm25", k=5)
    assert rows[0]["retrieved"] == ["a.py", "b.py", "c.py"]
    assert rows[0]["hit"] and rows[0]["rr"] == 0.5


def test_table_pools_repos_and_lists_misses():
    hit = [score_question(["a.py"], ["a.py"]) | {"question": "q", "expected": ["a.py"], "retrieved": ["a.py"]}]
    miss = [score_question(["z.py"], ["a.py"]) | {"question": "why?", "expected": ["a.py"], "retrieved": ["z.py"]}]
    per_repo = {"o/one": {"bm25": hit, "hybrid": hit}, "o/two": {"bm25": miss, "hybrid": hit}}
    table = format_table(per_repo, ("bm25", "hybrid"), 5)
    lines = table.splitlines()
    assert lines[0].startswith("| Retriever | o/one Hit@5 | o/two Hit@5 | Overall Hit@5")
    assert "| bm25 | 1/1 | 0/1 | 1/2 (50%) | 0.50 | 0.50 |" in lines
    assert "| hybrid | 1/1 | 1/1 | 2/2 (100%) | 1.00 | 1.00 |" in lines
    assert "why?" in format_misses(miss) and format_misses(hit).strip() == "(none)"


def _data(**over):
    d = {"repo_url": "https://github.com/o/r",
         "questions": [{"question": f"how does feature {i} work?", "expected_files": ["src/a.py"]} for i in range(20)]}
    d.update(over)
    return d


def test_validation_accepts_a_clean_file():
    errors, warnings = validate_questions(_data(), {"src/a.py", "src/b.py"})
    assert errors == [] and warnings == []


def test_validation_catches_typos_placeholders_and_duplicates():
    paths = {"src/a.py"}
    bad = _data(questions=[
        {"question": "how does feature one work?", "expected_files": ["src/typo.py"]},
        {"question": "TODO: write this question later", "expected_files": ["src/a.py"]},
        {"question": "how does feature one work?", "expected_files": ["src/a.py"]},   # duplicate of the first
        {"question": "short?", "expected_files": ["src/a.py"]},
        {"question": "what handles requests here?", "expected_files": []},
        {"question": "what handles errors in here?", "expected_files": ["src/a.py", "src/a.py"]},
    ])
    errors, warnings = validate_questions(bad, paths)
    text = "\n".join(errors)
    assert "'src/typo.py' was not indexed" in text
    assert "Q2: still contains TODO" in text
    assert "Q3: duplicate question" in text
    assert "Q4: question text missing or too short" in text
    assert "Q5: expected_files must be a non-empty list" in text
    assert "Q6: expected_files has duplicates" in text
    assert any("6 questions" in w for w in warnings)

    errors, _ = validate_questions(_data(repo_url="https://github.com/OWNER/REPO"), paths)
    assert any("placeholder" in e for e in errors)
    errors, _ = validate_questions({"repo_url": "https://github.com/o/r", "questions": []}, paths)
    assert errors


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
