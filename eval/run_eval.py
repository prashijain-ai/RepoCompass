"""Day 3 - retrieval ablation: BM25 vs local embeddings vs hybrid (RRF), file-level.

Run from the repo root (needs the real rank-bm25 + sentence-transformers):

    python -m eval.run_eval eval/questions_repoA.json eval/questions_repoB.json

Question file format (see eval/questions_TEMPLATE.json):

    {"repo_url": "https://github.com/owner/repo",
     "questions": [{"question": "...", "expected_files": ["path/in/repo.py", ...]}]}

Definitions (identical for all three modes, so the comparison is fair):
  * A query retrieves its top-k CHUNKS; they are collapsed to distinct FILES in rank order.
  * Hit@k     = share of questions where at least one expected file is among those files.
  * Recall@k  = average, over questions, of (expected files found / expected files).
  * MRR       = average of 1 / (rank of the first expected file), 0 if none was retrieved.
Expected files must be written BEFORE you look at any retrieval output.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from app.ingest import clone_repo, ingest, parse_github_url
from app.retriever import DEFAULT_MODEL, HybridRetriever, top_files

MODES = ("bm25", "dense", "hybrid")
RESULTS_DIR = Path("eval/results")
EXPECTED_QUESTIONS = 20
MIN_QUESTION_CHARS = 10


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def score_question(ranked_files: list[str], expected: list[str]) -> dict:
    exp = set(expected)
    found = [f for f in ranked_files if f in exp]
    rr = 0.0
    for rank, f in enumerate(ranked_files, start=1):
        if f in exp:
            rr = 1.0 / rank
            break
    return {"hit": bool(found), "recall": len(set(found)) / len(exp), "rr": rr}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "hits": 0, "hit_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    hits = sum(r["hit"] for r in rows)
    return {
        "n": n,
        "hits": hits,
        "hit_at_k": hits / n,
        "recall_at_k": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
    }


def evaluate(retriever, questions: list[dict], mode: str, k: int) -> list[dict]:
    rows = []
    for q in questions:
        ranked = top_files(retriever.search(q["question"], k=k, mode=mode))
        rows.append({"question": q["question"], "expected": q["expected_files"], "retrieved": ranked,
                     **score_question(ranked, q["expected_files"])})
    return rows


# --------------------------------------------------------------------------- #
# Question-file validation (catches typos BEFORE they silently become "misses")
# --------------------------------------------------------------------------- #
def validate_questions(data: dict, indexed_paths: set[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    url = str(data.get("repo_url", ""))
    if "OWNER" in url or "TODO" in url.upper():
        errors.append("repo_url is still a placeholder")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        return errors + ["'questions' must be a non-empty list"], warnings
    if len(questions) != EXPECTED_QUESTIONS:
        warnings.append(f"{len(questions)} questions (plan was {EXPECTED_QUESTIONS})")
    seen: set[str] = set()
    for i, q in enumerate(questions, start=1):
        tag = f"Q{i}"
        text = q.get("question") if isinstance(q, dict) else None
        files = q.get("expected_files") if isinstance(q, dict) else None
        if not isinstance(text, str) or len(text.strip()) < MIN_QUESTION_CHARS:
            errors.append(f"{tag}: question text missing or too short")
            continue
        if "TODO" in text.upper():
            errors.append(f"{tag}: still contains TODO")
        if text.strip().lower() in seen:
            errors.append(f"{tag}: duplicate question")
        seen.add(text.strip().lower())
        if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
            errors.append(f"{tag}: expected_files must be a non-empty list of paths")
            continue
        if len(set(files)) != len(files):
            errors.append(f"{tag}: expected_files has duplicates")
        for f in files:
            if f not in indexed_paths:
                errors.append(
                    f"{tag}: '{f}' was not indexed (typo, wrong path, or the file is skipped: "
                    f"too large / unsupported extension)"
                )
    return errors, warnings


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def format_table(per_repo: dict[str, dict[str, list[dict]]], modes: tuple[str, ...], k: int) -> str:
    repos = list(per_repo)
    head = ["Retriever"] + [f"{r} Hit@{k}" for r in repos] + [f"Overall Hit@{k}", f"Recall@{k}", "MRR"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for mode in modes:
        cells = [mode]
        pooled: list[dict] = []
        for r in repos:
            s = summarize(per_repo[r][mode])
            cells.append(f"{s['hits']}/{s['n']}")
            pooled += per_repo[r][mode]
        o = summarize(pooled)
        cells += [f"{o['hits']}/{o['n']} ({o['hit_at_k']:.0%})", f"{o['recall_at_k']:.2f}", f"{o['mrr']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_misses(rows: list[dict], limit: int = 20) -> str:
    out = []
    for r in rows:
        if not r["hit"]:
            out.append(f"  - {r['question']}\n      expected: {r['expected']}\n      got:      {r['retrieved'][:5]}")
    return "\n".join(out[:limit]) or "  (none)"


def head_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question_files", nargs="+", type=Path)
    ap.add_argument("-k", type=int, default=5, help="chunks retrieved per query (default 5)")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    modes = tuple(args.modes)

    per_repo: dict[str, dict[str, list[dict]]] = {}
    for qfile in args.question_files:
        data = json.loads(qfile.read_text(encoding="utf-8"))
        errs, warns = [], []
        try:
            owner, name = parse_github_url(str(data.get("repo_url", "")))
        except ValueError as e:
            print(f"{qfile}: {e}", file=sys.stderr)
            return 2
        label = f"{owner}/{name}"
        print(f"\n== {label}: cloning + chunking ...", flush=True)
        root = clone_repo(f"https://github.com/{owner}/{name}")
        chunks = ingest(root)
        errs, warns = validate_questions(data, {c.path for c in chunks})
        for w in warns:
            print(f"  warning: {w}")
        if errs:
            print(f"{qfile}: fix these before running:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 2

        print(f"  {len(chunks)} chunks in {len({c.path for c in chunks})} files; building indexes ...", flush=True)
        retriever = HybridRetriever(chunks)
        per_repo[label] = {m: evaluate(retriever, data["questions"], m, args.k) for m in modes}

        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{owner}__{name}.json").write_text(json.dumps({
            "repo": label, "commit": head_commit(root), "k": args.k, "embedding_model": DEFAULT_MODEL,
            "num_chunks": len(chunks),
            "summary": {m: summarize(per_repo[label][m]) for m in modes},
            "rows": per_repo[label],
        }, indent=2), encoding="utf-8")

    table = format_table(per_repo, modes, args.k)
    print("\n" + table)
    if "hybrid" in modes:
        print("\nQuestions hybrid missed (use these for your failure analysis):")
        for label, by_mode in per_repo.items():
            print(f"[{label}]\n{format_misses(by_mode['hybrid'])}")
    (args.out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved per-question results and summary.md to {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
