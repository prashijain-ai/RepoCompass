"""Day 1 - ingestion: get a repo onto disk and split it into retrievable chunks.

Python files are split at top-level ``def`` / ``class`` boundaries first (decorators
stay attached). Tiny neighbours are merged, and any oversized piece falls back to
line-aligned windows with a character budget, so every chunk keeps real line
numbers for citations. Every other text file goes straight to the windowed splitter.

CLI:  python -m app.ingest https://github.com/owner/repo
      python -m app.ingest path/to/local/folder
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPOS_DIR = Path("data/repos")

SKIP_DIRS = {
    ".git", "node_modules", "venv", ".venv", "env", "__pycache__", "dist", "build",
    ".tox", ".mypy_cache", ".pytest_cache", "site-packages", ".idea", ".vscode",
    "vendor", "third_party",
}
TEXT_EXTS = {
    ".py", ".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yml", ".yaml",
    ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".c", ".h", ".cpp", ".hpp", ".sh",
}
TEXT_NAMES = {"README", "CONTRIBUTING", "Dockerfile", "Makefile"}
SKIP_NAMES = {"package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock", "pnpm-lock.yaml"}
SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".lock")

MAX_FILE_BYTES = 300_000   # skip huge generated/data files
MAX_FILES = 3000           # protects memory on a free CPU host

MAX_CHARS = 1500           # chunk budget (~350-400 tokens of code)
MIN_CHARS = 200            # smaller Python segments get merged with a neighbour
OVERLAP_CHARS = 150        # overlap between windows of an oversized segment

_GITHUB_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
_DEF_RE = re.compile(r"^(async\s+def|def|class)\s+(\w+)")


@dataclass(frozen=True)
class Chunk:
    id: str
    path: str
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    kind: str        # module | function | class | block | text
    symbol: str      # first def/class name in the chunk ("" if none)
    text: str

    @property
    def index_text(self) -> str:
        """What BM25 and the embedder see: path (+ symbol) makes file names searchable."""
        head = f"{self.path} {self.symbol}".strip()
        return f"{head}\n{self.text}"


# --------------------------------------------------------------------------- #
# Getting the repo
# --------------------------------------------------------------------------- #
def parse_github_url(url: str) -> tuple[str, str]:
    """Return (owner, name) for a plain https://github.com/owner/repo URL, else raise ValueError."""
    m = _GITHUB_URL.match(url.strip())
    if not m:
        raise ValueError("Expected a public repo URL like https://github.com/owner/repo")
    return m.group(1), m.group(2)


def clone_repo(url: str, dest_root: Path = REPOS_DIR) -> Path:
    """Shallow-clone a PUBLIC github.com repo. Only plain https GitHub URLs are accepted."""
    owner, name = parse_github_url(url)
    dest = Path(dest_root) / f"{owner}__{name}"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # never hang asking for credentials
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", "--",
             f"https://github.com/{owner}/{name}.git", str(dest)],
            check=True, timeout=180, env=env, capture_output=True, text=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        shutil.rmtree(dest, ignore_errors=True)
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"git clone failed for {owner}/{name}: {detail.strip()[:300]}") from exc
    return dest


def iter_source_files(root: Path):
    """Yield text-like files worth indexing. Symlinks are skipped: cloned repos are untrusted."""
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and (not d.startswith(".") or d == ".github")
        )
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            wanted = p.suffix.lower() in TEXT_EXTS or fn in TEXT_NAMES
            if not wanted or fn in SKIP_NAMES or fn.endswith(SKIP_SUFFIXES):
                continue
            if p.is_symlink():
                continue
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            yield p
            count += 1
            if count >= MAX_FILES:
                return


def _read_text(p: Path) -> str | None:
    try:
        data = p.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:  # binary
        return None
    return data.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def _size(lines: list[str], s: int, e: int) -> int:
    return sum(len(line) + 1 for line in lines[s:e])


def _python_segments(lines: list[str]) -> list[tuple[int, int]]:
    """Split at column-0 def/async def/class. Decorators directly above stay with their def."""
    starts: list[int] = []
    for i, line in enumerate(lines):
        if _DEF_RE.match(line):
            j = i
            while j > 0 and lines[j - 1].startswith("@"):
                j -= 1
            if not starts or j > starts[-1]:
                starts.append(j)
    if not starts:
        return [(0, len(lines))]
    segs: list[tuple[int, int]] = []
    if any(line.strip() for line in lines[: starts[0]]):  # imports / module constants
        segs.append((0, starts[0]))
    bounds = starts + [len(lines)]
    segs.extend(zip(bounds[:-1], bounds[1:]))
    return segs


def _merge_small(segs, lines, min_chars: int, max_chars: int):
    """Let a too-small segment absorb its next neighbour, as long as the result fits."""
    merged: list[tuple[int, int]] = []
    for s, e in segs:
        if (
            merged
            and _size(lines, *merged[-1]) < min_chars
            and _size(lines, merged[-1][0], e) <= max_chars
        ):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def _windows(lines: list[str], start: int, end: int, max_chars: int, overlap: int):
    """Line-aligned windows of at most ~max_chars with ~overlap chars carried over."""
    out: list[tuple[int, int]] = []
    i = start
    while i < end:
        size, j = 0, i
        while j < end and (j == i or size + len(lines[j]) + 1 <= max_chars):
            size += len(lines[j]) + 1
            j += 1
        out.append((i, j))
        if j >= end:
            break
        back, k = 0, j
        while k > i + 1 and back < overlap:
            k -= 1
            back += len(lines[k]) + 1
        i = k
    return out


def _describe(seg_lines: list[str]) -> tuple[str, str]:
    defs = [m for line in seg_lines if (m := _DEF_RE.match(line))]
    if not defs:
        return "module", ""
    first = defs[0]
    if len(defs) > 1:
        return "block", first.group(2)
    return ("class" if first.group(1) == "class" else "function"), first.group(2)


def chunk_file(
    rel_path: str,
    text: str,
    min_chars: int = MIN_CHARS,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[Chunk]:
    lines = text.splitlines()
    if not lines:
        return []
    is_py = rel_path.endswith(".py")
    segs = [(0, len(lines))]
    if is_py:
        segs = _merge_small(_python_segments(lines), lines, min_chars, max_chars)

    chunks: list[Chunk] = []
    for s, e in segs:
        kind, symbol = _describe(lines[s:e]) if is_py else ("text", "")
        for ws, we in _windows(lines, s, e, max_chars, overlap):
            while ws < we and not lines[ws].strip():
                ws += 1
            while we > ws and not lines[we - 1].strip():
                we -= 1
            if ws >= we:
                continue
            chunks.append(
                Chunk(
                    id=f"{rel_path}:{ws + 1}-{we}",
                    path=rel_path,
                    start_line=ws + 1,
                    end_line=we,
                    kind=kind,
                    symbol=symbol,
                    text="\n".join(lines[ws:we]),
                )
            )
    return chunks


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def ingest(root: str | Path) -> list[Chunk]:
    root = Path(root).resolve()
    chunks: list[Chunk] = []
    for p in iter_source_files(root):
        text = _read_text(p)
        if text is None:
            continue
        chunks.extend(chunk_file(p.relative_to(root).as_posix(), text))
    return chunks


def ingest_source(source: str) -> list[Chunk]:
    """`source` is either a local folder or a public https://github.com/owner/repo URL."""
    path = Path(source)
    return ingest(path if path.is_dir() else clone_repo(source))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.ingest <github-url | local-folder>")
    all_chunks = ingest_source(sys.argv[1])
    files = {c.path for c in all_chunks}
    kinds = Counter(c.kind for c in all_chunks)
    print(f"{len(files)} files -> {len(all_chunks)} chunks   {dict(kinds)}")
    for c in all_chunks[:5]:
        print(f"  {c.id:<48} {c.kind:<8} {c.symbol}")
