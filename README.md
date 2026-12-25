---
title: RepoCompass
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 🧭 RepoCompass

Codebase Q&A and good first issue navigator for any public GitHub repository, with verifiable file citations, anti-hallucination server checks, and a ₹0 inference stack.

👉 **[Try the Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/prashijain-ai/RepoCompass)**

I built RepoCompass to solve the hardest bottleneck when contributing to open-source programs (such as GSoC, Outreachy, and Hacktoberfest): getting oriented in an unfamiliar codebase, knowing which issue fits your skills, and knowing which files to read first.

---

## Key Engineering Highlights

- **Code-Aware Hybrid Retrieval:** Combines a custom `snake_case`/`camelCase`-splitting BM25 tokenizer with dense CPU embeddings (`all-MiniLM-L6-v2`), merged via Reciprocal Rank Fusion (RRF, k = 60).
- **Zero-Trust Server-Side Verification:** LLM outputs are validated against strict Pydantic schemas, while cited file paths, issue numbers, and reading roadmaps are cross-checked against actual repository files and live GitHub API metadata to eliminate fabricated references.
- **Resilient Multi-Provider Fallback and Async Indexing:** Uses Gemini (primary) with automatic JSON-repair retry and Groq failover, paired with non-blocking background indexing (`POST /prepare` + `GET /status` polling) to avoid proxy timeouts.
- **Reproducible Retrieval Ablation Harness:** Includes an offline evaluation pipeline measuring Hit@5, Recall@5, and MRR across BM25 only, dense only, and hybrid (RRF).

---

## How It Works

```mermaid
flowchart TD
    URL["GitHub URL"] --> CLONE["Shallow clone"]
    CLONE --> CHUNK["AST-aware Python &<br/>windowed text chunking"]
    CHUNK --> BM25["Code-aware<br/>BM25 index"]
    CHUNK --> EMB["Local MiniLM<br/>embeddings"]
    Q["Question & skills"] --> BM25
    Q --> EMB
    BM25 --> RRF["Reciprocal<br/>Rank Fusion"]
    EMB --> RRF
    RRF --> LLM["LLM: Gemini -> Groq fallback"]
    ISSUES["Open good<br/>first issues"] -.-> LLM
    LLM --> CHECK["Server-side<br/>grounding checks"]
    CHECK --> OUT["answer, cited_files,<br/>recommended_issue,<br/>files_to_read"]
```

- **Chunking:** Python files are split at top-level `def` and `class` boundaries with decorators kept attached. Tiny neighboring blocks are merged, and oversized functions fall back to line-aligned windows, so every chunk preserves accurate source line numbers.
- **Retrieval:** Three modes share one unified index: `bm25` (lexical identifier matching), `dense` (semantic similarity), and `hybrid` (Reciprocal Rank Fusion with k = 60).
- **Generation and Resilience:** Enforces a strict Pydantic JSON schema, with one automatic repair retry on malformed JSON and automatic failover from Gemini to Groq on rate limits or timeouts.
- **Server-Side Guardrails:**
  - Cited files are retained only if present in the retrieved context chunks.
  - Recommended issues are retained only if their issue number matches live GitHub REST API results. Titles and URLs come directly from GitHub, never from the model.
  - `files_to_read` paths are verified against the indexed repository file tree.
  - Repository text is delimiter-escaped to defend against indirect prompt injection inside code comments or READMEs.

---

## Retrieval Evaluation (Ablation Benchmark)

Retrieval quality is benchmarked on held-out file-level questions written before inspecting retrieval outputs, comparing all three modes on identical repository commits.

- **Hit@5:** Share of queries where at least one ground-truth file appears in the top 5 retrieved chunks.
- **Recall@5:** Average fraction of expected ground-truth files retrieved in the top 5.
- **MRR (Mean Reciprocal Rank):** Average of 1 / rank of the first relevant file.

| Retrieval Mode | Hit@5 | Recall@5 | MRR | Avg Latency (ms) |
|---|---|---|---|---|
| BM25 Only (Code-Aware) | Run eval to populate | — | — | — |
| Dense Only (`all-MiniLM-L6-v2`) | Run eval to populate | — | — | — |
| Hybrid (BM25 + Dense RRF) | Run eval to populate | — | — | — |

To reproduce the benchmark:

```bash
python -m eval.run_eval eval/questions_repoA.json eval/questions_repoB.json
```

This generates `eval/results/summary.md`, per-question traces, and exact repository commit hashes. See `eval/questions_TEMPLATE.json` for the dataset schema.

---

## Run Locally

Requires Python 3.10+ and git. The first run downloads `all-MiniLM-L6-v2` (~90 MB).

```bash
git clone https://github.com/prashijain-ai/RepoCompass.git
cd RepoCompass

# Linux / macOS:
python -m venv .venv && source .venv/bin/activate

# Windows (PowerShell):
# python -m venv .venv; .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# Linux / macOS (on PowerShell, use: $env:GEMINI_API_KEY="...")
export GEMINI_API_KEY=...     # Free key from Google AI Studio
export GROQ_API_KEY=...       # Optional fallback key
export GITHUB_TOKEN=...       # Optional: raises GitHub API limit from 60 to 5,000 req/hr

uvicorn app.main:app --reload
```

Open http://localhost:8000 for the web UI, or http://localhost:8000/docs for interactive OpenAPI documentation.

---

## API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/ask` | POST | Answer a codebase question and recommend a matching good first issue |
| `/prepare` | POST | Start background cloning and indexing for a repository |
| `/status?repo_url=` | GET | Poll indexing progress (`idle`, `building`, `ready`, or `error`) |
| `/issues?repo_url=` | GET | Fetch open `good first issue` / `help wanted` items without cloning |
| `/health` | GET | Check server health and currently indexed repositories |

Example request:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{
  "repo_url": "https://github.com/pallets/click",
  "question": "Where are command line options parsed? Which good first issue suits me?",
  "skills": ["python", "testing"]
}'
```

Response schema:

```json
{
  "answer": "string",
  "cited_files": ["path/in/repo.py"],
  "recommended_issue": {
    "number": 1,
    "title": "string",
    "url": "https://github.com/...",
    "reason": "string"
  },
  "files_to_read": ["path/in/repo.py"]
}
```

Pass your own free API key via the `X-Gemini-Key` or `X-Groq-Key` request headers to bypass shared hourly rate limits.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | None | Primary LLM provider (Google AI Studio free tier) |
| `GROQ_API_KEY` | None | Secondary fallback LLM provider (Groq free tier) |
| `GITHUB_TOKEN` | None | Increases GitHub REST API rate limit (no scopes required for public repos) |
| `GEMINI_MODEL`, `GROQ_MODEL` | See `app/llm.py` | Override model IDs if a free-tier model is updated |
| `MAX_CHUNKS` | 8000 | Maximum indexed chunks per repository to bound memory usage |
| `RATE_LIMIT_PER_HOUR` | 30 | Maximum `/ask` requests per IP using server-side keys |
| `BUILD_LIMIT_PER_HOUR` | 8 | Maximum newly indexed repositories per IP per hour |
| `PREINDEX_REPOS` | None | Comma-separated `owner/repo` list (up to 3) pre-indexed on startup |

---

## Deploy on Hugging Face Spaces

1. Create a new Space with **SDK: Docker (Blank)** and visibility **Public**. The YAML block at the top of this README configures port 7860.
2. Push this repository to your Space:

   ```bash
   git remote add space https://huggingface.co/spaces/prashijain-ai/RepoCompass
   git push space main
   ```

3. Under **Settings → Variables and secrets**, add `GEMINI_API_KEY` (and optionally `GROQ_API_KEY` and `GITHUB_TOKEN`) as **Secrets**.
4. Optionally add `PREINDEX_REPOS=pallets/click` as a **Variable** so a demo repository is warm on startup.

To run locally with Docker:

```bash
docker build -t repocompass . && docker run -p 7860:7860 -e GEMINI_API_KEY=... repocompass
```

---

## Project Structure

```text
app/
  ingest.py          # Shallow git clone, file filtering, and Python AST / windowed chunking
  retriever.py       # Code-aware BM25, dense MiniLM embeddings, and RRF hybrid search
  github_api.py      # GitHub REST API client for open good-first-issue retrieval
  llm.py             # Gemini -> Groq client with Pydantic validation and JSON-repair retry
  rag.py             # Prompt construction, injection escaping, and server-side grounding checks
  schemas.py         # Pydantic request and response contracts
  main.py            # FastAPI server, background indexing worker, and rate limiting
  static/index.html  # Single-file web UI
eval/
  run_eval.py        # Offline Hit@5, Recall@5, and MRR ablation harness
  questions_TEMPLATE.json
tests/               # Offline unit and integration test suite (no API keys required)
Dockerfile
```

---

## Running Tests

All tests run offline using mocked LLM and GitHub responses:

```bash
python tests/test_day1.py      # Code-aware chunking, tokenizer, and RRF ranking
python tests/test_day2.py      # LLM fallback, GitHub parsing, grounding checks, and rate limits
python tests/test_day3.py      # Evaluation metrics and question schema validation
python tests/test_prepare.py   # Background indexing lifecycle and static UI serving
```

---

## Limitations and Roadmap

### Current Limitations

- AST function-level chunking is implemented for Python only; other languages use line-aligned text windows.
- Retrieval is lexical and semantic rather than call-graph-based, so multi-hop queries spanning deep import chains can miss indirect callers.
- Indexes are held in memory (capped at `MAX_CHUNKS`) and reset when free Hugging Face Spaces sleep.

### Planned Upgrades (v2)

- **Dependency and Call Graph Retrieval:** Lightweight `NetworkX` import graph to pull 1-hop caller/callee context automatically.
- **Agentic File-Exploration Loop:** Multi-step tool-calling agent that inspects directory trees and follows imports iteratively.
- **Pull Request Diff Auditor:** Automated bug, edge-case, and security review on open PR diffs.