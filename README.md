# TASTE Pack 6 — Self-Editing Taste Engine for AI Agents (Bounded Working Set, Confidence-Gated Retrieval, CLI + MCP)

> **Pack 6 of the public TASTE cohort:** the agent-shaped variant — the engine keeps a 20-slot working set of the taste it actually applies, injects a fresh bundle per model turn, and proposes every change while leaving activation strictly with the owner.

[![DGFcorporations / taste-6-public](https://img.shields.io/badge/GitHub-DGFcorporations%2Ftaste--6--public-blue?logo=github&logoColor=white)](https://github.com/DGFcorporations/taste-6-public)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-informational?logo=python&logoColor=white)
![version 0.1.0](https://img.shields.io/badge/version-0.1.0-lightgrey)
![contract v1](https://img.shields.io/badge/contract-v1-green)
![pack 6 of 6](https://img.shields.io/badge/TASTE%20cohort-pack%206%2F6-yellowgreen)

**Repository:** [`github.com/DGFcorporations/taste-6-public`](https://github.com/DGFcorporations/taste-6-public) · **Package:** `taste-6` · **Branch:** `main`

---

## **1. What this pack is**

| Field | Value (derived from the shipped code) |
|---|---|
| Pack number | **6** — a permutation of the TASTE research cohort published as engine mechanics only |
| Category | Agent-taste **engine** with self-curation: a personal-standards store, packet compiler and scorer an agent edits, an owner approves |
| Thesis under test | *"Can an agent curate its own working taste set?"* — Letta-inspired, propose-only (`VARIANT.md`) |
| Knowledge format | SQLite (WAL) + packed f32 embedding BLOBs, plus a bounded `working_set` table (`WS_MAX_SLOTS = 20`) |
| Interface (HTTP) | FastAPI app over a Unix socket (granian or uvicorn) — **17 routes** (`taste/api.py`) |
| Interface (operator) | `taste` console script (`taste.cli:main`) — **10 subcommands**: `ingest`, `standards`, `confirm`, `packet`, `feedback`, `queue`, `working-set`, `curate`, `resolve`, `serve` |
| Interface (agent) | **MCP server over stdio** with 4 tools: `taste_packet`, `taste_score`, `taste_feedback`, `taste_recall` |
| Embeddings | **C3 — `BAAI/bge-small-en-v1.5`** via fastembed (ONNX, local), `DIM = 384`; hashing fallback via `TASTE_EMBED=hash` |
| Retrieval | **B7 confidence-gated** — `CONFIDENCE_FLOOR = 0.55`; below-floor actives are excluded "ENTIRELY — do, why, never alike" (`taste/core.py`), `TOP_N = 12` |
| Injection | **I4 dual-mode** — task packet caps 8/4/2 (directives/nevers/exemplars), per-turn bundle caps 5/3/1, so a turn packet is structurally ≤ the task packet (`taste/inject.py`) |
| Curation | **H6 self-edit, propose-never-apply** — `apply_amendment()` is the only writer of `working_set` rows and is reachable only from the owner's resolve endpoint (`taste/curate.py`) |
| Curator actions | `pin`, `demote`, `suggest_retire`, each requiring a `--why` |
| Scoring | **D1 rules** (held with control): quoted never-violations − cosine against the `do`/`why` centroid |
| Hone loop | **F1 best-of-3** (held with control) — `N_CANDIDATES = 3`, `SCORE_THRESHOLD = 0.55`, `HONE_LIMIT = 15` per task |
| Segmentation | **J2 dynamic** — an A5 procedural pattern's own steps become the segment plan, with the control's type map as fallback |
| State machine | `provisional → active → superseded\|retired`; owner confirmation activates and seeds confidence **at** the floor; rows are never deleted |
| Dependencies | `fastapi>=0.110`, `pydantic>=2.6`, `fastembed>=0.6`, `mcp>=2.0`; extras `serve` (granian) and `dev` (pytest, httpx, ruff) |
| Maturity | `0.1.0`, contract `v1` — 18 engine modules, 7 test modules (834 lines in `test_variant.py` alone), 0 published docs files |
| Owner corpus | **Never published.** `data/` is gitignored; the database that exists locally is not in the repo |

Axis codes: `A5 · B7 · C3 · D1 · E1 · F1 · G1 · H6 · I4 · J2` (see `VARIANT.md` and the `taste/__init__.py` docstring).

### What is deliberately never in this repo

> **What's never here:** the owner's corpus (standards, decision records, rationale, persona-derived layers). Those live in the private repo and are the system's learned knowledge — publishing them would publish the person.
>
> Each trial cycle: corpus pruned → keepers stay private → mechanics worth sharing land here via the publish decision.

`.gitignore` enforces it: `data/`, `*.db`, `*.db-wal`, `*.db-shm`, `.env`, `.env.*`, `.venv/`, `*.sock`, `_agent-scratch/`, `agents/`.

### Generation-model policy

`taste/driver.py` carries an explicit owner directive: **local generation models are excluded** (Ollama, vLLM, llama.cpp, any on-box LLM) — drivers are flash-tier API models only. Local *embedding* (BGE-small) is the C3 axis and unrelated to generation.

---

## **2. Component inventory**

All 30 tracked files, with purposes taken from each file's own contents.

| Item | Repo-relative path | Purpose (from the file itself) |
|---|---|---|
| `README.md` | `README.md` | This front page — pack classification, inventory, and usage. |
| `AGENTS.md` | `AGENTS.md` | File-placement law: never write outside the root, never publish private corpus — "mechanics only". |
| `VARIANT.md` | `VARIANT.md` | The 10-axis permutation table and "the question it answers" for pack 6. |
| `pyproject.toml` | `pyproject.toml` | Package `taste-6` `0.1.0`, deps, `serve`/`dev` extras, the `taste = "taste.cli:main"` script, `testpaths = ["tests"]`. |
| `.gitignore` | `.gitignore` | Keeps corpus, databases, sockets, secrets and virtualenvs out of Git. |
| Package docstring | `taste/__init__.py` | States the permutation, `__version__ = "0.1.0"`, and the "bounded 20-slot working set … owner confirms every mutation" contract. |
| API surface | `taste/api.py` | Contract surface plus the variant additions: `turn_ctx` on `/packet`, `POST /curate/propose`, `GET /working-set`, `accept`/`rationale` on resolve. |
| Operator CLI | `taste/cli.py` | Argparse front for all 10 subcommands, including `curate` with `--action` `pin` / `demote` / `suggest_retire`, and `resolve --accept`. |
| Restatement protocol | `taste/comprehend.py` | "A new layer is never trusted until restated" — A5 procedural patterns restate their steps in order. |
| Standards engine | `taste/core.py` | B7 spine plus the single `record_feedback` path "so reinforce/decay can never diverge by surface"; `CONFIDENCE_FLOOR = 0.55`. |
| Self-editing brain | `taste/curate.py` | H6: `suggest_for` → `propose` (queue only) → `apply_amendment` (owner-only, atomic); "propose-never-apply is absolute". |
| Model driver | `taste/driver.py` | The owner's inference spec (`TEMPERATURE = 0.35`, `TOP_P = 0.85`, `MAX_TOKENS = 1024`) and the on-box-LLM exclusion directive. |
| Embedder | `taste/embed.py` | C3: `BAAI/bge-small-en-v1.5`, `DIM = 384`, hashing fallback — "the divergence is about ranking quality, not latency". |
| Best-of-3 hone | `taste/hone.py` | F1: generate 3 → score → pick → `iterate` flag under threshold; pluggable driver so the loop is testable with no model spend. |
| Cold-start ingest | `taste/ingest.py` | A5 divergence: runs of ≥2 consecutive numbered items fuse into ONE procedural standard carrying its steps; bullets stay independent rules. |
| Packet compiler | `taste/inject.py` | I4 dual mode; re-enforces B7 at render time — "pinned layers below the confidence floor never reach a packet". |
| Adaptive interview | `taste/interview.py` | E1 (held with control): up to 3 gap questions, "never re-ask what the corpus knows". |
| MCP server | `taste/mcp_server.py` | Contract §5 stdio tools, 1:1 with HTTP including `turn_ctx`; "the four contract tools over stdio so any MCP-speaking seat can reach the engine". |
| Intent mirror | `taste/mirror.py` | Gate=required when attended; the veto scan reads active never-rules **directly**, not through B7 — "intent-time alarms are an audit surface, not an injection surface". |
| Wire models | `taste/models.py` | Contract v1 shapes plus `turn_ctx`, `CurationProposal`/`CurateRequest` (why required), `ResolveRequest`, working-set models, `make_steps`/`get_steps`. |
| Rules scorer | `taste/score.py` | D1: `score = positive − 0.5 × violations`, clamped to [−1, 1]; violation detection stays ungated so a decayed guardrail cannot weaken it. |
| Dynamic segments | `taste/segments.py` | J2: "the decomposition the agent actually believes in, not a fixed map", with the control's type map as fallback. |
| Storage | `taste/store.py` | G1: SQLite WAL + `working_set` (`WS_MAX_SLOTS = 20`); every write goes through the reentrant `tx()` so an amendment cannot half-apply. |
| Test package marker | `tests/__init__.py` | Empty file making `tests/` importable. |
| Test fixtures | `tests/conftest.py` | `db_path`, `store`, `engine`, `app`, `client` — fresh throwaway db plus `TASTE_EMBED=hash` for offline determinism. |
| Engine behavior | `tests/test_engine.py` | Scorer/mirror/hone/interview parity with the control on held axes D1/E1/F1 plus mirror. |
| Hone budget | `tests/test_hone_budget.py` | "Contract bound: hone stops after 15 calls for one task" → 429 `e429`. |
| Import approval | `tests/test_import_approval.py` | "Imported active declarations do not apply until local confirmation." |
| Invariant pins | `tests/test_invariants.py` | "Contract + control invariant pins … rationale law, minimum wire shapes, and the new variant models." |
| Variant checks | `tests/test_variant.py` | 834 lines where "each test pins one divergence from the control". |

---

## **3. How to use it**

<details>
<summary><strong>a) Clone the whole pack</strong></summary>

```bash
git clone https://github.com/DGFcorporations/taste-6-public.git
cd taste-6-public
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

</details>

<details>
<summary><strong>b) Clone with the GitHub CLI</strong></summary>

```bash
gh repo clone DGFcorporations/taste-6-public
```

</details>

<details>
<summary><strong>c) Download a ZIP (no Git needed)</strong></summary>

1. Open [`github.com/DGFcorporations/taste-6-public`](https://github.com/DGFcorporations/taste-6-public).
2. Press the green **Code** button.
3. Choose **Download ZIP**, then unzip.

</details>

<details>
<summary><strong>d) Sparse-checkout only the engine package</strong></summary>

Pull just the engine package — `taste/` (18 files, including the H6 `curate.py` lane) — then add `tests/` if you want the invariant pins:

```bash
git clone --filter=blob:none --no-checkout https://github.com/DGFcorporations/taste-6-public.git
cd taste-6-public
git sparse-checkout init --cone
git sparse-checkout set taste
git checkout main
git sparse-checkout add tests
```

`taste` and `tests` are the only code directories tracked in this repo. Cone-mode sparse-checkout works per directory, so a single file like `taste/curate.py` is fetched with the raw URL in block (e) instead. `pip install -e .` also needs the root `pyproject.toml`, so drop `--no-checkout` if you plan to install rather than read.

</details>

<details>
<summary><strong>e) Grab a single file raw</strong></summary>

```bash
curl -o curate.py \
  https://raw.githubusercontent.com/DGFcorporations/taste-6-public/main/taste/curate.py

curl -o VARIANT.md \
  https://raw.githubusercontent.com/DGFcorporations/taste-6-public/main/VARIANT.md
```

URL shape: `https://raw.githubusercontent.com/DGFcorporations/taste-6-public/main/<repo-relative-path>`.

</details>

<details>
<summary><strong>f) Drive the curation loop from the CLI</strong></summary>

```bash
taste ingest persona.md            # docs → provisional layers (numbered runs become procedural patterns)
taste standards --state=active     # list the corpus
taste confirm <std_id>             # activation — seeds the layer AT the confidence floor
taste packet --type=write_doc      # task packet
taste packet --type=write_doc --turn-segment=lead --turn-index=2   # I4 slim per-turn bundle
taste feedback --pick=A --why="…"  # log a decision (rationale required)
taste working-set                  # e.g. "working set: 7/20 slots"
taste curate --action=pin --std=<id> --why="…" [--weight=0.8]
#  queued amendment <iid> — propose-never-apply
taste resolve --id=<iid> --accept --rationale="…"
#  amendment <iid> resolved: applied
taste queue                        # pending inferred items
```

```bash
taste serve --sock ./taste6.sock
#  granian --interface asgi --uds ./taste6.sock taste.api:app
#  # or: uvicorn --uds ./taste6.sock taste.api:app
```

`taste serve` **prints** the bind command rather than running it — copy the line for whichever ASGI host you installed (`pip install -e ".[serve]"` brings in granian). Store location: `TASTE6_DB`, default `./data/taste6.db` (`data/` is gitignored and absent from GitHub).

</details>

<details>
<summary><strong>g) Call the HTTP routes directly</strong></summary>

Routes shipped by `taste/api.py`: `/meta`, `/check`, `/standards`, `/standards/import`, `/standards/{sid}/confirm`, `/standards/{sid}/supersede`, `/packet`, `/score`, `/hone`, `/ingest`, `/interview`, `/mirror`, `/feedback`, `/curate/propose`, `/working-set`, `/review-queue`, `/review-queue/{iid}/resolve`.

Errors follow contract §1: `{"error": {"code", "message"}}` on 4xx/5xx. "An accepted amendment is applied HERE, the only write path to the WS."

</details>

<details>
<summary><strong>h) Register it as an MCP server in an agent config</strong></summary>

```bash
python -m taste.mcp_server         # env TASTE6_DB selects the store
```

Destination is a generic placeholder for whichever agent config directory your tool uses, not a product-specific path:

```text
<your-agent-config-dir>/mcp-servers.json
```

```json
{
  "mcpServers": {
    "taste-6": {
      "command": "python",
      "args": ["-m", "taste.mcp_server"],
      "env": { "TASTE6_DB": "<path-to-your-private-db>" }
    }
  }
}
```

Tools: `taste_packet` (accepts `turn_ctx` → the slim per-turn bundle), `taste_score`, `taste_feedback` ("rationale REQUIRED. This is how the corpus grows."), `taste_recall`.

</details>

<details>
<summary><strong>i) Run the test lane (offline by default)</strong></summary>

```bash
pip install -e ".[dev]"
python -m pytest
```

`pyproject.toml` pins `testpaths = ["tests"]`, and `tests/conftest.py` forces `TASTE_EMBED=hash` on a throwaway db per test, so the suite needs no model download and no API spend.

</details>

---

## **4. Video walkthrough**

> **Placeholder — no recording is published yet.** Replace the URL below before sharing this page.

**Video:** https://youtu.be/REPLACE_WITH_VIDEO_ID

**What to film (8–10 min):** the self-edit handshake end to end — `taste curate --action=pin` on a layer sitting **below** 0.55 confidence to show the apply-time refusal, then the same propose/resolve pair on a layer at or above the floor to show it landing; follow with `taste working-set` (slot count out of 20) and `taste packet --turn-segment=lead --turn-index=2` versus the plain task packet to show the 5/3/1 vs 8/4/2 cap difference on screen.

---

## **5. FAQ**

<details>
<summary><strong>The agent edits its own taste — can it actually change anything?</strong></summary>

It cannot, and the code makes that structurally impossible rather than advisory. `taste/curate.py` exposes three functions with different authority: `suggest_for()` drafts proposals, `propose()` writes an `inferred_queue(kind=amendment)` row marked "[NEVER applies]", and `apply_amendment()` is "the ONLY writer of working_set rows in the engine, and it is reachable only from the owner's resolve endpoint." The CLI reflects it: `taste curate` answers "queued amendment … propose-never-apply", and only `taste resolve --accept` applies. `VARIANT.md` is explicit that if self-edit drifts, "it dies week 3".
</details>

<details>
<summary><strong>Why would a rule I confirmed stop appearing in packets?</strong></summary>

Because retrieval **is** the quality gate here. B7 excludes actives below `CONFIDENCE_FLOOR = 0.55` from retrieval entirely, and confidence moves in small evidence-driven steps (`REINFORCE_DELTA = 0.05`) — decayed or imported-low layers drop out. Two surfaces deliberately stay ungated: the `mirror.py` veto scan and the never-rule violation check in `score.py` read actives directly, so "violation DETECTION never silently weakens when a guardrail decays" even when the layer no longer reaches a packet.
</details>

<details>
<summary><strong>What does per-turn injection buy over one task packet?</strong></summary>

Freshness under a hard budget. `taste/inject.py` runs two modes: task mode produces the control-shaped wire packet (caps 8/4/2), turn mode produces a slim bundle that leads with the weighted working set and then re-retrieves for that turn's context under caps 5/3/1 and `TURN_TOP_N = 6` — "so the turn packet is structurally ≤ the task packet for any corpus state". Both modes stay deterministic for identical corpus state, per contract §4.
</details>

---

## **6. Collection and provenance**

The TASTE cohort publishes one repo per variant, mechanics only, under the same org:

| Pack | Thesis under test | Public repo |
|---|---|---|
| 1–3 | earlier permutations and the cohort control | `taste-1-public`, `taste-2-public`, `taste-3-public` |
| 4 | zero embeddings — flat files, full-corpus injection | `taste-4-public` |
| 5 | exemplar-driven injection + episode→pattern memory | `taste-5-public` |
| **6** | **self-editing bounded working set + per-turn injection** | **`taste-6-public` (this repo)** |

`taste/models.py` notes why each repo is self-contained: "variants are independent implementations, the conformance suite is the arbiter of contract-equivalence."

---

<div align="left">

**Org:** [github.com/DGFcorporations](https://github.com/DGFcorporations) · **Repo:** [DGFcorporations/taste-6-public](https://github.com/DGFcorporations/taste-6-public)

**License:** none published — this repository contains no `LICENSE` file, so no terms are granted here; all rights reserved by the owner.

</div>
