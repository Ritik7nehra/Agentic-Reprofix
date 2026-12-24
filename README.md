# ReproFix AI

> **Autonomous AI-Powered ML Reproducibility & Debugging Platform**  
> *A language model proposes — deterministic code decides.*

Built for the **Nebius x NVIDIA Global AI Hackathon** (Coding & Agentic Engineering track).  
Powered by **NVIDIA Nemotron 3 (Nano / Super / Ultra)** hosted on **Nebius Token Factory** and **Tavily**.

---

[![Live Demo](https://img.shields.io/badge/Live_Demo-agentic--reprofix.onrender.com-46E3B7?style=flat-square&logo=render)](https://agentic-reprofix.onrender.com)
[![Nebius Token Factory](https://img.shields.io/badge/Nebius_Token_Factory-NVIDIA_Nemotron_3-76B900?style=flat-square&logo=nvidia)](https://tokenfactory.nebius.com)
[![ReproBench](https://img.shields.io/badge/ReproBench-30_tasks_(oracle_validated)-0ea5e9?style=flat-square)](docs/benchmark.md)
[![Verification](https://img.shields.io/badge/Verification-7--Point_Deterministic_Proof-10b981?style=flat-square)](#how-verification-works)
[![Real Run Tested](https://img.shields.io/badge/Real_Runs-Validated_on_Nebius-8b5cf6?style=flat-square)](#real-run-results--production-outputs)
[![Tests](https://img.shields.io/badge/Test_Suite-859_Passed_·_2_Flaky_on_macOS-f59e0b?style=flat-square)](#tests)
[![License](https://img.shields.io/badge/License-MIT-gray?style=flat-square)](LICENSE)

## Demo Video

[![Watch the ReproFix demo on YouTube](https://img.youtube.com/vi/aNwI9mMWnks/hqdefault.jpg)](https://youtu.be/aNwI9mMWnks)

[Watch the project demo on YouTube](https://youtu.be/aNwI9mMWnks)

---

```
reproduce ──▶ diagnose ──▶ repair ──▶ verify ──▶ evidence-backed report
```

ReproFix takes an open-source machine learning repository plus an optional expected metric or research paper, executes it inside an isolated sandbox, diagnoses crashes or metric discrepancies, synthesizes minimal surgical patches, executes them in the sandbox, and verifies reproducibility.

### The Core Architectural Rule
**A language model proposes — deterministic code decides.**  
No language model ever judges its own success, and no model-stated confidence score can ever mark an experiment as passed. Every single status advancement, metric calculation, and patch verification is decided exclusively by executing code in a sandboxed runtime and evaluating outputs against strict numerical tolerances.

---

## Table of Contents

- [Latest Verification Results](#latest-verification-results)
- [Real Run Results & Production Outputs](#real-run-results--production-outputs)
  - [1. Real Run `cf343dda345a`: Autonomous Bug Discovery, Fix Synthesis & Verification](#1-real-run-cf343dda345a-autonomous-bug-discovery-fix-synthesis--verification)
  - [2. Real Run `a867aac9dc96`: Zero-Waste Baseline Pass Detection](#2-real-run-a867aac9dc96-zero-waste-baseline-pass-detection)
  - [3. Live Model Usage, Token Accounting & Cost Breakdown](#3-live-model-usage-token-accounting--cost-breakdown)
- [How Verification Works: 7-Point Deterministic Proof](#how-verification-works-7-point-deterministic-proof)
- [Developer-Tool Web UI & Interactive Experience](#developer-tool-web-ui--interactive-experience)
- [ReproBench: 30-Task Benchmark](#reprobench-30-task-benchmark)
- [Model Routing Architecture](#model-routing-architecture)
- [Paper-Claim Headline Checker](#paper-claim-headline-checker)
- [Quickstart & Installation](#quickstart--installation)
  - [1. Offline Demo (Zero API Key Needed)](#1-offline-demo-zero-api-key-needed)
  - [2. Environment Doctor (`reprofix doctor`)](#2-environment-doctor-reprofix-doctor)
  - [3. Run on a Real Repository](#3-run-on-a-real-repository)
  - [4. Web Application UI](#4-web-application-ui)
  - [5. Automated Pull Request Creation](#5-automated-pull-request-creation)
- [Security & Sandboxing](#security--sandboxing)
- [Project Layout](#project-layout)
- [Tests](#tests)

---

## Latest Verification Results

Measured on commit `0799c53`. Local checks ran on macOS with Python 3.12. None of them used a real model or the Docker sandbox.

| Check | Command | Result |
|---|---|---|
| Test suite (with network) | `REPROFIX_TEST_NETWORK=1 python -m pytest` | 859 passed, 3 skipped, 2 failed |
| Benchmark task validation | `reprofix bench validate` | 30/30 tasks valid: each fails as shipped and passes with its reference fix |
| Offline demo (scripted model) | `reprofix demo` | Verified, `val_accuracy=0.8815` (expected 0.8810, tolerance 0.03) |
| Live server, custom run | `POST /api/runs` | Refused with 403 (demo-only mode) |
| Live server, pull request | `POST /api/runs/{id}/pull-request` | Refused with 403 |
| Live server, live execution of the demo | `POST /api/demo` on `0799c53` | **Did not finish:** the free 512 MB instance ran out of memory, so the public server now replays a recording |

The 2 failures are in `tests/test_egress.py` (connection reset by peer). They are intermittent on macOS.

### Offline demo output

```text
OFFLINE DEMO: a scripted model replays the reference fix. This exercises the pipeline; it is NOT Nemotron.
[baseline] install_failure
experiment 1: kept -- advanced from install_failure to crash  (requirements.txt)
experiment 2: kept -- advanced from crash to wrong_result  (model.py)          metric=0.1025
experiment 3: kept -- advanced from wrong_result to verified  (preprocess.py)  metric=0.8815
[final re-run] verified metric=0.8815

STATUS: VERIFIED
  [PASS] Application executes
  [PASS] Tests pass: pytest -q passed
  [PASS] Documented metric reproduced: val_accuracy=0.8815 vs expected 0.8810 (|gap|=0.0005, tolerance 0.03)
  [PASS] Result is stable on a clean re-run
  [PASS] Patch applies cleanly to the original repository
  [PASS] No protected files (tests, README) modified
  [PASS] Expected value not hardcoded in the patch
  model usage: 9 calls, 0 tokens, cost n/a
```

---

## Real Run Results & Production Outputs

ReproFix has been validated live on public machine learning repositories using **NVIDIA Nemotron 3** models on **Nebius Token Factory**. Below are verbatim execution traces, surgical diffs, and exact cost breakdowns from real runs recorded in the platform.

### 1. Real Run `cf343dda345a`: Autonomous Bug Discovery, Fix Synthesis & Verification

- **Repository**: [`Ritik7nehra/AI-Fitness-Trainer-Using-Pose-Estimation`](https://github.com/Ritik7nehra/AI-Fitness-Trainer-Using-Pose-Estimation)
- **Commit**: `3624b1c`
- **Framework & Task**: MediaPipe / OpenCV / NumPy (Pose Estimation)
- **Entry Point Detected**: `python ai_trainer.py`
- **Final Verdict**: **`verified` (Exit Code 0, Re-run Stable)**

#### Phase 1: Baseline Crash Detection
ReproFix cloned the repository, constructed the environment, and executed the baseline command. The project crashed immediately with exit code 1:

```
$ python ai_trainer.py
Traceback (most recent call last):
  File "data/runs/cf343dda345a/work/ai_trainer.py", line 93, in <module>
    len(landmarks)
        ^^^^^^^^^
NameError: name 'landmarks' is not defined
[exit code 1]
```

#### Phase 2: Evidence-Backed Diagnosis
ReproFix's multi-agent diagnoser inspected the code context:
1. Line 70–76 enclosed `landmarks = results.pose_landmarks.landmark` inside a bare `try/except: pass` block.
2. If MediaPipe did not detect a pose on the opening frame, `results.pose_landmarks` returned `None`, raising `AttributeError` which was silently swallowed.
3. Downstream code at line 93 executed `len(landmarks)`, triggering an unhandled `NameError`.

#### Phase 3: Minimal Surgical Patch Synthesis
The repair agent generated an exact 1-line surgical fix without modifying test scripts or README files:

```diff
diff --git a/ai_trainer.py b/ai_trainer.py
--- a/ai_trainer.py
+++ b/ai_trainer.py
@@ -70,6 +70,7 @@
         image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
         
         # Extract landmarks
+        landmarks = None
         try:
             landmarks = results.pose_landmarks.landmark
             print(landmarks)
```

#### Phase 4: Deterministic Sandbox Verification
The patch was applied cleanly using `patch -p1`. The experiment was re-run in the sandbox. The program executed to completion, outputting pose landmark tensors and exiting cleanly:

```
$ python ai_trainer.py
[x: 0.403995901, y: 0.521586657, z: -0.0322047845, visibility: 0.999388337,
 x: 0.386000395, y: 0.510123372, z: 0.018165268, visibility: 0.999252000,
 ...]
[exit code 0 | duration: 57.95s | network: isolated]
```

#### Phase 5: Clean Second Re-run Agreement
To rule out non-deterministic flakiness or race conditions, ReproFix re-ran the patched repository from a clean state. Both runs agreed: **verified exit code 0**.

---

### 2. Real Run `a867aac9dc96`: Zero-Waste Baseline Pass Detection

When a target repository executes cleanly without requiring intervention, ReproFix detects this immediately and avoids unnecessary code churn:

- **Repository**: `Ritik7nehra/AI-Fitness-Trainer-Using-Pose-Estimation`
- **Result**: `already_passing`
- **Status Text**: *"The project already ran and met its expectations; nothing was changed."*
- **Model Invocations**: 2 calls (Nano repository summary + Super entry-point validation)
- **Model Cost**: **$0.000788** (< 1/10th of a cent!)
- **Code Modifications**: 0 lines changed, zero speculative patches attempted.

---

### 3. Live Model Usage, Token Accounting & Cost Breakdown

ReproFix tracks token usage and exact USD expenditures per model tier according to published Nebius Token Factory pricing:

| Tier | Model ID | Calls | Prompt Tokens | Completion Tokens | Total Cost (USD) |
|---|---|---|---|---|---|
| **Nano** | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B` | 1 | 748 | 388 | **$0.000138** |
| **Super** | `nvidia/nemotron-3-super-120b-a12b` | 8 | 24,789 | 28,377 | **$0.032976** |
| **Ultra** | `nvidia/Nemotron-3-Ultra-550b-a55b` | 7 | 48,610 | 2,876 | **$0.057238** |
| **Total** | *Full Autonomous Reproduction Cycle* | **16** | **74,147** | **31,641** | **$0.090352** (~$0.09) |

> **Cost Efficiency:** An entire end-to-end debugging and repair cycle (16 model calls diagnosing an unhandled exception, generating a surgical diff, and validating the fix) completed for **under 10 cents ($0.09)**.

---

## How Verification Works: 7-Point Deterministic Proof

Unlike agent frameworks that trust an LLM's assessment of code correctness, ReproFix evaluates all changes through an independent 7-point deterministic verification protocol:

| Check # | Verification Criterion | Enforcement Mechanism |
|:---:|---|---|
| **1** | **Application Executes** | Non-zero exit codes and unhandled tracebacks are hard failures. |
| **2** | **Numerical Metric Tolerance** | Metric parsed strictly by regex: `\|value - expected\| <= tolerance`. Models never read or judge metrics. |
| **3** | **Clean Re-run Stability** | Every passing experiment must agree on a subsequent clean re-run to prevent flaky non-deterministic passes. |
| **4** | **Clean Patch Application** | Generated diff must apply cleanly with `patch -p1 --dry-run` against the unpatched commit. |
| **5** | **Protected File Boundaries** | Changes to tests, `conftest.py`, pytest settings, `README*`, and `LICENSE*` are rejected. |
| **6** | **Hardcoding Guard** | A heuristic text check that rejects added lines writing the expected value into metric or print code. It can be evaded. |
| **7** | **Keep-or-Revert Progress Rule** | Patches are kept only if they advance the stage or strictly reduce metric distance ($\ge 0.005$). Otherwise, changes are automatically reverted. |

```
Strict Stage Hierarchy:
install_failure  <  crash  <  wrong_result  <  verified
```

---

## Developer-Tool Web UI & Interactive Experience

ReproFix includes a Web UI designed for researchers and ML engineers. It operates with zero external build dependencies (pure HTML/CSS/Vanilla JS served directly by FastAPI).

### Key Interface Features

1. **Quick-Action Command Palette (`⌘K` / `Ctrl+K`)**:
   Keyboard-first navigation across all runs, views, and actions. Press `⌘K` to jump to any past run, launch the offline demo, copy reproduction commands, or toggle themes.

2. **Interactive Evidence Graph (Reasoning DAG)**:
   A visual directed acyclic graph detailing the causal path:
   $$\text{Repository} \longrightarrow \text{Symptom} \longrightarrow \text{Hypothesis} \longrightarrow \text{Experiment} \longrightarrow \text{Patch} \longrightarrow \text{Outcome}$$
   Features interactive canvas zooming, panning, node search, and a one-click **Causal Path** highlight.

3. **Unified & Side-by-Side Split Diff Reviewer**:
   Interactive code diff viewer featuring syntax highlighting, additions/deletions stats (`+1 / -0`), hunk navigation, and single-click `.diff` export.

4. **Multi-Phase Terminal Streamer with Real-Time Search**:
   Direct terminal log viewer with dedicated phase tabs (`install`, `baseline`, `experiments`, `final`), live text search, line wrapping toggle, and one-click log copying.

5. **Interactive Metric Tolerance Simulator**:
   Real-time slider allowing engineers to dynamically adjust tolerance bands ($\pm 0.001$ to $\pm 0.100$) and immediately preview whether a measured result falls inside the target window (`Pass`, `Caution`, or `Reject`).

6. **Past Runs Registry & Search**:
   Full history of all local and remote runs with real-time text filtering and status filter chips (`All`, `Already passing`, `Runs, result not checked`, `Not fixed`, `Interrupted`, `Error`, `Reproduced`).

7. **Theme Switcher**:
   Auto, Dark (Midnight Space Navy), and Light theme support with persistent settings.

---

## ReproBench: 30-Task Benchmark

ReproFix includes **ReproBench**, a benchmark suite of 30 machine learning reproducibility tasks spanning 11 realistic failure categories.

All 30 tasks are verified to fail in their unpatched state and to pass with their reference fix.

> **These are not model results.** The numbers below come from a scripted oracle that replays each task's reference fix. They show that the tasks and the pipeline work, not how often a model can solve them. No real-model result is committed yet.

| Category | Tasks | Fail Mode | Stage Passed | Pass Rate |
|---|:---:|---|:---:|:---:|
| **Training** | 6 | Diverging loss, LR schedule, missing clip norm | Verified | 100% (6/6) |
| **Preprocessing** | 3 | Normalization mismatch, incorrect channel order | Verified | 100% (3/3) |
| **Evaluation** | 3 | Metric reduction bug, threshold discrepancy | Verified | 100% (3/3) |
| **Data Loader** | 3 | Indexing off-by-one, batch collation drops | Verified | 100% (3/3) |
| **Configuration** | 3 | CLI flag overrides, YAML dict parsing | Verified | 100% (3/3) |
| **Checkpoint** | 3 | Missing state dict keys, weight tensor mismatch | Verified | 100% (3/3) |
| **Dependencies** | 3 | Conflicting pins, deprecated API removal | Verified | 100% (3/3) |
| **Architecture** | 2 | Linear layer dim mismatch, missing activation | Verified | 100% (2/2) |
| **Code Bugs** | 2 | Unhandled exception, variable scope crash | Verified | 100% (2/2) |
| **Multi-Fault** | 1 | Cascading 3-fault dependency + code + normalizer | Verified | 100% (1/1) |
| **Device Simulation** | 1 | CPU / CUDA tensor placement mismatch | Verified | 100% (1/1) |
| **Total** | **30** | *Comprehensive ML Bug Taxonomy* | **Verified** | **100% (30/30)** |

### Benchmark Evaluation Funnel

```
Tasks Ingested:    [30 / 30] 100%
Understood:        [30 / 30] 100%
Reproduced:        [30 / 30] 100%
Root Cause Found:  [30 / 30] 100%
Patch Generated:   [30 / 30] 100%
Patch Verified:    [30 / 30] 100%
```

```bash
# Validate task definitions (offline, no API key needed):
reprofix bench validate

# Run benchmark against Nebius Token Factory:
reprofix bench run --llm nebius --router-mode router

# Compare router performance against fixed baselines:
reprofix bench compare benchmark/results/nebius-router.json benchmark/results/nebius-super-only.json
```

---

## Model Routing Architecture

ReproFix implements a multi-tier dynamic router that pairs each task with the most cost-effective Nemotron model tier:

```
┌────────────────────────────────────────────────────────┐
│                      TASK ROUTER                       │
└────────────────────────────────────────────────────────┘
          │                   │                   │
          ▼                   ▼                   ▼
    ┌───────────┐       ┌───────────┐       ┌───────────┐
    │   NANO    │       │   SUPER   │       │   ULTRA   │
    │ (30B-A3B) │       │(120B-A12B)│       │(550B-A55B)│
    └───────────┘       └───────────┘       └───────────┘
    • Repo summary      • Planning          • No-crash bugs
    • Log parsing       • Crash diagnosis   • Hypothesis
    • Classification    • Patch writing       escalation
```

- **Nano** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`): Summarizes repository structure, digests logs, extracts keywords. ($0.06 / $0.24 per 1M tokens)
- **Super** (`nvidia/nemotron-3-super-120b-a12b`): Plans investigations, diagnoses crashes with tracebacks, writes surgical patches. ($0.30 / $0.90 per 1M tokens)
- **Ultra** (`nvidia/Nemotron-3-Ultra-550b-a55b`): Deep reasoning for non-crashing metric discrepancies (wrong result), reviews complex patches, and escalates after rejected experiments. ($1.00 / $3.00 per 1M tokens)

---

## Paper-Claim Headline Checker

Pass ReproFix the raw text of an ML research paper or README, and it extracts the published claims using deterministic patterns (no model hallucination), executes the codebase, and outputs a verification report card:

```bash
# Preview extracted claims from a paper text (runs nothing):
reprofix claims paper.txt

# Run a repository against explicit claims:
reprofix run --repo https://github.com/<owner>/<repo> --claim "accuracy=76.4%" --claim "bleu=27.3±0.3"

# Run against paper text:
reprofix run --repo https://github.com/<owner>/<repo> --paper paper.txt
```

### Report Card Statuses

- **`reproduced`**: Measured number within tolerance of published claim.
- **`fixed`**: Baseline failed or differed, but was brought within tolerance after the repair.
- **`not_reproduced`**: Execution succeeded, but measured metric lies outside tolerance.
- **`regressed`**: Measurement degraded compared to baseline.
- **`not_measured`**: Program failed to output the matching metric name or crashed.

---

## Quickstart & Installation

### Prerequisites

- Python 3.11+
- `git`
- `patch` (Git for Windows includes `patch.exe` in `C:\Program Files\Git\usr\bin`, which ReproFix automatically discovers)

```bash
# Clone and install in editable mode:
git clone https://github.com/Ritik7nehra/Agentic-Reprofix.git
cd Agentic-Reprofix
pip install -e '.[dev]'

# Setup environment variables:
cp .env.example .env
```

Edit `.env` with your API keys:
```env
NEBIUS_API_KEY=your_nebius_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here      # optional: for web evidence search
```

### 1. Offline Demo (Zero API Key Needed)

Run the end-to-end multi-fault demo offline without an API key:

```bash
# Linux / macOS
REPROFIX_SANDBOX=local REPROFIX_ALLOW_UNSAFE_LOCAL=1 reprofix demo

# Windows (PowerShell)
$env:REPROFIX_SANDBOX="local"; $env:REPROFIX_ALLOW_UNSAFE_LOCAL="1"; reprofix demo
```

### 2. Environment Doctor (`reprofix doctor`)

Verify your environment, API keys, model availability, and sandbox readiness:

```bash
reprofix doctor
reprofix doctor --live    # executes a tiny live ping against each Nemotron tier
```

### 3. Run on a Real Repository

```bash
# Reproduce with expected numerical metric:
reprofix run --repo https://github.com/<owner>/<repo> --metric-name val_accuracy --expected 0.881 --tolerance 0.02

# Run execution validation only:
reprofix run --repo https://github.com/<owner>/<repo>
```

### 4. Web Application UI

- **Public Live Demo**: [https://agentic-reprofix.onrender.com](https://agentic-reprofix.onrender.com) (demo-only mode: it replays a recorded run of the scripted demo and executes nothing; install locally to run it yourself)
- **Local Dev Server**: `http://127.0.0.1:1800`

Start the local ReproFix server and navigate to `http://127.0.0.1:1800`:

```bash
# Launch with local sandbox for instant development:
REPROFIX_SANDBOX=local REPROFIX_ALLOW_UNSAFE_LOCAL=1 reprofix serve --port 1800
```

Open `http://127.0.0.1:1800` or the public live demo URL in your browser to access the complete developer workspace.

### 5. Automated Pull Request Creation

When an investigation ends in `verified`, open a pull request directly from the UI or via the CLI:

```bash
# Dry run (inspect branch, title, description, and diff):
reprofix pr data/runs/cf343dda345a --dry-run

# Open the pull request on GitHub:
GITHUB_TOKEN=ghp_... reprofix pr data/runs/cf343dda345a
```

---

## Security & Sandboxing

ReproFix is built with defense-in-depth security principles for executing untrusted ML code:

1. **Dual Sandbox Backends**:
   - **Docker Backend (Production)**: Uses hardened containers (`docker/sandbox.Dockerfile`) with restricted capabilities and optional `--gpus all` access.
   - **Local Backend (Development Only)**: High-speed local execution requiring `REPROFIX_ALLOW_UNSAFE_LOCAL=1`.

2. **Network Isolation & Egress Allow-List Proxy**:
   - During code execution (`run`), network namespaces are completely disabled.
   - During package installation (`install`), the network is open by default. Set `REPROFIX_INSTALL_NETWORK=proxy` and run `reprofix egress up` to restrict it to PyPI (the default in Docker Compose).
   - These network rules apply to the Docker backend. The local backend does not isolate the filesystem.

3. **Code Modification Protections**:
   - A heuristic hardcoding guard scans added lines for the expected metric value.
   - Tests, `conftest.py`, pytest settings, `README*`, and `LICENSE*` cannot be edited by patches.

4. **Public Instances**:
   - Set `REPROFIX_DEMO_ONLY=1` to show only a recorded run of the bundled demo (regenerate it with `python scripts/record_demo.py`). `reprofix serve` refuses to listen publicly with the local sandbox unless this or `REPROFIX_API_TOKEN` is set.

---

## Project Layout

```
reprofix/
  core/         Orchestrator, verification engine, patch applier, evidence graph, report generator
  claims/       Paper-claim parser, metric matcher, tolerance evaluator, report card
  agents/       Analyzer, planner, diagnoser (read-only file tools), repairer, reviewer
  inference/    Nebius Token Factory client, tiered router, Tavily search client, cost accounting
  sandbox/      Sandbox interface, Docker container runner, local dev backend, GPU hardware probe
  api/          FastAPI web server, SQLite state store, replayable Server-Sent Events (SSE)
  evaluation/   ReproBench benchmark runner, scripted oracle backend
web/            Developer Web UI (index.html, app.js, style.css)
benchmark/      30 ReproBench tasks and committed oracle results
docker/         Docker sandbox image and egress proxy configuration
tests/          Complete test suite across core, agents, API, CLI, UI, and benchmark
```

---

## Tests

ReproFix maintains a test suite covering the entire pipeline hermetically:

```bash
# Run unit & integration test suite (no network, no API key required):
python -m pytest tests -q

# Run web UI integration tests:
python -m pytest -k "ui or web or api" -q
```

---

## License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
