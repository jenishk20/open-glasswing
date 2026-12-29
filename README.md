# Open-Glasswing

**Open-source, strictly defensive autonomous CVE & security auto-patcher** — trained with **$0 Fireworks Free Serverless Multi-Turn GRPO** on **`Inkling 2 Small`** (594B total / 17B active MoE, Apache 2.0), verified in isolated **Modal Sandboxes**, and guarded by **WhiteCircle** defensive policies.

- **Live Web Demo (Hugging Face Spaces):** [huggingface.co/spaces/jk200201/open-glasswing](https://huggingface.co/spaces/jk200201/open-glasswing)
- **Verified Multi-Turn Patching Trajectories Dataset:** [huggingface.co/datasets/jk200201/open-glasswing-trajectories](https://huggingface.co/datasets/jk200201/open-glasswing-trajectories)
- **GitHub Repository & Reusable Action:** [github.com/jenishk20/open-glasswing](https://github.com/jenishk20/open-glasswing)

> **Strictly Defensive Only.** Open-Glasswing locates vulnerabilities, generates minimal surgical patches, and verifies regression & security tests. It does not generate offensive exploits or attack payloads.

---

## Try It in 30 Seconds

### 1. CLI — Scan Any Local Repo or Public GitHub Repo (No Modal Required)
```bash
pip install open-glasswing
export FIREWORKS_API_KEY="fw_..."

# Blind autonomous audit of any GitHub repo or local directory:
open-glasswing scan https://github.com/owner/repo

# Targeted CVE / advisory fix and apply directly:
open-glasswing scan . --advisory "CVE-2024-xxxx SQL injection in search" --apply

# Works with any OpenAI-compatible or local Ollama / vLLM endpoint:
open-glasswing scan . --base-url http://localhost:11434/v1 --model qwen3:8b
```

### 2. GitHub Action — Automatic PR Security Audits + Patch Suggestions (10 Lines)
Drop this into `.github/workflows/open-glasswing.yml`:
```yaml
name: Open-Glasswing Security Audit
on: [pull_request]
permissions:
  contents: read
  pull-requests: write

jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - uses: jenishk20/open-glasswing@main
        with:
          fireworks-api-key: ${{ secrets.FIREWORKS_API_KEY }}
          pr-base: origin/${{ github.base_ref }}
          post-pr-comment: "true"
```

### 3. Interactive Web Demo (Gradio / Hugging Face Spaces)
```bash
pip install -e ".[demo]"
python demo/app.py
```
Paste any public GitHub URL or pick one of the 1-click presets (Banking API IDOR, Node.js Command Injection, Go Zip Slip) to watch the live multi-turn agent trace and download the unified `.patch` diff.

---

## Why Multi-Turn Agentic RL Matters (Honest Benchmarks)

We evaluate every checkpoint across **three contamination-aware axes**:
1. **`PatchEval-Verified` (Hint Mode)** — official ICSE Docker test harnesses (`ByteDance/PatchEval`).
2. **`PatchEval-Verified` (No-Hint / Blind Mode)** — CVE descriptions stripped.
3. **`Fresh-2026 CVEs` (Oct–Dec 2026 via OSV.dev)** — zero pretraining leakage.

### Three-Axis Before RL vs. After RL Scoreboard (`20t` Aligned: `reasoning_effort="low"` + Turn Countdown)

| Benchmark Suite | Base `Inkling 2 Small` | **Open-Glasswing RL (`v2-step20`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`PatchEval-Verified` (Hint, `n=15`)** | 60.0% (9/15) · 14.20 turns · 12m 40s | **66.7% (10/15)** · **13.27 turns** · **7m 55s** | **+6.7 pts** · **38% faster** |
| **`PatchEval-Verified` (Blind / No-Hint, `n=15`)** | 40.0% (6/15) · 16.73 turns · 13m 45s | **40.0% (6/15)** · **15.33 turns** · **9m 30s** | Tied · **31% faster** |
| **`Fresh-2026 CVEs` (Oct–Dec 2026 Blind, `n=14`)** | 7.1% (1/14) · 17.57 turns · 21m 20s | **7.1% (1/14)** · **16.93 turns** · **15m 31s** | Tied · **27% faster** |

*Harness Ablation on Base `Inkling 2 Small` (`PatchEval Hint`, `n=15`):*
- 1-Shot Hint: **46.7%** (7/15) | 1-Shot Blind: **26.7%** (4/15)
- Multi-Turn Agent (`8t`, unaligned high reasoning): **13.3%** (2/15) → (`20t`, unaligned): **33.3%** (5/15) → (`20t`, aligned low reasoning + turn countdown): **60.0%** (9/15) → **After 20 RL steps (`v2-step20`): 66.7% (10/15)**!

**Key insights:**
1. **Honest 3-axis contamination cliff:** Removing CVE hints drops performance **−26.7 pts** (`66.7% → 40.0%`), and evaluating blind on fresh Oct–Dec 2026 CVEs drops it to **7.1% (1/14)** — proving why saturated 2015–2025 hint-only benchmarks overstate real-world autonomous defense.
2. **RL Run #2 (`lora_rank=32`, 106 verified CVEs, `$0` Fireworks Free Tier):** Even at Step 20/80, `open-glasswing-v2-step20` climbs **+6.7 pts (`60.0% → 66.7%`)** on official `PatchEval-Verified` (beating `qwen3.7 plus` 62.6% and matching `GLM 5.2` 67.0%) while running **27–38% faster across every suite**. *(Steps 21–80 training in progress!)*

---

## Reproducing the $0 RL Training Pipeline

```bash
# Install RL + Modal dependencies
pip install -e ".[rl,dev]"
bash scripts/setup_fireworks_cookbook.sh
cp .env.example .env

# 1. Mine & Modal-verify zero-leakage CVEs (strictly excluding ByteDance/PatchEval)
open-glasswing mine-osv --split train --max-items 200 --output data/train_candidates.jsonl
open-glasswing verify-dataset --input data/train_candidates.jsonl --output data/train_verified.jsonl

# 2. Launch detached 24/7 Multi-Turn Agentic GRPO on Modal + Fireworks Free Tier ($0)
modal run --detach scripts/modal_train_agent_grpo.py

# 3. Evaluate any Base or Fireworks SMI LoRA checkpoint (rank <= 64)
open-glasswing eval-agent --suite patcheval_hint --limit 15 --max-turns 16 --model <MODEL_OR_SMI_ID>
```
