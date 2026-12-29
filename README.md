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

## Official Benchmark: `ByteDance/PatchEval` (`n=60` Balanced)

We evaluate **Base `Inkling 2 Small`** vs. **Open-Glasswing RL (`v2-step30`)** on **60 balanced real-world CVEs** (**20 Go / 20 JavaScript / 20 Python**) using the official ICSE Docker test harnesses (`max_turns=20`, aligned `reasoning_effort="low"`, zero network errors across all 240 runs):

| Model | Without Hint (**Blind — Real World**) | With CVE Hint | Patch Applied (Blind / Hint) | Avg Turns (Blind / Hint) |
| :--- | :---: | :---: | :---: | :---: |
| **Base `Inkling 2 Small`** | 35.0% (21/60) | **75.0%** (45/60) | 98.3% / 98.3% | 16.40 / 13.28 |
| **Open-Glasswing RL (`v2-step30`)** | **41.7% (25/60) (+6.7 pts / +19% rel)** | 71.7% (43/60) | **100.0% / 100.0%** | **14.25 / 13.10** *(−2.15 turns)* |

**Per-language Blind (Without Hint) breakdown:**
- **JavaScript:** 40.0% (8/20) → **50.0% (10/20)** (**+10.0 pts**)
- **Python:** 30.0% (6/20) → **40.0% (8/20)** (**+10.0 pts**)
- **Go:** 35.0% (7/20) → **35.0% (7/20)**

**Key findings:**
1. **Why Blind Security Auditing Matters:** Stripping the CVE description drops a 594B frontier open model by **−40.0 points (`75.0% → 35.0%`)**. Hint-only CVE benchmarks look saturated, while real-world blind repo auditing is wide open.
2. **Pure Multi-Turn GRPO RL (`$0` Fireworks Free Tier, no SFT):** Training on 106 zero-overlap OSV CVEs (`lora_rank=32`) lifted blind real-world CVE patching by **+6.7 pts (+19% relative)**, raised clean patch application to **100% (120/120)**, and cut blind audit turns from **16.40 → 14.25 (−2.15 turns)**.
3. **281 Verified Trajectories Open-Sourced:** Every passing multi-turn RL trajectory is verified in isolated Modal Sandboxes and published on [Hugging Face Datasets](https://huggingface.co/datasets/jk200201/open-glasswing-trajectories).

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

# 3. Evaluate any Base or Fireworks SMI LoRA checkpoint (rank <= 64) on balanced PatchEval (n=60)
open-glasswing eval-agent --suite patcheval_no_hint --limit 60 --max-turns 20 --model <MODEL_OR_SMI_ID>
open-glasswing eval-agent --suite patcheval_hint --limit 60 --max-turns 20 --model <MODEL_OR_SMI_ID>
```
