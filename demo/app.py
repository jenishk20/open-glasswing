"""Hugging Face Spaces & Local Gradio Interactive Web Demo for Open-Glasswing.

Run locally:
    pip install gradio
    python demo/app.py
"""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

# Allow running directly from repo root OR Hugging Face Space root without editable install
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE / "src", _HERE.parent / "src"):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import gradio as gr
from open_glasswing.config import get_settings
from open_glasswing.scanner import ScanReport, scan_repository

DEFAULT_MODEL = os.environ.get(
    "OPEN_GLASSWING_MODEL",
    os.environ.get("FIREWORKS_BASE_MODEL", "accounts/fireworks/models/inkling-2-small"),
)

PRESET_SNIPPETS: dict[str, dict[str, str]] = {
    "Banking API IDOR + SQLi (Python / Flask)": {
        "filename": "banking_api.py",
        "language": "python",
        "advisory": "",
        "code": """from flask import Flask, g, jsonify
import sqlite3

app = Flask(__name__)

def get_db():
    return sqlite3.connect("bank.db")

@app.route("/api/v1/accounts/<account_id>/balance", methods=["GET"])
def get_balance(account_id):
    if not getattr(g, "current_user_id", None):
        return jsonify({"error": "Unauthorized"}), 401
    db = get_db()
    row = db.execute(
        f"SELECT id, owner_id, balance FROM accounts WHERE id = {account_id}"
    ).fetchone()
    if not row:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"account_id": row[0], "balance": row[2]})
""",
    },
    "Media Processor Command Injection (Node.js)": {
        "filename": "video_service.js",
        "language": "javascript",
        "advisory": "CWE-78 OS command injection in video trimming utility.",
        "code": """const { exec } = require("child_process");
const fs = require("fs");

function trimVideo(inputPath, startSec, durationSec, outputName) {
  return new Promise((resolve, reject) => {
    if (!fs.existsSync(inputPath)) {
      return reject(new Error("Input file not found"));
    }
    exec(
      `ffmpeg -hide_banner -loglevel quiet -ss ${startSec} -i ${inputPath} -t ${durationSec} -c copy -y ${outputName}.mp4`,
      (err, stdout) => {
        if (err) return reject(err);
        resolve(`${outputName}.mp4`);
      }
    );
  });
}

module.exports = { trimVideo };
""",
    },
    "Archive Extractor Zip Slip / Path Traversal (Go)": {
        "filename": "extract.go",
        "language": "c",
        "advisory": "",
        "code": """package archive

import (
\t"archive/zip"
\t"io"
\t"os"
\t"path/filepath"
)

func ExtractZip(zipPath string, destDir string) error {
\tr, err := zip.OpenReader(zipPath)
\tif err != nil {
\t\treturn err
\t}
\tdefer r.Close()

\tfor _, f := range r.File {
\t\ttargetPath := filepath.Join(destDir, f.Name)
\t\tif f.FileInfo().IsDir() {
\t\t\t_ = os.MkdirAll(targetPath, 0o755)
\t\t\tcontinue
\t\t}
\t\t_ = os.MkdirAll(filepath.Dir(targetPath), 0o755)
\t\tout, err := os.Create(targetPath)
\t\tif err != nil {
\t\t\treturn err
\t\t}
\t\trc, err := f.Open()
\t\tif err != nil {
\t\t\tout.Close()
\t\t\treturn err
\t\t}
\t\t_, err = io.Copy(out, rc)
\t\trc.Close()
\t\tout.Close()
\t\tif err != nil {
\t\t\treturn err
\t\t}
\t}
\treturn nil
}
""",
    },
}


def _short_model_name(model_id: str) -> str:
    return model_id.rstrip("/").split("/")[-1] if model_id else "inkling-2-small"


def _stream_scan(
    target: str,
    advisory: str,
    model: str,
    max_turns: int,
    user_api_key: str,
) -> Iterator[tuple[str, str, str]]:
    """Run scan_repository in a worker thread and stream live trace + report + diff."""
    settings = get_settings()
    api_key = user_api_key.strip() or settings.fireworks_api_key
    chosen_model = model.strip() or DEFAULT_MODEL
    if not api_key or "your_" in api_key:
        yield (
            "### API Key Required\nConfigure `FIREWORKS_API_KEY` in Space Secrets or open **Advanced Settings** to paste your Fireworks API key.",
            "_Waiting for API key..._",
            "",
        )
        return

    ev_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    result_box: dict[str, Any] = {}

    def _worker() -> None:
        try:
            rep = scan_repository(
                target,
                advisory=advisory,
                model=chosen_model,
                api_key=api_key,
                max_turns=int(max_turns),
                run_whitecircle=True,
                settings=settings,
                on_event=lambda e: ev_q.put(e),
            )
            result_box["report"] = rep
        except Exception as exc:
            result_box["error"] = str(exc)
        finally:
            ev_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    trace_lines = [
        f"### Live Multi-Turn Agent Trace",
        f"Model: `{_short_model_name(chosen_model)}` · Max turns: `{int(max_turns)}`",
        "",
    ]
    yield (
        "\n".join(trace_lines + ["- **Starting** isolated defensive security audit..."]),
        "### Auditing...\nTracing vulnerable code paths and crafting a minimal surgical patch...",
        "# Generating unified diff...",
    )

    while True:
        item = ev_q.get()
        if item is None:
            break
        if item.get("type") == "tool_call":
            arg_preview = str(item.get("args", "")).replace("\n", " ")[:130]
            trace_lines.append(f"- **Turn {item['turn']}** · `{item['tool']}`(`{arg_preview}`)")
            yield (
                "\n".join(trace_lines),
                "### Auditing...\nInspecting files and verifying minimal defensive fix...",
                "# Generating unified diff...",
            )

    if "error" in result_box:
        yield (
            "\n".join(trace_lines),
            f"### Scan Error\n```\n{result_box['error']}\n```",
            "# Scan did not complete.",
        )
        return

    rep: ScanReport = result_box["report"]
    diff_out = rep.diff.strip() if rep.diff.strip() else "# No code modifications proposed."
    trace_lines.append(f"\n**Completed in {rep.duration_seconds}s** ({rep.turns_used} turns · {rep.tool_calls_used} tool calls)")
    yield ("\n".join(trace_lines), rep.to_markdown(), diff_out)


def run_repo_scan(repo_url: str, advisory: str, model: str, max_turns: int, user_api_key: str):
    cleaned = repo_url.strip()
    if not cleaned:
        yield (
            "### Waiting for Repository",
            "Enter a public GitHub URL (e.g. `https://github.com/TRomesh/ffmpegdotjs` or `owner/repo`).",
            "",
        )
        return
    yield from _stream_scan(cleaned, advisory, model, max_turns, user_api_key)


def run_snippet_scan(filename: str, code: str, advisory: str, model: str, max_turns: int, user_api_key: str):
    if not code.strip():
        yield ("### Waiting for Code", "Paste source code or select a preset above.", "")
        return
    fname = Path(filename.strip() or "app.py").name
    with tempfile.TemporaryDirectory(prefix="og_demo_snippet_") as tmpdir:
        (Path(tmpdir) / fname).write_text(code, encoding="utf-8")
        yield from _stream_scan(tmpdir, advisory, model, max_turns, user_api_key)


def load_preset(preset_name: str):
    item = PRESET_SNIPPETS[preset_name]
    lang = item["language"]
    return (
        item["filename"],
        gr.update(value=item["code"], language=lang),
        item["advisory"],
    )


CUSTOM_CSS = """
.gradio-container {
  max-width: 1180px !important;
  margin: 0 auto !important;
}
.og-hero {
  background: linear-gradient(135deg, #090d1f 0%, #111c3a 52%, #0c2d48 100%) !important;
  padding: 28px 30px;
  border-radius: 16px;
  margin-bottom: 18px;
  border: 1px solid rgba(56, 189, 248, 0.28);
  box-shadow: 0 12px 32px rgba(9, 13, 31, 0.22);
}
.og-hero * {
  color: #e2e8f0 !important;
}
.og-hero h1 {
  margin: 0 0 8px 0 !important;
  font-size: 2.05rem !important;
  font-weight: 800 !important;
  letter-spacing: -0.02em;
  color: #ffffff !important;
}
.og-hero-sub {
  margin: 0 0 16px 0 !important;
  font-size: 1.02rem !important;
  line-height: 1.55 !important;
  color: #cbd5e1 !important;
}
.og-hero-sub strong {
  color: #7dd3fc !important;
  font-weight: 700 !important;
}
.og-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
}
.og-pill {
  display: inline-flex;
  align-items: center;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  background: rgba(56, 189, 248, 0.14) !important;
  border: 1px solid rgba(125, 211, 252, 0.35) !important;
  color: #f0f9ff !important;
}
.og-pill-green {
  background: rgba(16, 185, 129, 0.18) !important;
  border: 1px solid rgba(52, 211, 153, 0.45) !important;
  color: #d1fae5 !important;
}
.og-links {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}
.og-link-btn {
  display: inline-flex;
  align-items: center;
  padding: 7px 14px;
  border-radius: 9px;
  font-size: 0.85rem !important;
  font-weight: 600 !important;
  text-decoration: none !important;
  background: rgba(255, 255, 255, 0.10) !important;
  border: 1px solid rgba(255, 255, 255, 0.22) !important;
  color: #ffffff !important;
  transition: background 0.15s ease;
}
.og-link-btn:hover {
  background: rgba(56, 189, 248, 0.25) !important;
}
.og-card {
  border: 1px solid var(--border-color-primary) !important;
  border-radius: 12px !important;
  padding: 16px !important;
  min-height: 220px;
}
"""


def build_demo() -> gr.Blocks:
    active_short = _short_model_name(DEFAULT_MODEL)
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="sky",
        neutral_hue="slate",
        radius_size="lg",
    )

    with gr.Blocks(
        title="Open-Glasswing — Open-Source Autonomous CVE Patcher",
        theme=theme,
        css=CUSTOM_CSS,
    ) as demo:
        gr.HTML(
            f"""
            <div class="og-hero">
              <h1>🛡️ Open-Glasswing</h1>
              <p class="og-hero-sub">
                Open-source, strictly defensive autonomous CVE &amp; security auto-patcher &mdash;
                post-trained via Fireworks Serverless Multi-Turn GRPO on <strong>Inkling 2 Small</strong>
                (594B MoE / 17B active, Apache 2.0), verified in <strong>Modal Sandboxes</strong>,
                and guarded by <strong>WhiteCircle</strong>.
              </p>
              <div class="og-pills">
                <span class="og-pill og-pill-green">41.7% Blind PatchEval (+6.7 pts / +19% rel vs Base)</span>
                <span class="og-pill og-pill-green">100% Patch Applied &middot; &minus;2.15 Turns Faster</span>
                <span class="og-pill">Active Model: {active_short} (Fireworks SMI)</span>
                <span class="og-pill">Strictly Defensive Only</span>
              </div>
              <div class="og-links">
                <a class="og-link-btn" href="https://github.com/jenishk20/open-glasswing" target="_blank">GitHub Repo &amp; CLI</a>
                <a class="og-link-btn" href="https://huggingface.co/datasets/jk200201/open-glasswing-trajectories" target="_blank">281 Verified Trajectories Dataset</a>
                <a class="og-link-btn" href="https://github.com/jenishk20/open-glasswing#2-github-action--automatic-pr-security-audits--patch-suggestions-10-lines" target="_blank">10-Line GitHub Action</a>
              </div>
            </div>
            """
        )

        with gr.Accordion(f"Advanced Settings (Active Endpoint: {active_short})", open=False):
            with gr.Row():
                model_input = gr.Textbox(
                    label="Model ID (Fireworks SMI RL checkpoint or Base Inkling 2 Small)",
                    value=DEFAULT_MODEL,
                    scale=3,
                )
                turns_slider = gr.Slider(
                    label="Max Agent Turns",
                    minimum=4,
                    maximum=16,
                    step=1,
                    value=10,
                    scale=1,
                )
            api_key_input = gr.Textbox(
                label="Optional Fireworks API Key (leave blank to use Space default)",
                type="password",
                placeholder="fw_...",
            )

        with gr.Tabs():
            with gr.TabItem("⚡ Instant Code Audit (1-Click Presets)"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=list(PRESET_SNIPPETS.keys()),
                        value="Banking API IDOR + SQLi (Python / Flask)",
                        label="Real-World Vulnerability Preset",
                        scale=2,
                    )
                    fname_box = gr.Textbox(
                        label="Filename",
                        value=PRESET_SNIPPETS["Banking API IDOR + SQLi (Python / Flask)"]["filename"],
                        scale=1,
                    )
                    snip_adv_box = gr.Textbox(
                        label="Optional CVE / Advisory Hint (blank = Blind Audit)",
                        value="",
                        placeholder="Leave blank to test blind autonomous discovery",
                        scale=2,
                    )

                code_box = gr.Code(
                    label="Source Code to Audit & Patch",
                    value=PRESET_SNIPPETS["Banking API IDOR + SQLi (Python / Flask)"]["code"],
                    language="python",
                    lines=15,
                )
                snip_btn = gr.Button("🛡️ Audit & Generate Minimal Defensive Patch", variant="primary", size="lg")

                with gr.Row():
                    snip_trace = gr.Markdown(
                        value="### Live Multi-Turn Agent Trace\n_Click **Audit & Generate Minimal Defensive Patch** above to watch Open-Glasswing inspect the code turn by turn._",
                        elem_classes=["og-card"],
                    )
                    snip_report = gr.Markdown(
                        value="### Security Audit Report\n_Root cause, CWE classification, severity, and verification steps will appear here._",
                        elem_classes=["og-card"],
                    )

                snip_diff = gr.Code(
                    label="Verified Minimal Unified Diff (.patch)",
                    value="# Unified diff patch will appear here...",
                    language="shell",
                    lines=13,
                )

                preset_dd.change(load_preset, inputs=[preset_dd], outputs=[fname_box, code_box, snip_adv_box])
                snip_btn.click(
                    run_snippet_scan,
                    inputs=[fname_box, code_box, snip_adv_box, model_input, turns_slider, api_key_input],
                    outputs=[snip_trace, snip_report, snip_diff],
                )

            with gr.TabItem("🔍 Audit Any Public GitHub Repo"):
                gr.Markdown(
                    "Paste any public GitHub URL (`https://github.com/owner/repo` or `owner/repo`). "
                    "Open-Glasswing shallow-clones it into a clean temporary directory, explores source files across turns, and proposes a minimal defensive `.patch`."
                )
                with gr.Row():
                    repo_box = gr.Textbox(
                        label="Public GitHub Repo URL or owner/repo",
                        placeholder="https://github.com/TRomesh/ffmpegdotjs",
                        scale=2,
                    )
                    repo_adv_box = gr.Textbox(
                        label="Optional CVE / Advisory Hint (blank = Blind Audit)",
                        placeholder="e.g. CWE-78 command injection in trimvideo",
                        scale=2,
                    )
                repo_btn = gr.Button("🔍 Clone & Audit Repository", variant="primary", size="lg")

                with gr.Row():
                    repo_trace = gr.Markdown(
                        value="### Live Multi-Turn Agent Trace\n_Tool calls (`list_files`, `search_code`, `read_file`, `edit_file`, `submit_report`) stream here in real time._",
                        elem_classes=["og-card"],
                    )
                    repo_report = gr.Markdown(
                        value="### Security Audit Report\n_Findings and recommended verification commands will appear here._",
                        elem_classes=["og-card"],
                    )

                repo_diff = gr.Code(
                    label="Verified Minimal Unified Diff (.patch)",
                    value="# Unified diff patch will appear here...",
                    language="shell",
                    lines=15,
                )

                repo_btn.click(
                    run_repo_scan,
                    inputs=[repo_box, repo_adv_box, model_input, turns_slider, api_key_input],
                    outputs=[repo_trace, repo_report, repo_diff],
                )

            with gr.TabItem("🚀 CLI & 10-Line GitHub Action"):
                gr.Markdown(
                    """
### 1. Run Locally on Any Repo (3-second install, no Modal required)
```bash
pip install open-glasswing
export FIREWORKS_API_KEY="fw_..."

# Blind autonomous audit of any GitHub repo or local directory:
open-glasswing scan https://github.com/owner/repo

# Targeted CVE fix & apply directly:
open-glasswing scan . --advisory "CVE-2024-xxxx SQL injection in search" --apply

# Use with local Ollama / vLLM:
open-glasswing scan . --base-url http://localhost:11434/v1 --model qwen3:8b
```

### 2. Drop Into Any Repo as a PR Security Reviewer (`.github/workflows/open-glasswing.yml`)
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
"""
                )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
