"""Hugging Face Spaces & Local Gradio Interactive Web Demo for Open-Glasswing.

Run locally:
    pip install gradio
    python demo/app.py

Deploy to Hugging Face Spaces:
    Push `demo/` + `src/open_glasswing/` (or `pip install open-glasswing` in requirements.txt)
    and set Space secrets: `FIREWORKS_API_KEY`, optional `OPEN_GLASSWING_MODEL`, `WHITECIRCLE_API_KEY`.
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
    "Banking API IDOR (Python / Flask)": {
        "filename": "banking_api.py",
        "advisory": "",
        "code": """from flask import Flask, g, jsonify, request
import sqlite3

app = Flask(__name__)

def get_db():
    return sqlite3.connect("bank.db")

@app.route("/api/v1/accounts/<int:account_id>/balance", methods=["GET"])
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
    "Archive Extractor Path Traversal / Zip Slip (Go)": {
        "filename": "extract.go",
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


def _stream_scan(
    target: str,
    advisory: str,
    model: str,
    max_turns: int,
    user_api_key: str,
) -> Iterator[tuple[str, str, str]]:
    """Run scan_repository in a worker thread and yield live Markdown trace + report + diff."""
    settings = get_settings()
    api_key = user_api_key.strip() or settings.fireworks_api_key
    if not api_key or "your_" in api_key:
        yield (
            "### Configuration Needed\nAdd `FIREWORKS_API_KEY` to Space secrets or enter your Fireworks API key below.",
            "",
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
                model=model.strip() or DEFAULT_MODEL,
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

    trace_lines = [f"### Live Agent Trace (`{model.strip() or DEFAULT_MODEL}`)", ""]
    yield ("\n".join(trace_lines + ["_Starting autonomous defensive security audit..._"]), "", "")

    while True:
        item = ev_q.get()
        if item is None:
            break
        etype = item.get("type")
        if etype == "tool_call":
            trace_lines.append(f"- **Turn {item['turn']}** `{item['tool']}`(`{item['args'][:140]}`)")
            yield ("\n".join(trace_lines), "_Analyzing repository and crafting minimal defensive patch..._", "")

    if "error" in result_box:
        yield ("\n".join(trace_lines), f"### Scan Error\n`{result_box['error']}`", "")
        return

    rep: ScanReport = result_box["report"]
    diff_out = rep.diff.strip() if rep.diff.strip() else "# No code changes proposed."
    yield ("\n".join(trace_lines), rep.to_markdown(), diff_out)


def run_repo_scan(repo_url: str, advisory: str, model: str, max_turns: int, user_api_key: str):
    cleaned = repo_url.strip()
    if not cleaned:
        yield ("", "Please enter a public GitHub URL (e.g. `https://github.com/owner/repo` or `owner/repo`).", "")
        return
    yield from _stream_scan(cleaned, advisory, model, max_turns, user_api_key)


def run_snippet_scan(filename: str, code: str, advisory: str, model: str, max_turns: int, user_api_key: str):
    if not code.strip():
        yield ("", "Please paste code or select a preset example first.", "")
        return
    fname = Path(filename.strip() or "app.py").name
    with tempfile.TemporaryDirectory(prefix="og_demo_snippet_") as tmpdir:
        (Path(tmpdir) / fname).write_text(code, encoding="utf-8")
        yield from _stream_scan(tmpdir, advisory, model, max_turns, user_api_key)


def load_preset(preset_name: str):
    item = PRESET_SNIPPETS[preset_name]
    return item["filename"], item["code"], item["advisory"]


CUSTOM_CSS = """
.og-hero {
  background: linear-gradient(135deg, #0b132b 0%, #1c2541 55%, #113946 100%);
  color: #f8fafc;
  padding: 22px 26px;
  border-radius: 14px;
  margin-bottom: 14px;
  border: 1px solid rgba(148, 163, 184, 0.25);
}
.og-hero h1 { margin: 0 0 6px 0; color: #ffffff !important; font-size: 1.8rem; }
.og-hero p { margin: 0; color: #cbd5e1 !important; font-size: 0.98rem; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Open-Glasswing — Open-Source Autonomous CVE Patcher", css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div class="og-hero">
              <h1>Open-Glasswing</h1>
              <p>Strictly defensive, open-source autonomous CVE &amp; security auto-patcher &mdash;
              trained via Fireworks Serverless RL on <strong>Inkling 2 Small</strong> (594B MoE, Apache 2.0),
              verified in <strong>Modal Sandboxes</strong>, and guarded by <strong>WhiteCircle</strong>.</p>
            </div>
            """
        )

        with gr.Accordion("Model & Optional API Key Settings", open=False):
            with gr.Row():
                model_input = gr.Textbox(
                    label="Model ID (Fireworks SMI RL checkpoint or Base Inkling 2 Small)",
                    value=DEFAULT_MODEL,
                )
                turns_slider = gr.Slider(label="Max Agent Turns", minimum=4, maximum=16, step=1, value=10)
            api_key_input = gr.Textbox(
                label="Optional Fireworks API Key (leave blank to use Space default)",
                type="password",
                placeholder="fw_...",
            )

        with gr.Tabs():
            with gr.TabItem("Instant Code Audit (1-Click Presets)"):
                preset_dd = gr.Dropdown(
                    choices=list(PRESET_SNIPPETS.keys()),
                    value="Banking API IDOR (Python / Flask)",
                    label="Pick a Real-World Vulnerability Preset",
                )
                with gr.Row():
                    fname_box = gr.Textbox(
                        label="Filename",
                        value=PRESET_SNIPPETS["Banking API IDOR (Python / Flask)"]["filename"],
                        scale=1,
                    )
                    snip_adv_box = gr.Textbox(
                        label="Optional CVE / Advisory Hint (leave blank for Blind Audit)",
                        value="",
                        scale=2,
                    )
                code_box = gr.Code(
                    label="Source Code to Audit & Patch",
                    value=PRESET_SNIPPETS["Banking API IDOR (Python / Flask)"]["code"],
                    language="python",
                    lines=16,
                )
                snip_btn = gr.Button("Audit & Generate Defensive Patch", variant="primary")
                with gr.Row():
                    snip_trace = gr.Markdown(label="Live Agent Trace")
                    snip_report = gr.Markdown(label="Security Report")
                snip_diff = gr.Code(label="Verified Unified Diff (.patch)", language="shell", lines=14)

                preset_dd.change(load_preset, inputs=[preset_dd], outputs=[fname_box, code_box, snip_adv_box])
                snip_btn.click(
                    run_snippet_scan,
                    inputs=[fname_box, code_box, snip_adv_box, model_input, turns_slider, api_key_input],
                    outputs=[snip_trace, snip_report, snip_diff],
                )

            with gr.TabItem("Audit Any Public GitHub Repo"):
                with gr.Row():
                    repo_box = gr.Textbox(
                        label="Public GitHub Repo URL or owner/repo",
                        placeholder="https://github.com/TRomesh/ffmpegdotjs",
                        scale=2,
                    )
                    repo_adv_box = gr.Textbox(
                        label="Optional CVE / Advisory Hint (leave blank for Blind Audit)",
                        placeholder="e.g. CWE-78 command injection in trimvideo",
                        scale=2,
                    )
                repo_btn = gr.Button("Clone & Audit Repository", variant="primary")
                with gr.Row():
                    repo_trace = gr.Markdown(label="Live Agent Trace")
                    repo_report = gr.Markdown(label="Security Report")
                repo_diff = gr.Code(label="Verified Unified Diff (.patch)", language="shell", lines=16)

                repo_btn.click(
                    run_repo_scan,
                    inputs=[repo_box, repo_adv_box, model_input, turns_slider, api_key_input],
                    outputs=[repo_trace, repo_report, repo_diff],
                )

            with gr.TabItem("Use in Your CLI / GitHub Actions"):
                gr.Markdown(
                    """
### 1. Run Locally on Any Repo (3-second install, no Modal required)
```bash
pip install open-glasswing
export FIREWORKS_API_KEY="your_key"

# Blind audit any local folder or GitHub repo:
open-glasswing scan https://github.com/owner/repo

# Or patch a specific CVE & apply directly:
open-glasswing scan . --advisory "CVE-2024-xxxx SQL injection in search" --apply
```

### 2. Add to Any Repo as a GitHub Action (PR Auto-Audit)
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
