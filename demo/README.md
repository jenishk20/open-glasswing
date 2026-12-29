---
title: Open-Glasswing Defensive Security Patcher
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Open-source autonomous CVE & security patcher (Inkling 2 Small RL)
---

# Open-Glasswing Interactive Demo

Paste any public GitHub repository URL or vulnerable code snippet to watch **Open-Glasswing** autonomously trace the root cause across turns, write a minimal surgical patch, and check it against defensive security policies.

- **Base / RL Model:** `Inkling 2 Small` (594B MoE / 17B active, Apache 2.0) post-trained with Fireworks Free Serverless Multi-Turn GRPO
- **Sandbox Verification:** Modal Sandboxes
- **Defensive Guardrails:** WhiteCircle
