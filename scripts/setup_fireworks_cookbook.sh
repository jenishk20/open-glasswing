#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COOKBOOK_DIR="${ROOT_DIR}/third_party/cookbook"

mkdir -p "${ROOT_DIR}/third_party"

if [ ! -d "${COOKBOOK_DIR}/.git" ]; then
  echo "Sparse-cloning Fireworks training cookbook (training/ only) into ${COOKBOOK_DIR}..."
  git clone --depth 1 --filter=blob:none --sparse https://github.com/fw-ai-external/cookbook "${COOKBOOK_DIR}"
  git -C "${COOKBOOK_DIR}" sparse-checkout set training
else
  echo "Updating existing Fireworks cookbook in ${COOKBOOK_DIR}..."
  git -C "${COOKBOOK_DIR}" pull --ff-only
fi

echo "Installing Fireworks cookbook training package..."
uv pip install -e "${COOKBOOK_DIR}/training"
uv pip install --upgrade "fireworks-ai[training]>=1.2.43"

echo "Done! Next step: run 'python scripts/smoke_test.py'"
