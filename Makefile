.PHONY: setup cookbook check-keys smoke test mine-train mine-fresh train eval

setup:
	uv venv --python 3.12
	uv pip install -e ".[dev]"

cookbook:
	bash scripts/setup_fireworks_cookbook.sh

check-keys:
	open-glasswing check-keys

smoke:
	python scripts/smoke_test.py

test:
	pytest -q

mine-train:
	open-glasswing mine-osv --split train --max-items 300 --output data/train_candidates.jsonl

mine-fresh:
	open-glasswing mine-osv --split fresh_2026 --max-items 80 --output data/fresh_2026_candidates.jsonl

train:
	open-glasswing train --config configs/rl_inkling_free.yaml

eval:
	open-glasswing eval --suite patcheval_no_hint --limit 50
