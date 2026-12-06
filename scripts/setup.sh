#!/usr/bin/env bash
set -euo pipefail

echo "=== CivicLens Phase 1 Environment Setup ==="
python3 --version

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

mkdir -p data/raw data/extracted data/intermediate data/processed data/metadata data/validation
mkdir -p results/csv results/json results/figures results/logs results/observations report tests

echo "Setup complete. Activate with: source .venv/bin/activate"
