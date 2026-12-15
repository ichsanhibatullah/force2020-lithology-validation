#!/usr/bin/env bash
# Download the FORCE 2020 lithology data (about 1.4 GB) into data/raw/.
# Sparse checkout of the official competition repository, without the teams' code and model files.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition.git force2020_repo
cd force2020_repo
MSYS_NO_PATHCONV=1 git sparse-checkout set --no-cone \
  '/lithology_competition/data/' '/lithology_competition/final_scoring/' \
  '/lithology_competition/*.pdf' '/lithology_competition/readme.md' '/README.md'
cd lithology_competition/data && unzip -o -q train.zip
echo "Done: data/raw/force2020_repo/lithology_competition/data"
