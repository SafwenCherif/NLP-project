#!/bin/sh
# Part A1: train the 8-category reader (3 seeds) and cache validation candidates (single models + ensemble).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for S in 42 43 44; do
  [ -f checkpoints/v3_seed${S}/epoch3.pt ] || $PY -I scripts/train_reader.py --cats v3 --out checkpoints/v3_seed${S} --epochs 3 --seed $S > checkpoints/train_v3_seed${S}.log 2>&1
done
for S in 42 43 44; do
  $PY -I scripts/infer_reader.py --cats v3 --ckpt checkpoints/v3_seed${S}/epoch3.pt --split val --out data/processed/cands_val_v3_s${S}.jsonl > checkpoints/infer_v3_s${S}.log 2>&1
done
$PY -I scripts/infer_reader.py --cats v3 --ckpt checkpoints/v3_seed42/epoch3.pt,checkpoints/v3_seed43/epoch3.pt,checkpoints/v3_seed44/epoch3.pt --split val --out data/processed/cands_val_v3_ens3.jsonl > checkpoints/infer_v3_ens3.log 2>&1
echo CHAIN_DONE > checkpoints/chain_v3_done.txt
