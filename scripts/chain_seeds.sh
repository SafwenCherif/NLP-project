#!/bin/sh
# Post-hoc robustness work (Gate 8): two more seeds, their validation candidates, and the 3-seed ensemble.
cd /home/safwen-cherif/NLP-project
PY=.venv/bin/python
for S in 43 44; do
  $PY -I scripts/train_reader.py --out checkpoints/base_seed${S}_e3 --epochs 3 --seed $S > checkpoints/train_base_seed${S}_e3.log 2>&1
  $PY -I scripts/infer_reader.py --ckpt checkpoints/base_seed${S}_e3/epoch3.pt --split val --out data/processed/cands_val_s${S}_e3.jsonl > checkpoints/infer_s${S}.log 2>&1
done
$PY -I scripts/infer_reader.py --ckpt checkpoints/base_seed42_e3/epoch3.pt,checkpoints/base_seed43_e3/epoch3.pt,checkpoints/base_seed44_e3/epoch3.pt --split val --out data/processed/cands_val_ens3.jsonl > checkpoints/infer_ens3.log 2>&1
echo CHAIN_DONE > checkpoints/chain_done.txt
