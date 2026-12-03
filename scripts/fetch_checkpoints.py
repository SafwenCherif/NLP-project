"""Download the model checkpoints from the private Hugging Face repository and verify them.

  .venv/bin/python -I scripts/fetch_checkpoints.py                 # files used by the newest frozen config
  .venv/bin/python -I scripts/fetch_checkpoints.py --config final_config_v2
  .venv/bin/python -I scripts/fetch_checkpoints.py --check         # offline: only verify files already on disk

Every file is downloaded at a pinned repository commit and its SHA-256 is compared with the value in
configs/hub_registry.json (and, through the config, with the frozen config). Needs `hf auth login`
once on this machine (the token is read by huggingface_hub and never printed) and network access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def newest_config() -> str:
    for n in ("final_config_v3", "final_config_v2", "final_config"):
        if (ROOT / f"configs/{n}.json").exists():
            return n
    raise SystemExit("no frozen config found in configs/")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="name without .json, e.g. final_config_v3 (default: newest)")
    ap.add_argument("--check", action="store_true", help="verify local files only; no network")
    a = ap.parse_args()
    cfg_name = a.config or newest_config()
    reg = json.loads((ROOT / "configs/hub_registry.json").read_text())
    todo = [f for f in reg["files"] if cfg_name in f["used_by"]]
    if not todo:
        raise SystemExit(f"{cfg_name}: no checkpoint registered in configs/hub_registry.json")
    bad = 0
    for f in todo:
        dst = ROOT / f["local"]
        if dst.exists() and sha256(dst) == f["sha256"]:
            print("ok      ", f["local"])
            continue
        if a.check:
            print("MISSING or WRONG HASH", f["local"])
            bad += 1
            continue
        try:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(reg["repo_id"], f["remote"], revision=f["revision"])
        except Exception as e:  # noqa: BLE001 - report any login / network / permission problem plainly
            raise SystemExit(f"cannot download {f['remote']} from {reg['repo_id']}: {type(e).__name__}: {e}\n"
                             "Check the network and that `hf auth login` was done on this machine.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256(dst) != f["sha256"]:
            dst.unlink()
            raise SystemExit(f"SHA-256 mismatch for {f['local']}; file removed")
        print("fetched ", f["local"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
