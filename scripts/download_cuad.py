"""Download CUAD v1 exactly as pinned in data/raw/SOURCE.md, verify hashes, and
write the payload manifest.

Idempotent: files already present with the pinned SHA-256 are not re-downloaded.
Never uses datasets.load_dataset (the Hub viewer is not the labelled task).

Run with:  .venv/bin/python -I scripts/download_cuad.py [--skip-bundle]
  --skip-bundle  fetch only the labelled JSON, tables and GitHub split JSON
                 (about 65 MB); PDFs/TXTs are fetched later with the same command.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
HF_REPO = "theatticusproject/cuad"
HF_REVISION = "a3c393f5d103fd0c516374e4fdff676c8176dcb1"  # dataset commit, SOURCE.md
GH_ZIP_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
GH_ZIP_SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"

# Pinned SHA-256 of every file the rest of the pipeline reads.
PINNED = {
    "huggingface/CUAD_v1/CUAD_v1.json": "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
    "huggingface/CUAD_v1/master_clauses.csv": "4da237bec677bf5b02212d523857cd57a801adde60e8021de063c8cc06823720",
    "huggingface/CUAD_v1/master_clauses.xlsx": "06bbf9f99c93db719798d503829035f3b7fd4da5f6c747b30d27cd6d4b80454b",
    "github_splits/CUADv1.json": "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
    "github_splits/train_separate_questions.json": "7de21d2bb741ac939e2a839ef9640634a5e0f9f40ea2b82c6833baf7db33dab4",
    "github_splits/test.json": "007b6a40b0c65247f881627375c3d2e9b6aeeb5dfa89957494feed0765a1a073",
}
GH_MEMBERS = ["CUADv1.json", "train_separate_questions.json", "test.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(rel: str) -> bool:
    p = RAW / rel
    if not p.exists():
        return False
    return sha256(p) == PINNED[rel]


def fetch_hub_tables() -> None:
    from huggingface_hub import hf_hub_download

    for fn in [
        "CUAD_v1/CUAD_v1.json",
        "CUAD_v1/master_clauses.csv",
        "CUAD_v1/master_clauses.xlsx",
        "README.md",
    ]:
        rel = f"huggingface/{fn}"
        if rel in PINNED and check(rel):
            print("present and verified:", rel)
            continue
        hf_hub_download(repo_id=HF_REPO, filename=fn, repo_type="dataset",
                        revision=HF_REVISION, local_dir=str(RAW / "huggingface"))
    for rel in PINNED:
        if rel.startswith("huggingface/") and not check(rel):
            raise SystemExit(f"HASH MISMATCH after download: {rel}")


def fetch_hub_bundle() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
        local_dir=str(RAW / "huggingface"), max_workers=8,
        allow_patterns=[
            "CUAD_v1/full_contract_pdf/**",
            "CUAD_v1/full_contract_txt/**",
            "CUAD_v1/label_group_xlsx/**",
            "CUAD_v1/CUAD v1 ReadMe _ Datasheet/**",
        ],
    )


def fetch_github_splits() -> None:
    if all(check(f"github_splits/{m}") for m in GH_MEMBERS[1:]) and check(
        "github_splits/CUADv1.json"
    ):
        print("github splits present and verified")
        return
    dest = RAW / "github_splits"
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "_data.zip.tmp"
    with urllib.request.urlopen(GH_ZIP_URL, timeout=300) as r, zip_path.open("wb") as f:
        f.write(r.read())
    got = sha256(zip_path)
    if got != GH_ZIP_SHA256:
        zip_path.unlink()
        raise SystemExit(f"GitHub data.zip SHA-256 changed: got {got}. Re-check SOURCE.md.")
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for m in GH_MEMBERS:
            if m not in names:
                raise SystemExit(f"{m} missing from data.zip")
            # fixed destination names only: no path from the archive is used
            (dest / m).write_bytes(z.read(m))
    zip_path.unlink()
    for m in GH_MEMBERS:
        if not check(f"github_splits/{m}"):
            raise SystemExit(f"HASH MISMATCH after extraction: github_splits/{m}")
    print("github splits extracted and verified")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bundle", action="store_true",
                    help="skip the PDF/TXT/label-workbook snapshot")
    args = ap.parse_args()

    fetch_hub_tables()
    fetch_github_splits()
    if not args.skip_bundle:
        fetch_hub_bundle()
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/write_manifest.py")], check=True)
    print("download complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
