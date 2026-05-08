#!/usr/bin/env python
import os
import sys
import shutil
import subprocess
from pathlib import Path

def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    dataset = sys.argv[1] if len(sys.argv) > 1 else "ArtificialAnalysis/AA-LCR"
    local_dir = sys.argv[2] if len(sys.argv) > 2 else "./AA-LCR"
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    if shutil.which("huggingface-cli"):
        cmd = [
            "huggingface-cli", "download",
            "--repo-type", "dataset",
            "--resume-download",
            dataset,
            "--local-dir", local_dir,
            "--local-dir-use-symlinks", "False",
        ]
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            cmd.extend(["--token", token])
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(
                    repo_id=dataset,
                    repo_type="dataset",
                    local_dir=local_dir,
                    local_dir_use_symlinks=False,
                )
            except Exception:
                from datasets import load_dataset
                ds = load_dataset(dataset)
                if isinstance(ds, dict):
                    for split, data in ds.items():
                        data.to_json(str(Path(local_dir) / f"{split}.json"))
                else:
                    ds.to_json(str(Path(local_dir) / "dataset.json"))
    else:
        from datasets import load_dataset
        ds = load_dataset(dataset)
        if isinstance(ds, dict):
            for split, data in ds.items():
                data.to_json(str(Path(local_dir) / f"{split}.json"))
        else:
            ds.to_json(str(Path(local_dir) / "dataset.json"))

    print(f"Downloaded to: {local_dir}")

if __name__ == "__main__":
    main()
