#!/usr/bin/env python
import os
import sys
import argparse
from pathlib import Path

def list_files(root, exts):
    for p in Path(root).rglob("*"):
        if p.is_file():
            if not exts or p.suffix.lower() in exts:
                yield p

def read_text(p):
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        try:
            return p.read_text(errors="ignore")
        except Exception:
            return ""

def merge(root, out, exts, prefix):
    root_path = Path(root)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in sorted(list_files(root_path, exts)):
            rel = str(p.relative_to(root_path))
            t = read_text(p)
            if not t.strip():
                continue
            f.write(f"{prefix}{rel}\n\n")
            f.write(t)
            f.write("\n\n")
    print(str(out_path))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="local/merged/merged.txt")
    ap.add_argument("--exts", default=".txt,.md")
    ap.add_argument("--prefix", default="### FILE: ")
    args = ap.parse_args()
    exts = {s.strip().lower() for s in args.exts.split(",") if s.strip()}
    merge(args.dir, args.out, exts, args.prefix)

if __name__ == "__main__":
    main()
