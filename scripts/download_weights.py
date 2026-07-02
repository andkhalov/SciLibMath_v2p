"""Download production weights from S3 (public bucket, no credentials needed).

Usage:
  python scripts/download_weights.py            # default location
  python scripts/download_weights.py --out weights/e8c_low_va_cnxt

Skips files that already exist with the correct size.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://object.pscloud.io/scilibmath-v2p/e8c_low_va_cnxt"
FILES = ["model.safetensors", "config.json"]


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        if dest.exists() and total and dest.stat().st_size == total:
            print(f"  {dest.name}: already present ({total / 1e6:.0f} MB), skipping")
            return
        tmp = dest.with_suffix(dest.suffix + ".part")
        done = 0
        with open(tmp, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done // total
                    sys.stdout.write(f"\r  {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB ({pct}%)")
                    sys.stdout.flush()
        tmp.rename(dest)
        print(f"\r  {dest.name}: done ({done / 1e6:.0f} MB)          ")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None, help="target dir (default: <repo>/weights/e8c_low_va_cnxt)")
    args = p.parse_args()

    out = Path(args.out) if args.out else Path(__file__).resolve().parent.parent / "weights" / "e8c_low_va_cnxt"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Downloading weights to {out}")
    for name in FILES:
        download(f"{BASE_URL}/{name}", out / name)
    print("Weights ready.")


if __name__ == "__main__":
    main()
