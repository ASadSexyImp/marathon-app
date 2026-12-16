"""マラソン結果データ（公開データセット）の取得スクリプト.

出典: AndrewMillerOnline/marathon-results (MIT License)
  https://github.com/AndrewMillerOnline/marathon-results
  各大会の公式結果サイトをスクレイピングして作成された公開データセット。

取得する年:
  - Chicago : 2012-2018
  - London  : 2014-2018
  - Berlin  : 2012-2019

出力: data/raw/<Race>/results-<year>.csv
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/AndrewMillerOnline/marathon-results/master"

# London だけ结合ファイル (results-2010-2013.csv 等) なのでファイル名で指定
FILES: dict[str, list[str]] = {
    "Chicago": [f"results-{y}" for y in range(2012, 2019)],
    "London": ["results-2010-2013", "results-2014-2018"],
    "Berlin": [f"results-{y}" for y in range(2012, 2020)],
}

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip {dest.name} (already exists)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "learning-app/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"  got {dest.name} ({len(data) / 1e6:.1f} MB)")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {dest.name} after {exc!r}")
            time.sleep(2 ** attempt * 5)
    raise RuntimeError(f"failed: {url}")


def main() -> None:
    for race, years in FILES.items():
        print(f"== {race} ==")
        for stem in years:
            url = f"{BASE}/{race}/{stem}.csv"
            download(url, RAW_DIR / race / f"{stem}.csv")
            time.sleep(0.5)
    print("done")


if __name__ == "__main__":
    main()