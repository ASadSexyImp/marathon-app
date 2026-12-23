"""生データ (data/raw/) を整形・匿名化して学習用データを作るスクリプト.

入力: data/raw/<Race>/*.csv  (scripts/download_data.py で取得)
  - 出典: AndrewMillerOnline/marathon-results (MIT License)
    https://github.com/AndrewMillerOnline/marathon-results

処理:
  - 個人を特定する列 (runner_name, details_url, bib_number, club, city_state) は破棄
  - 年齢帯 (division) を正規化
  - タイム (time_full) を秒に変換し、異常値をフィルタ
  - 出力:
      data/marathon_anon.csv      匿名化行レベルデータ (学習用)
      data/marathon_aggregate.csv 大会×年×性別×年齢帯の集計 (リポジトリ同梱用・軽量)
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_ANON = ROOT / "data" / "marathon_anon.csv"
OUT_AGG = ROOT / "data" / "marathon_aggregate.csv"

# 年齢帯の正規化: "50-54" -> "50-54", "18-39" -> "18-39", "70+" -> "70-99"
DIV_RE = re.compile(r"^(\d{1,3})\s*-\s*(\d{1,3})$")
PLUS_RE = re.compile(r"^(\d{1,3})\+?$")


def normalize_division(s: str) -> str | None:
    if not isinstance(s, str):
        return None
    s = s.strip().upper().replace(" ", "")
    m = DIV_RE.match(s)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if 10 <= lo <= 100 and lo <= hi <= 100:
            return f"{lo}-{hi}"
        return None
    m = PLUS_RE.match(s)
    if m:
        lo = int(m.group(1))
        if 18 <= lo <= 90:
            return f"{lo}-99"
    return None


def parse_time_seconds(t) -> float | None:
    if not isinstance(t, str):
        return None
    parts = t.strip().split(":")
    try:
        if len(parts) == 3:
            h, m, s = (int(p) for p in parts)
        elif len(parts) == 2:
            h, m, s = 0, int(parts[0]), int(parts[1])
        else:
            return None
    except ValueError:
        return None
    return h * 3600 + m * 60 + s


# Berlin は年齢帯 (division) 列を持たないため対象外。
# London 2010-2013 は列ズレが多く品質が低いため対象外 (2014-2018 のみ使用)。
RACE_FILES: dict[str, list[str]] = {
    "Chicago": [f"results-{y}" for y in range(2012, 2019)],
    "London": ["results-2014-2018"],
}

BAND_RE = re.compile(r"^\d{1,3}-\d{1,3}$|^\d{1,3}\+$")


def repair_london_shift(df: pd.DataFrame) -> pd.DataFrame:
    """London の club が空の行は 1 列左にずれた CSV になっている。

    例: bib_number に年齢帯 ('50-54') が入っており、division にハーフタイム、
    time_half にフルタイム、time_full が空になっている行を検出して復旧する。
    復旧前はこれらの行が約 81% 除外されていた。
    """
    mask = (df["bib_number"].astype(str).str.strip().str.match(BAND_RE)
            & df["time_full"].fillna("").astype(str).str.strip().eq(""))
    shifted = int(mask.sum())
    if shifted:
        df.loc[mask, ["division", "time_half", "time_full", "bib_number"]] = df.loc[
            mask, ["bib_number", "division", "time_half", "time_full"]].values
        print(f"  repaired {shifted:,} shifted London rows")
    return df


def main() -> None:
    parts = []
    for race, stems in RACE_FILES.items():
        race_dir = RAW_DIR / race
        frames = []
        for stem in stems:
            f = race_dir / f"{stem}.csv"
            df = pd.read_csv(f, dtype=str, low_memory=False)
            if race == "London":
                df = repair_london_shift(df)
            # 年補完 (ファイル名 results-YYYY.csv から)
            m = re.search(r"results-(\d{4})", f.stem)
            if "year" not in df.columns:
                df["year"] = m.group(1) if m else None
            else:
                df["year"] = df["year"].fillna(m.group(1) if m else None)
            df["race"] = race
            frames.append(df)
            print(f"  {race}/{f.name}: {len(df):,} rows, cols={list(df.columns)}")
        parts.append(pd.concat(frames, ignore_index=True))

    df = pd.concat(parts, ignore_index=True)
    print(f"raw total: {len(df):,}")

    # 整形
    df["gender"] = df["gender"].str.strip().str.title()
    df = df[df["gender"].isin(["Male", "Female"])]
    df["division"] = df["division"].map(normalize_division)
    df = df[df["division"].notna()]
    df["time_s"] = df["time_full"].map(parse_time_seconds)
    df = df[df["time_s"].notna()]
    # ハーフタイムも取り出す (個人予測モード用の特徴量)
    df["time_half_s"] = df["time_half"].map(parse_time_seconds) if "time_half" in df.columns else None
    # 異常値フィルタ: フル 1時間未満 / 9時間超 / ハーフ 50分未満・3時間超 / 年が極端に古い
    df["year_i"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[(df["time_s"] >= 3600) & (df["time_s"] <= 9 * 3600) & (df["year_i"] >= 2000)]
    bad_half = df["time_half_s"].notna() & ((df["time_half_s"] < 3000) | (df["time_half_s"] > 10800))
    df.loc[bad_half, "time_half_s"] = None

    keep = ["race", "year_i", "gender", "division", "time_s", "time_half_s"]
    out = df[keep].rename(columns={"year_i": "year"}).reset_index(drop=True)
    print(f"clean rows: {len(out):,}")
    print(out.groupby(["race", "gender"])["time_s"].agg(["count", "median"]).round(0).to_string())

    out.to_csv(OUT_ANON, index=False)
    print(f"wrote {OUT_ANON} ({OUT_ANON.stat().st_size / 1e6:.1f} MB)")

    # 集計データ (リポジトリ同梱用・匿名・軽量)
    agg = (
        out.groupby(["race", "year", "gender", "division"])["time_s"]
        .agg(n="count", median="median", p10=lambda x: x.quantile(0.10),
             p25=lambda x: x.quantile(0.25), p75=lambda x: x.quantile(0.75),
             p90=lambda x: x.quantile(0.90))
        .round(1)
        .reset_index()
    )
    agg.to_csv(OUT_AGG, index=False)
    print(f"wrote {OUT_AGG} ({OUT_AGG.stat().st_size / 1e6:.2f} MB, {len(agg):,} rows)")


if __name__ == "__main__":
    main()