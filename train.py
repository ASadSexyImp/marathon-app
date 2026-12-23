"""マラソン・フィニッシュタイム予測モデルの学習・評価スクリプト.

データ: data/marathon_anon.csv (scripts/prepare_data.py で生成・匿名化済み)
  - 出典: AndrewMillerOnline/marathon-results (MIT License)
    https://github.com/AndrewMillerOnline/marathon-results
  - Chicago 2012-2018 / London 2014-2018 の完走者結果 約 32 万行
  - 個人を特定する情報 (氏名・URL・bib・club 等) は前処理で除去済み

モデル (どちらも scikit-learn RandomForestRegressor):
  - モデルA「事前予測」  : 性別 / 年齢帯 / 大会 / 年 → 完走タイム
  - モデルB「ハーフ地点予測」: A の特徴量 + ハーフ地点の実測タイム → 完走タイム
    ※ B のハーフタイムは同レースの中間計測であり、レース中予測用。
      事前のハーフPBからの外挿には使用しないこと。
  - 評価: 5-fold 交差検証 (MAE・R²、ベースライン比較)

出力: model/bundle.joblib

実行: python train.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, GridSearchCV

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "marathon_anon.csv"
MODEL_DIR = ROOT / "model"

PARAM_GRID = {
    "max_depth": [12, 16, 24],
    "min_samples_leaf": [5, 20],
    "n_estimators": [300],
}


def div_sort_key(d: str) -> tuple[int, int]:
    lo, _, hi = d.partition("-")
    try:
        return (int(lo), int(hi))
    except ValueError:
        return (999, 999)


def evaluate(model_factory_params: dict, X, y, label: str) -> tuple[dict, dict]:
    """GridSearchCV + 交差検証を行い、(best_params, metrics) を返す。"""
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    grid.fit(X, y)
    pred = cross_val_predict(grid.best_estimator_, X, y,
                             cv=KFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1)
    mae = mean_absolute_error(y, pred)
    r2 = r2_score(y, pred)
    baseline = mean_absolute_error(y, np.full_like(y, y.mean(), dtype=float))
    print(f"[{label}] best={grid.best_params_}")
    print(f"[{label}] CV MAE: {mae / 60:.2f} 分 (baseline: {baseline / 60:.2f} 分)  R2: {r2:.3f}")
    metrics = {
        "cv_mae_min": mae / 60,
        "cv_r2": r2,
        "baseline_mae_min": baseline / 60,
        "n_train": int(len(y)),
        "best_params": grid.best_params_,
    }
    return grid.best_params_, metrics


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"rows: {len(df):,}")

    divisions = sorted(df["division"].unique(), key=div_sort_key)
    races = sorted(df["race"].unique())
    years = sorted(df["year"].unique())
    div_index = {d: i for i, d in enumerate(divisions)}
    race_index = {r: i for i, r in enumerate(races)}

    base_cols = np.column_stack([
        (df["gender"] == "Male").astype(int),
        df["division"].map(div_index),
        df["race"].map(race_index),
        df["year"] - years[0],
    ])
    y = df["time_s"].to_numpy(float)

    rng = np.random.default_rng(42)

    # --- モデルA: 属性予測 (全行) ---
    idx_a = rng.choice(len(df), size=min(100_000, len(df)), replace=False)
    params_a, metrics_a = evaluate(PARAM_GRID, base_cols[idx_a], y[idx_a], "model A (属性)")
    model_a = RandomForestRegressor(random_state=42, n_jobs=-1, **params_a)
    model_a.fit(base_cols, y)
    imp_a = dict(zip(["gender", "division", "race", "year"], model_a.feature_importances_.round(4)))
    print("[A] importances:", imp_a)

    # --- モデルB: 個人予測 (ハーフタイムを持つ行のみ) ---
    has_half = df["time_half_s"].notna()
    print(f"rows with half time: {has_half.sum():,}")
    half = df.loc[has_half, "time_half_s"].to_numpy(float)
    X_b = np.column_stack([base_cols[has_half.to_numpy()], half])
    y_b = y[has_half.to_numpy()]
    idx_b = rng.choice(len(y_b), size=min(100_000, len(y_b)), replace=False)
    params_b, metrics_b = evaluate(PARAM_GRID, X_b[idx_b], y_b[idx_b], "model B (個人)")
    model_b = RandomForestRegressor(random_state=42, n_jobs=-1, **params_b)
    model_b.fit(X_b, y_b)
    imp_b = dict(zip(["gender", "division", "race", "year", "half_time"],
                      model_b.feature_importances_.round(4)))
    print("[B] importances:", imp_b)

    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "divisions": divisions,
        "races": races,
        "years": [int(v) for v in years],
        "models": {"attribute": model_a, "personal": model_b},
        "metrics": {"attribute": metrics_a, "personal": metrics_b},
        "feature_importances": {"attribute": imp_a, "personal": imp_b},
        "aggregate": pd.read_csv(ROOT / "data" / "marathon_aggregate.csv").to_dict(orient="records"),
        "trained_on": pd.Timestamp.now(tz="Asia/Tokyo").isoformat(),
    }
    out = MODEL_DIR / "bundle.joblib"
    joblib.dump(bundle, out, compress=3)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())