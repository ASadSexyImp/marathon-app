"""マラソン・フィニッシュタイム予測モデルの学習・評価・エクスポートスクリプト.

データ: data/marathon_anon.csv (scripts/prepare_data.py で生成・匿名化済み)
  - 出典: AndrewMillerOnline/marathon-results (MIT License)
    https://github.com/AndrewMillerOnline/marathon-results
  - Chicago (2012-2018) / London (2014-2018) の公式結果データ

モデル: scikit-learn RandomForestRegressor
  - GridSearchCV (5-fold KFold, neg_mean_absolute_error) でハイパーパラメータを最適化
  - 2 モデル構成
      attribute : 性別・年齢帯・大会・年のみからタイムを予測 (事前予測)
      personal  : + ハーフ地点実測タイム (レース中のゴール予測)

評価: 5-fold 交差検証の cross_val_predict による MAE / R² と、
  「平均値予測」ベースラインとの差を表示する。

書き出し:
  models/forests.npz     決定木構造 (feature / threshold / left / right / value / tree_start)
  models/metadata.json   特徴量名・集計データ・評価指標

  sklearn の pickle (joblib) は sklearn / numpy のバージョン間に互換性保証が
  なく、学習環境とデプロイ先 (Streamlit Cloud) のバージョンが異なると
  読み込みに失敗する。そのため、決定木構造だけを安定した数値配列形式
  (NPZ) に書き出し、アプリ側では sklearn を使わず純粋な numpy コードで
  推論 (決定木を walk) を実行する。

実行: python models/model.py   (リポジトリ直下から)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "marathon_anon.csv"
MODEL_DIR = Path(__file__).resolve().parent  # models/
PARAM_GRID = {"max_depth": [12, 16, 24], "min_samples_leaf": [5, 20], "n_estimators": [300]}
MAX_EVAL_ROWS = 100_000  # パラメータ探索に使う上限行数 (学習時間の抑制)


def div_sort_key(d: str) -> tuple[int, int]:
    lo, _, hi = d.partition("-")
    try:
        return (int(lo), int(hi))
    except ValueError:
        return (999, 999)


def evaluate(tag: str, X, y) -> tuple[RandomForestRegressor, dict]:
    """GridSearchCV + 5-fold 交差検証でパラメータを探索し、全行で再学習したモデルと指標を返す.

    探索 (GridSearchCV と cross_val_predict) は最大 MAX_EVAL_ROWS 行のサンプリング
    に対して行い、最終モデルは全行で再学習する。
    """
    rng = np.random.default_rng(42)
    if len(y) > MAX_EVAL_ROWS:
        idx = rng.choice(len(y), size=MAX_EVAL_ROWS, replace=False)
        X_s, y_s = X[idx], y[idx]
    else:
        X_s, y_s = X, y

    grid = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    grid.fit(X_s, y_s)
    best_params = grid.best_params_
    best = grid.best_estimator_

    # 交差検証予測 (各データ点が「その点を含まない fold で学習したモデル」で予測される)
    pred = cross_val_predict(best, X_s, y_s,
                             cv=KFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1)
    mae = mean_absolute_error(y_s, pred)
    r2 = r2_score(y_s, pred)
    baseline = mean_absolute_error(y_s, np.full_like(y_s, y_s.mean(), dtype=float))
    print(f"[{tag}] best={best_params}")
    print(f"[{tag}] CV MAE: {mae / 60:.2f} 分 (baseline 平均値予測: {baseline / 60:.2f} 分)  R2: {r2:.3f}")

    full = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params)
    full.fit(X, y)
    metrics = {
        "cv_mae_min": mae / 60,
        "baseline_mae_min": baseline / 60,
        "cv_r2": r2,
        "n_train": int(len(y)),
        "n_eval_rows": int(len(y_s)),
        "best_params": best_params,
    }
    return full, metrics


def export_forest(model: RandomForestRegressor, prefix: str, store: dict) -> None:
    """RandomForest の各決定木を平たんな配列に連結して store に追加する."""
    feats, thrs, lefts, rights, vals = [], [], [], [], []
    starts = []
    pos = 0
    for est in model.estimators_:
        t = est.tree_
        n = t.node_count
        starts.append(pos)
        feats.append(t.feature.astype(np.int32))
        thrs.append(t.threshold.astype(np.float64))
        lefts.append(t.children_left.astype(np.int32))
        rights.append(t.children_right.astype(np.int32))
        vals.append(t.value[:, 0, 0].astype(np.float64))
        pos += n
    store[f"{prefix}__feature"] = np.concatenate(feats)
    store[f"{prefix}__threshold"] = np.concatenate(thrs)
    store[f"{prefix}__left"] = np.concatenate(lefts)
    store[f"{prefix}__right"] = np.concatenate(rights)
    store[f"{prefix}__value"] = np.concatenate(vals)
    store[f"{prefix}__tree_start"] = np.array(starts, dtype=np.int64)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"rows: {len(df):,}")

    divisions = sorted(df["division"].unique(), key=div_sort_key)
    races = sorted(df["race"].unique())
    years = sorted(int(v) for v in df["year"].unique())
    div_index = {d: i for i, d in enumerate(divisions)}
    race_index = {r: i for i, r in enumerate(races)}
    year0 = years[0]

    base_cols = np.column_stack([
        (df["gender"] == "Male").astype(int),
        df["division"].map(div_index).astype(int),
        df["race"].map(race_index).astype(int),
        df["year"] - year0,
    ])
    y = df["time_s"].to_numpy(float)

    # --- モデルA: 属性予測 (性別・年齢帯・大会・年) ---
    model_a, metrics_a = evaluate("model A (属性)", base_cols, y)
    imp_a = dict(zip(["gender", "division", "race", "year"],
                     model_a.feature_importances_.round(4)))
    print("[A] importances:", imp_a)

    # --- モデルB: 個人予測 (ハーフ地点実測タイムを含む) ---
    has_half = df["time_half_s"].notna()
    print(f"rows with half time: {int(has_half.sum()):,}")
    X_b = np.column_stack([base_cols[has_half.to_numpy()],
                           df.loc[has_half, "time_half_s"].to_numpy(float)])
    y_b = y[has_half.to_numpy()]
    model_b, metrics_b = evaluate("model B (個人)", X_b, y_b)
    imp_b = dict(zip(["gender", "division", "race", "year", "half_time"],
                     model_b.feature_importances_.round(4)))
    print("[B] importances:", imp_b)

    # --- 書き出し (バージョン非依存の NPZ + metadata.json) ---
    store: dict[str, np.ndarray] = {}
    export_forest(model_a, "attribute", store)
    export_forest(model_b, "personal", store)
    np.savez_compressed(MODEL_DIR / "forests.npz", **store)

    meta = {
        "divisions": divisions,
        "races": races,
        "years": years,
        "aggregate": pd.read_csv(ROOT / "data" / "marathon_aggregate.csv").to_dict(orient="records"),
        "metrics": {"attribute": metrics_a, "personal": metrics_b},
        "feature_importances": {"attribute": imp_a, "personal": imp_b},
        "trained_on": pd.Timestamp.now(tz="Asia/Tokyo").isoformat(),
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for f in ["forests.npz", "metadata.json"]:
        p = MODEL_DIR / f
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    sys.exit(main())