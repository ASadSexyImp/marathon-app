"""学習済み RandomForest をバージョン非依存の独自形式 (.npz + metadata.json) に書き出す.

Why:
  scikit-learn の pickle (bundle.joblib) は sklearn / numpy のバージョン間での
  互換性が保証されない。学習環境 (Python 3.9 / sklearn 1.6.1) と
  デプロイ先 (Streamlit Cloud / Python 3.14 / 新版 sklearn) が異なると
  Tree オブジェクトの復元に失敗する。

  そこで、決定木構造だけを安定した数値配列形式 (NPZ) に書き出し、
  アプリ側では sklearn を使わず純粋な numpy コードで推論する。

出力:
  model/forests.npz     決定木構造 (feature / threshold / left / right / value / tree_start)
  model/metadata.json   特徴量名・集計データ・学習時の評価指標

実行: python scripts/export_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "model" / "bundle.joblib"
OUT_NPZ = ROOT / "model" / "forests.npz"
OUT_META = ROOT / "model" / "metadata.json"


def export_forest(model, prefix: str, store: dict) -> None:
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
    bundle = joblib.load(BUNDLE)
    store: dict[str, np.ndarray] = {}
    for name, model in bundle["models"].items():
        export_forest(model, name, store)
        print(f"exported: {name}")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **store)
    print(f"wrote {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB)")

    meta = {
        "divisions": bundle["divisions"],
        "races": bundle["races"],
        "years": [int(y) for y in bundle["years"]],
        "aggregate": bundle["aggregate"],
        "metrics": bundle["metrics"],
        "feature_importances": bundle["feature_importances"],
        "trained_on": bundle.get("trained_on"),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_META}")


if __name__ == "__main__":
    main()
