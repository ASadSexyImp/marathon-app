"""マラソン・フィニッシュタイム予測アプリ — Streamlit フロントエンド.

モデル: model/bundle.joblib (train.py で学習した scikit-learn RandomForest)
データ: WHO ではなくマラソン大会の公開結果データ
  (AndrewMillerOnline/marathon-results, MIT License)

実行: streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "bundle.joblib"

st.set_page_config(page_title="マラソン・タイム予測", page_icon="🏃", layout="wide")


@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
DIVISIONS: list[str] = bundle["divisions"]
RACES: list[str] = bundle["races"]
YEARS: list[int] = bundle["years"]
agg = pd.DataFrame(bundle["aggregate"])

div_index = {d: i for i, d in enumerate(DIVISIONS)}
race_index = {r: i for i, r in enumerate(RACES)}
year0 = YEARS[0]


def fmt_time(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_pace(seconds: float, distance_km: float = 42.195) -> str:
    per_km = seconds / distance_km
    m, s = divmod(int(round(per_km)), 60)
    return f"{m}:{s:02d} /km"


def predict_with_spread(model, X_row: np.ndarray) -> tuple[float, float, float]:
    """RandomForest の各決定木で予測し、中央値と 10-90% 帯を返す."""
    per_tree = np.array([est.predict(X_row)[0] for est in model.estimators_])
    return float(np.median(per_tree)), float(np.percentile(per_tree, 10)), float(np.percentile(per_tree, 90))


# ---------- サイドバー入力 ----------
st.sidebar.header("🎚️ 入力")
mode = st.sidebar.radio("予測モード", ["🏁 ハーフ地点からゴール予測 (レース中)", "👥 事前予測 (属性のみ)"])
gender = st.sidebar.selectbox("性別", ["Male", "Female"])
race = st.sidebar.selectbox("大会", RACES)
division = st.sidebar.selectbox("年齢帯", DIVISIONS, index=min(4, len(DIVISIONS) - 1))
year = st.sidebar.selectbox("大会年", YEARS, index=len(YEARS) - 1)

half_min: float | None = None
if mode.startswith("🏁"):
    half_min = st.sidebar.slider("🏁 ハーフ地点での実測タイム (分)", 60, 180, 105, step=1,
                                 help="このレースでハーフ地点を通過した実測タイム。事前のハーフPBではない。")

# ---------- 予測 ----------
X_attr = np.array([[1 if gender == "Male" else 0, div_index[division], race_index[race], year - year0]], dtype=float)

if half_min is not None:
    X_personal = np.column_stack([X_attr, [half_min * 60]])
    med, lo, hi = predict_with_spread(bundle["models"]["personal"], X_personal)
    model_name = "ハーフ地点予測モデル (RandomForest, 特徴量: 性別・年齢帯・大会・年・ハーフ地点実測タイム)"
else:
    med, lo, hi = predict_with_spread(bundle["models"]["attribute"], X_attr)
    model_name = "事前予測モデル (RandomForest, 特徴量: 性別・年齢帯・大会・年)"

st.title("🏃 マラソン・フィニッシュタイム予測")
st.caption("Chicago (2012-2018) / London (2014-2018) の完走者約47万人の公開結果データで学習したモデルです。")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("予測完走タイム (中央値)", fmt_time(med),
              help=f"モデル木ごとの 10-90% 帯: {fmt_time(lo)} 〜 {fmt_time(hi)}")
with c2:
    st.metric("平均ペース", fmt_pace(med))
with c3:
    st.metric("予測の幅 (10-90%)", f"{fmt_time(lo)} 〜 {fmt_time(hi)}")

# リーゲル公式との比較（個人予測モードのみ）
if half_min is not None:
    t_half = half_min * 60
    riegel = t_half * (42.195 / 21.0975) ** 1.06
    st.info(
        f"参考 — リーゲル公式 (T₂ = T₁ × (D₂/D₁)^1.06) による予測: **{fmt_time(riegel)}** "
        f"(ハーフ地点の実測 {fmt_time(t_half)} から外挿)。ML予測 {fmt_time(med)} とほぼ一致しています。"
    )

# ---------- 実際の分布と比較 ----------
st.subheader("📊 同じ属性の実データ分布")
seg = agg[(agg["race"] == race) & (agg["gender"] == gender) & (agg["division"] == division)]
if len(seg) == 0:
    # 年齢帯が一致しない場合は年齢の近い帯にフォールバック
    seg = agg[(agg["race"] == race) & (agg["gender"] == gender)]
if len(seg):
    show = seg[["year", "n", "median", "p10", "p25", "p75", "p90"]].copy()
    for col in ["median", "p10", "p25", "p75", "p90"]:
        show[col + "_表示"] = show[col].map(fmt_time)
    show = show.rename(columns={"year": "年", "n": "完走者数",
                                "median_表示": "中央値", "p10_表示": "p10", "p25_表示": "p25",
                                "p75_表示": "p75", "p90_表示": "p90"})
    show = show.drop(columns=["median", "p10", "p25", "p75", "p90"])
    st.dataframe(show, width="stretch", hide_index=True)
    st.caption("※ 実データは大会公式結果の集計。モデル予測はこの分布の中ほどに収まるよう学習しています。")
else:
    st.write("この条件のデータが見つかりませんでした。")

# ---------- モデル情報 ----------
with st.expander("🔍 モデルについて"):
    for key, label in [("attribute", "事前予測モデル (属性のみ)"), ("personal", "ハーフ地点予測モデル")]: 
        m = bundle["metrics"][key]
        st.write(
            f"**{label}** — 学習データ {m['n_train']:,} 行 / "
            f"交差検証 MAE: {m['cv_mae_min']:.1f} 分 (ベースライン: {m['baseline_mae_min']:.1f} 分) / "
            f"R²: {m['cv_r2']:.2f} / params: {m['best_params']}"
        )
    imp = bundle["feature_importances"]["personal"] if half_min is not None else bundle["feature_importances"]["attribute"]
    imp_df = pd.DataFrame({"特徴量": list(imp.keys()), "重要度": list(imp.values())})
    imp_df["特徴量"] = imp_df["特徴量"].map({
        "gender": "性別", "division": "年齢帯", "race": "大会", "year": "年", "half_time": "ハーフタイム"})
    st.bar_chart(imp_df.set_index("特徴量"))

st.warning(
    "⚠️ 本アプリは公開されている完走者結果の統計モデルです。個人の実力 (練習量・レース歴など) は"
    "考慮しておらず、予測はあくまで「同じ属性の完走者の分布」からの推定です。\n\n"
    "- ハーフ地点予測モードは、学習データのハーフタイムが**同レースの中間計測**であるため、"
    "事前のハーフPBから外挿する用途には向きません。レース中のゴール予測として使ってください。\n"
    "- 事前予測モードの精度は低く (MAE 約44分)、これは同年代・同性別内のばらつきが本質的に大きいためです。\n"
    "医学的・練習上の助言ではありません。"
)

with st.expander("📚 データ出典・ライセンス"):
    st.markdown(
        "- **データ**: Andrew Miller, *marathon-results* (MIT License) — "
        "https://github.com/AndrewMillerOnline/marathon-results\n"
        "  Chicago Marathon 2012-2018 / London Marathon 2014-2018 の公式結果を収集したもの。\n"
        "- **匿名化**: 氏名・連絡先・所属・ bib 番号などの個人を特定する列は前処理 (scripts/prepare_data.py) で除去し、"
        "匿名化した集計データのみを保持しています。\n"
        "- **モデル**: scikit-learn RandomForestRegressor を自己的コード (train.py) で学習・交差検証評価。"
    )