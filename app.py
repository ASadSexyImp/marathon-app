"""マラソン・フィニッシュタイム予測アプリ.

models/model.py で学習・評価したモデルの決定木構造を models/forests.npz に
書き出して読み込み、純粋な numpy のコードで木をたどって予測を実行する。

pickle ファイルのまま使用しないのは、sklearn / numpy のバージョン間に
互換性保証がなく、学習環境とデプロイ先 (Streamlit Cloud) のバージョンが
異なると読み込みに失敗しやすいため。

データ: Andrew Miller, marathon-results (MIT License)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "models"

st.set_page_config(page_title="マラソン・タイム予測", page_icon="🏃", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Zen+Kaku+Gothic+New:wght@400;500;700;900&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Zen Kaku Gothic New', sans-serif;
}

.hero {
    padding-bottom: 0.9rem;
    margin-bottom: 1.3rem;
    border-bottom: 3px solid #e8590c;
}
.hero-title {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #1c2733;
}
.hero-sub {
    font-size: 0.9rem;
    color: #5f6b76;
    line-height: 1.7;
    margin-top: 0.3rem;
}

.result-card {
    background: #1c2733;
    border-radius: 16px;
    padding: 1.5rem 1.7rem 1.3rem;
    margin-bottom: 0.5rem;
}
.result-label {
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    color: #93a5b5;
}
.result-time {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 4.2rem;
    font-weight: 700;
    line-height: 1.15;
    color: #ffffff;
}
.result-meta {
    font-size: 0.85rem;
    color: #c3ced8;
    border-top: 1px solid #33414f;
    padding-top: 0.7rem;
    margin-top: 0.3rem;
}
.result-meta b {
    color: #ffa26e;
    font-weight: 700;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1c2733;
    margin: 1.6rem 0 0.6rem;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    npz = np.load(MODEL_DIR / "forests.npz")
    arrays = {k: npz[k] for k in npz.files}
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return arrays, meta


arrays, meta = load_model()
DIVISIONS: list[str] = meta["divisions"]
RACES: list[str] = meta["races"]
YEARS: list[int] = [int(y) for y in meta["years"]]
agg = pd.DataFrame(meta["aggregate"])

div_index = {d: i for i, d in enumerate(DIVISIONS)}
race_index = {r: i for i, r in enumerate(RACES)}
year0 = YEARS[0]


def fmt_time(seconds: float) -> str:
    """秒を 3:45:20 のような表記に変換する."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_pace(seconds: float, distance_km: float = 42.195) -> str:
    """1km あたりの平均ペースに変換する."""
    per_km = seconds / distance_km
    m, s = divmod(int(round(per_km)), 60)
    return f"{m}:{s:02d} /km"


def predict(prefix: str, x: np.ndarray) -> tuple[float, float, float]:
    """決定木を 1 本ずつ純 numpy でたどった予測値から、中央値と 10-90% の帯を返す."""
    feature = arrays[f"{prefix}__feature"]
    threshold = arrays[f"{prefix}__threshold"]
    left = arrays[f"{prefix}__left"]
    right = arrays[f"{prefix}__right"]
    value = arrays[f"{prefix}__value"]
    tree_start = arrays[f"{prefix}__tree_start"]

    per_tree = np.empty(len(tree_start))
    for i in range(len(tree_start)):
        base = tree_start[i]
        node = 0
        while left[base + node] >= 0:  # 葉ノードまで分岐する
            if x[feature[base + node]] <= threshold[base + node]:
                node = left[base + node]
            else:
                node = right[base + node]
        per_tree[i] = value[base + node]
    return (float(np.median(per_tree)),
            float(np.percentile(per_tree, 10)),
            float(np.percentile(per_tree, 90)))


# ---------- サイドバー: 入力 ----------
st.sidebar.header("入力")
mode = st.sidebar.radio(
    "予測のしかた",
    ["レース前に予測 (属性のみ)", "レース中に予測 (ハーフの実測タイムを使う)"],
)
gender = st.sidebar.selectbox("性別", ["Male", "Female"])
division = st.sidebar.selectbox("年齢帯", DIVISIONS, index=min(4, len(DIVISIONS) - 1))
race = st.sidebar.selectbox("大会", RACES)
year = st.sidebar.selectbox("大会年", YEARS, index=len(YEARS) - 1)

half_min = None
if mode.startswith("レース中"):
    half_min = st.sidebar.slider(
        "ハーフ地点の実測タイム (分)", 60, 180, 105, step=1,
        help="同レースのハーフ地点を通過した実測タイム。事前のハーフ PB ではありません。",
    )

# ---------- 予測 ----------
x = [1.0 if gender == "Male" else 0.0, float(div_index[division]),
     float(race_index[race]), float(year - year0)]
if half_min is not None:
    med, lo, hi = predict("personal", np.array(x + [half_min * 60]))
else:
    med, lo, hi = predict("attribute", np.array(x))

# ---------- メイン画面 ----------
st.markdown(
    '<div class="hero">'
    '<div class="hero-title">マラソン・タイム予測</div>'
    '<div class="hero-sub">'
    "同じ条件で走った人の結果から「およそどんなタイムでゴールするか」を予測します。"
    "Chicago と London マラソンの完走者 約47万人分のデータで学習済みです。"
    "</div></div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="result-card">'
    '<div class="result-label">予測フィニッシュタイム (中央値)</div>'
    f'<div class="result-time">{fmt_time(med)}</div>'
    '<div class="result-meta">'
    f"平均ペース <b>{fmt_pace(med)}</b>　｜　予測のばらつき <b>{fmt_time(lo)} – {fmt_time(hi)}</b>"
    "</div></div>",
    unsafe_allow_html=True,
)
st.caption(
    "※ 予測は「同じ性別・年齢帯・大会の完走者の分布」からの推定で、"
    "個人の実力 (練習量やレース歴) は考慮していません。"
)

# ---------- 同じ条件の実データと比べる ----------
st.markdown('<div class="section-title">同じ条件の実データ</div>', unsafe_allow_html=True)
seg = agg[(agg["race"] == race) & (agg["gender"] == gender) & (agg["division"] == division)]
if len(seg) == 0:  # 年齢帯が一致しない場合は、年齢の近い帯で代用する
    seg = agg[(agg["race"] == race) & (agg["gender"] == gender)]
if len(seg) > 0:
    rows = [
        {
            "年": int(r["year"]),
            "完走者数": int(r["n"]),
            "タイムの中央値": fmt_time(r["median"]),
            "人の半々が収まる範囲": f'{fmt_time(r["p25"])} – {fmt_time(r["p75"])}',
        }
        for _, r in seg.iterrows()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("※ 実データは大会公式結果の集計です。モデルの予測は、この分布の中心付近に収まるよう学習しています。")
else:
    st.write("この条件のデータが見つかりませんでした。")

# ---------- モデルについて ----------
with st.expander("この予測はどのように作られている？ (モデルと評価)"):
    st.markdown(
        "scikit-learn の RandomForestRegressor を使っています。"
        "たくさんの決定木を作り、それぞれに予測をさせて、その中央値を返す方式です。"
    )
    st.markdown(
        "- **属性のみ**: 「性別・年齢帯・大会・年」から予測します。"
        "ハーフの実測タイムがわからない場合の予測には、こちらを使っています。\n"
        "- **ハーフの実測タイムを使う**: 実測タイムも特徴量に加えて学習させています。"
        "誤差は小さくなります。"
    )
    st.markdown(
        "**どう評価したか**\n\n"
        "5-fold の交差検証を使いました。データを5つに分け、4つで学習して残りの1つで試す、"
        "というのを5回行い、その時の誤差 (MAE: 平均して何分ずれるか) を平均しています。"
    )
    m1 = meta["metrics"]["personal"]
    m2 = meta["metrics"]["attribute"]
    st.table(pd.DataFrame({
        "やりかた": ["ハーフの実測タイム + 属性", "属性のみ"],
        "誤差 (MAE)": [f"約 {m1['cv_mae_min']:.0f} 分", f"約 {m2['cv_mae_min']:.0f} 分"],
    }))
    st.caption(
        "同じ性別・年齢帯の人でも速さは人それぞれなので、実測タイムを使わないと"
        "誤差が大きなままになるのが理由です。"
    )

    imp = meta["feature_importances"]["personal"] if half_min is not None \
        else meta["feature_importances"]["attribute"]
    ja = {"gender": "性別", "division": "年齢帯", "race": "大会",
          "year": "大会年", "half_time": "ハーフの実測タイム"}
    imp_df = pd.DataFrame({"特徴": [ja[k] for k in imp], "重要度": [imp[k] for k in imp]})
    st.bar_chart(imp_df.set_index("特徴"))

# ---------- データとライセンス ----------
with st.expander("データとライセンス"):
    st.markdown(
        "- データ: Andrew Miller, *marathon-results* (MIT License) — "
        "https://github.com/AndrewMillerOnline/marathon-results\n"
        "  Chicago Marathon 2012-2018 / London Marathon 2014-2018 の公式結果を収集したもの。\n"
        "- 前処理 (scripts/prepare_data.py) で、氏名・連絡先・所属・bib 番号など、"
        "個人を特定できる列は除去しています。\n"
        "- このアプリは医学的・練習上の助言ではありません。"
    )