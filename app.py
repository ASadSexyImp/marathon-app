""" marathon-app: フルマラソンのフィニッシュタイム予測.

models/model.py で scikit-learn (RandomForestRegressor) を学習・評価し、
決まった木構造を models/forests.npz に書き出す。このアプリでは sklearn を
使わず、純粋な numpy のコードで木をたどって予測する。

pickle を使わないのは、sklearn / numpy のバージョン間に互換性保証がなく、
学習環境とデプロイ先 (Streamlit Cloud) のバージョンが異なると読み込みに
失敗しやすいため。

データ: Andrew Miller, marathon-results (MIT License)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "models"
FULL_KM = 42.195
RIEGEL_EXP = 1.06  # ペース落下モデル (Riegel 1977) でよく使われる指数

st.set_page_config(page_title="マラソン・タイム予測", page_icon="🏃", layout="centered")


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

RACE_JA = {"Chicago": "シカゴ", "London": "ロンドン"}


def division_ja(d: str) -> str:
    """'25-29' → '25〜29歳'."""
    a, b = d.split("-")
    return f"{a}〜{b}歳"


def fmt_time(seconds: float) -> str:
    """秒を 3:45:20 のような表記に変換する."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def fmt_time_html(seconds: float) -> str:
    """ストップウォッチ風 (コロンが点滅する) の大きなタイム表示."""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    parts = [f"{m}:{sec:02d}"] if not h else [str(h), f"{m:02d}", f"{sec:02d}"]
    out: list[str] = []
    for i, p in enumerate(parts):
        if i > 0:
            out.append('<span class="colon">:</span>')
        for ch in p:
            out.append(f'<span class="digit">{ch}</span>')
    return "".join(out)


def pace_str(seconds: float, distance_km: float) -> str:
    """1km あたりの平均ペースを m:ss で返す."""
    per_km = seconds / distance_km
    m, s = divmod(int(round(per_km)), 60)
    return f"{m}:{s:02d}"


def predict(prefix: str, x: np.ndarray) -> tuple[float, float, float]:
    """決定木を 1 本ずつ純 numpy でたどる. 予測値の中央値と 10-90% の帯を返す."""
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


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Zen+Kaku+Gothic+New:wght@400;500;700;900&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Zen Kaku Gothic New', 'Hiragino Sans', 'Noto Sans JP', sans-serif;
}

/* ---------- 疾走感: 共通アニメーション ---------- */
@keyframes run-across {
    0%   { transform: translateX(-8%)  translateY(0); }
    45%  { transform: translateX(46%)  translateY(-5px); }
    50%  { transform: translateX(50%)  translateY(0); }
    55%  { transform: translateX(54%)  translateY(-5px); }
    100% { transform: translateX(108%) translateY(0); }
}
@keyframes lane-slide {
    from { background-position: 0 0; }
    to   { background-position: 56px 0; }
}
@keyframes streak {
    0%   { transform: translateX(-40%); opacity: 0; }
    15%  { opacity: 1; }
    85%  { opacity: 1; }
    100% { transform: translateX(140%); opacity: 0; }
}
@keyframes colon-blink {
    50% { opacity: 0.2; }
}
@keyframes chip-pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(255, 162, 110, 0.30); }
    50%     { box-shadow: 0 0 0 7px rgba(255, 162, 110, 0); }
}

/* ---------- ヒーロー ---------- */
.hero {
    position: relative;
    overflow: hidden;
    padding: 1.4rem 1.6rem 1.0rem;
    margin-bottom: 1.2rem;
    border-radius: 0 0 22px 22px;
    background: linear-gradient(135deg, #101820 0%, #1c2733 55%, #2a3a4a 100%);
    border-bottom: 4px solid #e8590c;
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.hero-title .accent { color: #ffa26e; }
.hero-sub {
    font-size: 0.92rem;
    color: #b7c3ce;
    line-height: 1.7;
    margin-top: 0.35rem;
}
.runner-track {
    position: relative;
    height: 32px;
    margin-top: 0.6rem;
    border-top: 1px dashed rgba(255, 255, 255, 0.18);
}
.runner-track .runner {
    position: absolute;
    left: 0;
    top: 2px;
    font-size: 1.5rem;
    animation: run-across 4.2s linear infinite;
    filter: drop-shadow(0 3px 4px rgba(0, 0, 0, 0.5));
}
.streak {
    position: absolute;
    height: 2px;
    border-radius: 2px;
    background: linear-gradient(90deg, transparent, rgba(255, 162, 110, 0.9), transparent);
    animation: streak 1.6s linear infinite;
}
.streak.s1 { top: 12px; width: 120px; animation-delay: 0s; }
.streak.s2 { top: 26px; width: 80px;  animation-delay: 0.5s; }
.streak.s3 { top: 40px; width: 150px; animation-delay: 1.0s; }

/* ---------- 予測カード ---------- */
.result-card {
    position: relative;
    overflow: hidden;
    background: #101820;
    border-radius: 18px;
    padding: 1.4rem 1.7rem 1.1rem;
    border: 1px solid #2a3a4a;
}
.result-label {
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.14em;
    color: #93a5b5;
}
.result-time {
    font-family: 'Barlow Condensed', 'DIN Alternate', 'Arial Narrow', sans-serif;
    font-size: clamp(2.8rem, 10vw, 4.6rem);
    font-weight: 700;
    line-height: 1.1;
    color: #ffffff;
    font-variant-numeric: tabular-nums;
}
.result-time .digit { display: inline-block; }
.result-time .colon {
    display: inline-block;
    color: #ffa26e;
    animation: colon-blink 1s steps(1) infinite;
    margin: 0 0.04em;
}
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.5rem;
}
.chip {
    display: inline-block;
    background: #1c2733;
    border: 1px solid #33414f;
    border-radius: 999px;
    padding: 0.28rem 0.85rem;
    font-size: 0.84rem;
    color: #e6edf3;
}
.chip b { color: #ffa26e; font-weight: 700; }
.chip.pulse { animation: chip-pulse 2.4s ease-out infinite; }
.lanes {
    height: 8px;
    margin-top: 0.95rem;
    border-radius: 4px;
    background: repeating-linear-gradient(
        100deg,
        rgba(255, 162, 110, 0.5) 0 14px,
        transparent 14px 28px
    );
    animation: lane-slide 0.9s linear infinite;
}

/* ---------- コースマップ ---------- */
.course {
    position: relative;
    height: 44px;
    margin: 0.3rem 0 0.9rem;
    border-radius: 10px;
    background: repeating-linear-gradient(90deg, #1c2733 0 26px, #16202b 26px 52px);
    border: 1px solid #2a3a4a;
    overflow: hidden;
}
.course .tick {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1px;
    background: rgba(255, 255, 255, 0.22);
}
.course .flag {
    position: absolute;
    top: 4px;
    font-size: 1.1rem;
}
.course .runner2 {
    position: absolute;
    top: 6px;
    font-size: 1.05rem;
    animation: run-across 6.5s linear infinite;
}

.section-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #16202b;
    margin: 1.5rem 0 0.6rem;
}
.section-title .bar {
    display: inline-block;
    width: 10px;
    height: 1.05em;
    margin-right: 0.45rem;
    vertical-align: -0.12em;
    border-radius: 2px;
    background: linear-gradient(180deg, #ffa26e, #e8590c);
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ---------- サイドバー: 入力 ----------
st.sidebar.header("🎽 入力")
mode = st.sidebar.radio(
    "予測のしかた",
    ["レース前に予測 (属性のみ)", "レース中に予測 (ハーフの実測タイムを使う)"],
)
gender_ja = st.sidebar.selectbox("性別", ["男性", "女性"])
gender_en = "Male" if gender_ja == "男性" else "Female"
division = st.sidebar.selectbox(
    "年齢帯", DIVISIONS, index=min(3, len(DIVISIONS) - 1), format_func=division_ja,
)
race = st.sidebar.selectbox("大会", RACES, format_func=lambda r: RACE_JA.get(r, r))
year = st.sidebar.selectbox("大会年", YEARS, index=len(YEARS) - 1)

half_min: float | None = None
if mode.startswith("レース中"):
    half_min = st.sidebar.slider(
        "ハーフ地点の実測タイム (分)", 60.0, 180.0, 105.0, step=0.5,
        format="%.1f",
        help="同レースのハーフ地点を通過した実測タイム。事前のハーフ PB ではありません。",
    )

# ---------- 予測 ----------
x = [1.0 if gender_en == "Male" else 0.0, float(div_index[division]),
     float(race_index[race]), float(year - year0)]
if half_min is not None:
    med, lo, hi = predict("personal", np.array(x + [half_min * 60.0]))
else:
    med, lo, hi = predict("attribute", np.array(x))

# ---------- メイン画面 ----------
st.markdown(
    '<div class="hero">'
    '<div class="streak s1"></div><div class="streak s2"></div><div class="streak s3"></div>'
    '<div class="hero-title">マラソン・タイム<span class="accent">予測</span></div>'
    '<div class="hero-sub">'
    "同じ条件で走った人の結果から「およそどんなタイムでゴールするか」を予測します。"
    "シカゴとロンドンの公式結果、完走者 約47.6万人分で学習済みです。"
    "</div>"
    '<div class="runner-track"><span class="runner">🏃</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

mode_label = "ハーフ実測タイムあり" if half_min is not None else "属性のみ (レース前)"
st.markdown(
    '<div class="result-card">'
    '<div class="result-label">予測フィニッシュタイム (予測の中心値)</div>'
    f'<div class="result-time">{fmt_time_html(med)}</div>'
    '<div class="chip-row">'
    f'<span class="chip">平均ペース <b>{pace_str(med, FULL_KM)} /km</b></span>'
    f'<span class="chip">予測のばらつき (分布 10–90%) <b>{fmt_time(lo)} – {fmt_time(hi)}</b></span>'
    f'<span class="chip pulse">モード <b>{mode_label}</b></span>'
    "</div>"
    '<div class="lanes"></div>'
    "</div>",
    unsafe_allow_html=True,
)
st.caption(
    "※ 予測は「同じ性別・年齢帯・大会・年で走った人の分布」からの推定で、"
    "個人の実力 (練習量やレース歴) は考慮していません。"
)

# ---------- ペース推移の目安 (Riegel) ----------
st.markdown(
    '<div class="section-title"><span class="bar"></span>予測ペースで走れた場合、どこを何分で通過？</div>',
    unsafe_allow_html=True,
)
checkpoints = [5, 10, 15, 20, 25, 30, 35, 40]
cols = st.columns(len(checkpoints) + 1)
for i, (col, km) in enumerate(zip(cols, checkpoints + [FULL_KM])):
    t = med * (km / FULL_KM) ** RIEGEL_EXP
    label = "42.195km (ゴール)" if km == FULL_KM else f"{km}km"
    col.metric(label, fmt_time(t))
st.caption(
    f"※ 予測フィニッシュタイムから、平均一定ペースで走れた場合の通過想定です"
    f"(距離-時間モデル: T2 = T1 × (d2/d1)^{RIEGEL_EXP})。"
    "実際は後半になるほどペースが落ちるので、この表は「一定の平均ペースを維持できた場合」の参考値です。"
)

# ---------- コースマップ (装飾) ----------
ticks_html = "".join(
    f'<div class="tick" style="left:{km / FULL_KM * 100:.1f}%"></div>'
    for km in [5, 10, 15, 20, 25, 30, 35, 40]
)
st.markdown(
    '<div class="course">'
    + ticks_html
    + '<div class="flag" style="left:1%">🏳️</div>'
    + '<div class="flag" style="right:1%">🏁</div>'
    + '<div class="runner2">🏃</div>'
    + "</div>",
    unsafe_allow_html=True,
)

# ---------- 同じ条件の実データと比べる ----------
st.markdown(
    '<div class="section-title"><span class="bar"></span>同じ条件の実データ</div>',
    unsafe_allow_html=True,
)
seg = agg[(agg["race"] == race) & (agg["gender"] == gender_en) & (agg["division"] == division)]
if len(seg) == 0:  # 年齢帯が一致しない場合は、同じ性別の全体から代用する
    seg = agg[(agg["race"] == race) & (agg["gender"] == gender_en)]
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