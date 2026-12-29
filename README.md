# マラソン・フィニッシュタイム予測アプリ

公開マラソン結果データ (Chicago / London 完走者 約32万人) で機械学習モデルを学習し、
「あなたのマラソン完走タイム予測」を行う Streamlit アプリ。
最終課題「機械学習モデルを搭載したアプリケーションの作成」用。

## 何をするアプリか

- **誰の・何のためのアプリか**: マラソンやランニングに関心ある人（自分と走友）のための
  タイム予測アプリ。「自分のハーフタイムからフルの予測タイムは？」「自分の年齢帯の
  完走者はどんなタイム分布？」が触って分かる。
- **予測モード**:
  - 🎯 個人予測: 性別・年齢帯・大会・年 + **自分のハーフタイム** → 完走タイム
    （交差検証 MAE ≈ 11 分、R² ≈ 0.91）
  - 👥 属性予測: 性別・年齢帯・大会・年 → 完走タイム（MAE ≈ 44 分。
    同年代のばらつきが大きいことを正直に表示）
- リーゲル公式 (T₂ = T₁ × (D₂/D₁)^1.06) との比較も表示

## データ

- **出典**: Andrew Miller, [marathon-results](https://github.com/AndrewMillerOnline/marathon-results) (MIT License)
  - Chicago Marathon 2012-2018 / London Marathon 2014-2018 の公式完走結果
- **匿名化**: 氏名・details_url・bib・club・city_state などの個人を特定する列は
  `scripts/prepare_data.py` で除去し、匿名化データ (`data/marathon_anon.csv`) のみを保持。
- **取得**: `scripts/download_data.py` が GitHub raw から生データ (`data/raw/`) を取得
  （生データは .gitignore 済み・リポジトリには匿名化データと集計のみ同梱）

## モデル

- scikit-learn `RandomForestRegressor` を `train.py` の**自分のコードで学習・GridSearchCV 評価**
- 5-fold 交差検証（10 万行サンプリング）:
  - 個人予測モード: MAE ≈ 11.5 分（ベースライン 43 分）、R² ≈ 0.91
  - 属性予測モード: MAE ≈ 43.6 分（ベースライン 45.8 分）、R² ≈ 0.09
    （同一年齢帯・性別内のばらつきが本質的に大きいため。これはモデルの限界 rather than バグ
    であり、アプリ上也分に開示している）
- 学習済みモデルの決定木構造は `scripts/export_model.py` で
  `model/forests.npz` + `model/metadata.json` （バージョン非依存の数値配列形式）に変換して同梱。
  **推論は sklearn ではなく自前 numpy コード**（app.py の `forest_predict`）で実行するため、
  実行環境の sklearn / numpy バージョンに依存しない。
  （pickle 形式の `bundle.joblib` はバージョン間互換性が保証されないため .gitignore 済み）

## 使い方

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (任意) データを取得・整形して再学習
python scripts/download_data.py
python scripts/prepare_data.py
python train.py
python scripts/export_model.py  # npz 形式に変換

# アプリ起動
streamlit run app.py
```

## デプロイ (Streamlit Community Cloud)

1. このリポジトリを GitHub に push
2. https://share.streamlit.io でリポジトリ連携
3. Main file path: `app.py` を指定して Deploy

## ファイル構成

```
app.py                     # Streamlit アプリ（モデル読み込み → 推論 → 表示）
train.py                   # モデルの学習・評価スクリプト
scripts/download_data.py   # 公開データセットの取得
scripts/prepare_data.py    # 前処理・匿名化
scripts/export_model.py    # 学習済みモデルを .npz に書き出し
data/marathon_anon.csv     # 匿名化済み学習データ
data/marathon_aggregate.csv # 集計データ（UI の実分布表示用）
model/forests.npz          # 学習済みモデル（決定木構造・数値配列形式）
model/metadata.json        # 特徴量名・集計データ・評価指標
requirements.txt
```

## 注意事項

- 予測は「同じ属性の完走者の分布」からの推定であり、個人の実力（練習量・レース歴）は
  考慮されません。
- 個人情報（氏名等）はアプリ・リポジトリ含めていません。
- データ出典 (MIT License) はアプリ内・README に出典明記済み。