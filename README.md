# マラソン・タイム予測アプリ

同じ条件で走った人の結果から、マラソンのフィニッシュタイムを予測するアプリです。

## やること

サイドバーで性別・年齢帯・大会・年を選ぶと、モデルが「およそどんなタイムでゴールするか」を予測します。
より正確な予測にするには、ハーフ地点の実測タイムも入力してください。

## データ

Andrew Miller, *marathon-results* (MIT License)
https://github.com/AndrewMillerOnline/marathon-results

Chicago Marathon 2012-2018 / London Marathon 2014-2018 の公式結果を収集したもの。
前処理 (scripts/prepare_data.py) で、氏名・連絡先・所属・bib 番号など、
個人を特定できる列は除去しています。

## モデル

scikit-learn の RandomForestRegressor を使っています。
たくさんの決定木を作り、それぞれに予測をさせて、その中央値を返す方式です。

- **属性のみ**: 「性別・年齢帯・大会・年」から予測します。
- **ハーフの実測タイムを使う**: 実測タイムも特徴量に加えて学習させています。

5-fold の交差検証で評価しています。データを5つに分け、4つで学習して残りの1つで試す、
というのを5回行い、その時の誤差 (MAE) を平均しています。

## 実行方法

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## ファイル構成

```
app.py                     # Streamlit アプリ
models/model.py             # モデルの学習・評価スクリプト
models/forests.npz          # 学習済みモデル (決定木構造)
models/metadata.json        # 特徴量名・集計データ・評価指標
scripts/download_data.py   # 公開データセットの取得
scripts/prepare_data.py    # 前処理・匿名化
data/marathon_anon.csv     # 匿名化済み学習データ
data/marathon_aggregate.csv # 集計データ (UI の実分布表示用)
requirements.txt
```

## 注意事項

- 予測は「同じ属性の完走者の分布」からの推定であり、個人の実力 (練習量・レース歴) は
  考慮されません。
- このアプリは医学的・練習上の助言ではありません。