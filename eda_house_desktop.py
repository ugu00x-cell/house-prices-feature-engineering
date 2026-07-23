import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("Kaggle House Prices：探索的データ分析（EDA）")
print("=" * 80)
print()

# データ読み込み（ローカルパス）
train_path = 'train.csv'
test_path = 'test.csv'

print(f"train.csv を読み込み中: {train_path}")
print(f"test.csv を読み込み中: {test_path}")
print()

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("【訓練データの基本統計】")
print(f"サンプル数：{train.shape[0]}")
print(f"特徴量数：{train.shape[1] - 2}（Id と SalePrice を除く）")
print()

print("【目的変数 SalePrice の統計】")
print(f"平均：${train['SalePrice'].mean():,.0f}")
print(f"中央値：${train['SalePrice'].median():,.0f}")
print(f"標準偏差：${train['SalePrice'].std():,.0f}")
print(f"最小値：${train['SalePrice'].min():,.0f}")
print(f"最大値：${train['SalePrice'].max():,.0f}")
print()

print("=" * 80)
print("特徴量の型と欠損値分析")
print("=" * 80)
print()

# 特徴量の型分類
numerical_cols = train.select_dtypes(include=[np.number]).columns.tolist()
numerical_cols.remove('Id')
if 'SalePrice' in numerical_cols:
    numerical_cols.remove('SalePrice')

categorical_cols = train.select_dtypes(include=['object']).columns.tolist()

print(f"数値特徴量：{len(numerical_cols)}個")
print(f"カテゴリカル特徴量：{len(categorical_cols)}個")
print()

# 欠損値分析
print("=" * 80)
print("欠損値の多い特徴量（訓練データ）")
print("=" * 80)
print()

missing_data = train.isnull().sum()
missing_data = missing_data[missing_data > 0].sort_values(ascending=False)

if len(missing_data) > 0:
    print(f"欠損値がある特徴量：{len(missing_data)}個\n")
    for col, count in missing_data.items():
        pct = (count / len(train)) * 100
        print(f"{col:20s}: {count:4d} ({pct:5.1f}%)")
else:
    print("欠損値なし")

print()
print("=" * 80)
print("数値特徴量の統計サマリー")
print("=" * 80)
print()

# 数値特徴量の統計（短縮版）
numerical_data = train[numerical_cols]
print(f"数値特徴量数：{len(numerical_cols)}")
print(f"データ型：{numerical_data.dtypes.value_counts().to_dict()}")
print()

for col in numerical_cols[:10]:  # 最初の10個だけ表示
    print(f"{col:20s}: 平均={train[col].mean():10.2f}, 標準偏差={train[col].std():10.2f}, 欠損={train[col].isnull().sum()}")

if len(numerical_cols) > 10:
    print(f"（他 {len(numerical_cols)-10}個の数値特徴量）")

print()
print("=" * 80)
print("カテゴリカル特徴量（ユニーク値数）")
print("=" * 80)
print()

cat_nunique = [(col, train[col].nunique(), train[col].isnull().sum()) for col in categorical_cols]
cat_nunique.sort(key=lambda x: x[1], reverse=True)

for col, nunique, missing in cat_nunique[:10]:
    print(f"{col:20s}: {nunique:3d}個 (欠損:{missing})")

if len(categorical_cols) > 10:
    print(f"（他 {len(categorical_cols)-10}個のカテゴリカル特徴量）")

print()
print("=" * 80)
print("SalePrice との相関が高い数値特徴量（Top 15）")
print("=" * 80)
print()

correlation_with_price = train[numerical_cols + ['SalePrice']].corr()['SalePrice'].drop('SalePrice').sort_values(ascending=False)

for i, (col, corr) in enumerate(correlation_with_price.head(15).items(), 1):
    print(f"{i:2d}. {col:20s}: {corr:+.4f}")

print()
print("=" * 80)
print("データセットの概要")
print("=" * 80)
print()

print(f"訓練データサンプル数：{len(train):,}")
print(f"テストデータサンプル数：{len(test):,}")
print(f"訓練:テスト比率 = {len(train)/(len(train)+len(test))*100:.1f}% : {len(test)/(len(train)+len(test))*100:.1f}%")
print()
print(f"総特徴量数：{len(numerical_cols) + len(categorical_cols)}")
print(f"  - 数値特徴量：{len(numerical_cols)}")
print(f"  - カテゴリカル特徴量：{len(categorical_cols)}")
print()

print("=" * 80)
print("次のステップ")
print("=" * 80)
print("1. 欠損値処理")
print("2. カテゴリカル変数のエンコーディング")
print("3. ベースライン測定（簡単なモデル）")
print("4. ノイズ分析")
print("5. モデル比較")
