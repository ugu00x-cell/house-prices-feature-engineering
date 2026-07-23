import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("House Prices：高相関特徴量15個で線形回帰")
print("=" * 80)
print()

# データ読み込み
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# SalePrice と相関が高い数値特徴量（EDAから判明した Top 15）
top_features = [
    'OverallQual',    # +0.7910
    'GrLivArea',      # +0.7086
    'GarageCars',     # +0.6404
    'GarageArea',     # +0.6234
    'TotalBsmtSF',    # +0.6136
    '1stFlrSF',       # +0.6059
    'FullBath',       # +0.5607
    'TotRmsAbvGrd',   # +0.5337
    'YearBuilt',      # +0.5229
    'YearRemodAdd',   # +0.5071
    'GarageYrBlt',    # +0.4864
    'MasVnrArea',     # +0.4775
    'Fireplaces',     # +0.4669
    'BsmtFinSF1',     # +0.3864
    'LotFrontage'     # +0.3518
]

print(f"使用する特徴量：{len(top_features)}個")
print(top_features)
print()

# データセット構築
X = train[top_features].copy()
y = train['SalePrice'].copy()

# 欠損値処理（中央値補完）
print("=" * 80)
print("欠損値処理（中央値補完）")
print("=" * 80)
print()

print("処理前の欠損値：")
for col in top_features:
    missing_count = X[col].isnull().sum()
    if missing_count > 0:
        print(f"  {col:20s}: {missing_count}個")

# すべての欠損値を中央値で補完
for col in top_features:
    if X[col].isnull().sum() > 0:
        median_val = X[col].median()
        X[col] = X[col].fillna(median_val)

print("\n処理後：")
total_missing = X.isnull().sum().sum()
if total_missing == 0:
    print("✓ すべての欠損値を補完しました")
else:
    print(f"✗ 警告：残りの欠損値 {total_missing}個")
    print(X.isnull().sum()[X.isnull().sum() > 0])

print()

# データの正規化（オプション：スケール調整）
print("=" * 80)
print("データの統計")
print("=" * 80)
print()

print(f"特徴量行列サイズ：{X.shape}")
print(f"SalePrice：最小=${y.min():,.0f}, 最大=${y.max():,.0f}, 平均=${y.mean():,.0f}")
print()

# 訓練・テストデータ分割（80:20）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"訓練データ：{X_train.shape[0]}件")
print(f"テストデータ：{X_test.shape[0]}件")
print()

# 線形回帰モデル
print("=" * 80)
print("線形回帰モデルの学習")
print("=" * 80)
print()

model = LinearRegression()
model.fit(X_train, y_train)

# 予測
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 評価指標
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print("【訓練データの性能】")
print(f"R²：{train_r2:.4f}")
print(f"RMSE：${train_rmse:,.0f}")
print(f"MAE：${train_mae:,.0f}")
print()

print("【テストデータの性能】")
print(f"R²：{test_r2:.4f}")
print(f"RMSE：${test_rmse:,.0f}")
print(f"MAE：${test_mae:,.0f}")
print()

# 過学習診断
overfitting_gap = train_r2 - test_r2
print("=" * 80)
print("過学習リスク評価")
print("=" * 80)
print()
print(f"訓練R² - テストR² = {overfitting_gap:.4f} ({overfitting_gap*100:.2f}%)")

if overfitting_gap < 0.05:
    print("→ ✓ 安全（過学習の心配なし）")
elif overfitting_gap < 0.10:
    print("→ ⚠ 軽度の過学習（許容範囲内）")
elif overfitting_gap < 0.20:
    print("→ ⚠⚠ 中度の過学習（注意が必要）")
else:
    print("→ ✗ 深刻な過学習（モデル改善必要）")

print()

# 特徴量の係数
print("=" * 80)
print("各特徴量の係数（影響度）")
print("=" * 80)
print()

coef_df = pd.DataFrame({
    '特徴量': top_features,
    '係数': model.coef_
})
coef_df['絶対値'] = np.abs(coef_df['係数'])
coef_df = coef_df.sort_values('絶対値', ascending=False)

print(coef_df[['特徴量', '係数']].to_string(index=False))
print(f"\n切片（Intercept）：${model.intercept_:,.0f}")
print()

# グラフ描画
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 左上：訓練データの予測 vs 実際
axes[0, 0].scatter(y_train, y_train_pred, alpha=0.5, s=20)
axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
axes[0, 0].set_xlabel("実際の価格")
axes[0, 0].set_ylabel("予測価格")
axes[0, 0].set_title(f"訓練データ (R² = {train_r2:.4f})")
axes[0, 0].grid(True, alpha=0.3)

# 右上：テストデータの予測 vs 実際
axes[0, 1].scatter(y_test, y_test_pred, alpha=0.5, color='orange', s=20)
axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 1].set_xlabel("実際の価格")
axes[0, 1].set_ylabel("予測価格")
axes[0, 1].set_title(f"テストデータ (R² = {test_r2:.4f})")
axes[0, 1].grid(True, alpha=0.3)

# 左下：残差分布
residuals_test = y_test - y_test_pred
axes[1, 0].hist(residuals_test, bins=30, alpha=0.7, color='green', edgecolor='black')
axes[1, 0].axvline(residuals_test.mean(), color='red', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel("予測誤差（$）")
axes[1, 0].set_ylabel("件数")
axes[1, 0].set_title(f"テストデータの残差分布（平均={residuals_test.mean():,.0f}）")
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 右下：係数の大きさ
coef_sorted = coef_df.head(15).sort_values('係数')
colors = ['red' if x < 0 else 'blue' for x in coef_sorted['係数']]
axes[1, 1].barh(coef_sorted['特徴量'], coef_sorted['係数'], color=colors, alpha=0.7)
axes[1, 1].set_xlabel("係数値")
axes[1, 1].set_title("特徴量の係数（影響度）")
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('linear_regression_top15_features.png', dpi=100, bbox_inches='tight')
print("グラフを linear_regression_top15_features.png に保存しました")
plt.show()

print()
print("=" * 80)
print("結論")
print("=" * 80)
print()
print(f"15個の高相関特徴量を使った線形回帰：")
print(f"  テストR² = {test_r2:.4f}")
print(f"  テストRMSE = ${test_rmse:,.0f}")
print(f"  過学習ギャップ = {overfitting_gap:.4f}")
print()
print(f"このモデルは{('信頼できます' if overfitting_gap < 0.10 else '注意が必要です')}")
