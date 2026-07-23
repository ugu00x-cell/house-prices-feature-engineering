import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# California Housing データセットの読み込み
print("California Housing データセットを読み込み中...")
housing = fetch_california_housing()
X = housing.data
y = housing.target

# データ仕様
print("=" * 70)
print("California Housing Dataset")
print("=" * 70)
print(f"サンプル数: {X.shape[0]}")
print(f"特徴量数: {X.shape[1]}")
print(f"特徴量名: {housing.feature_names}")
print(f"予測対象: 住宅価格中央値（10万ドル単位）")
print(f"  最小値: ${y.min()*100000:.0f}")
print(f"  最大値: ${y.max()*100000:.0f}")
print(f"  平均値: ${y.mean()*100000:.0f}")
print()

# 訓練データ・テストデータに分割（8:2）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"訓練データ: {X_train.shape[0]}件")
print(f"テストデータ: {X_test.shape[0]}件")
print()

# 線形回帰モデルの学習
model = LinearRegression()
model.fit(X_train, y_train)

# 予測
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# 評価指標の計算
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

print("=" * 70)
print("モデルの性能")
print("=" * 70)
print(f"訓練データ MSE:  {train_mse:.4f} (RMSE: ${np.sqrt(train_mse)*100000:.0f})")
print(f"テストデータ MSE: {test_mse:.4f} (RMSE: ${np.sqrt(test_mse)*100000:.0f})")
print()
print(f"訓練データ R²:   {train_r2:.4f}")
print(f"テストデータ R²:  {test_r2:.4f}")
print()
print(f"訓練データ MAE:  {train_mae:.4f} (10万ドル単位)")
print(f"テストデータ MAE: {test_mae:.4f} (10万ドル単位)")
print()

# モデルの係数（各特徴量の重要度）
print("=" * 70)
print("各特徴量の係数（影響度）")
print("=" * 70)
feature_names = housing.feature_names
for name, coef in sorted(zip(feature_names, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"{name:15s}: {coef:10.4f}")
print(f"{'切片':15s}: {model.intercept_:10.4f}")
print()

# 予測結果の可視化
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 訓練データの予測 vs 実際
axes[0].scatter(y_train, y_train_pred, alpha=0.5, label="訓練データ", s=20)
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2, label="完全予測ライン")
axes[0].set_xlabel("実際の価格（10万ドル単位）")
axes[0].set_ylabel("予測価格（10万ドル単位）")
axes[0].set_title(f"訓練データ (R² = {train_r2:.3f})")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# テストデータの予測 vs 実際
axes[1].scatter(y_test, y_test_pred, alpha=0.5, color="orange", label="テストデータ", s=20)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label="完全予測ライン")
axes[1].set_xlabel("実際の価格（10万ドル単位）")
axes[1].set_ylabel("予測価格（10万ドル単位）")
axes[1].set_title(f"テストデータ (R² = {test_r2:.3f})")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('linear_regression_california.png', dpi=100)
print("グラフを linear_regression_california.png に保存しました")
plt.show()

# 予測誤差の分析
residuals_test = y_test - y_test_pred
print("=" * 70)
print("テストデータの予測誤差（残差）分析")
print("=" * 70)
print(f"平均誤差（バイアス）: {residuals_test.mean():.4f}")
print(f"標準偏差: {residuals_test.std():.4f}")
print(f"最大誤差: {np.abs(residuals_test).max():.4f}")
print()
