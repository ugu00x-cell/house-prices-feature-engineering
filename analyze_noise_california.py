import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# California Housing データセット読み込み
print("California Housing データセットを読み込み中...")
housing = fetch_california_housing()
X = housing.data
y = housing.target

# データ分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=" * 70)
print("データ内在的ノイズの分析")
print("=" * 70)
print()

# 1. 最も単純なベースライン：平均値を予測する
baseline_pred = np.full_like(y_test, y_train.mean())
baseline_r2 = r2_score(y_test, baseline_pred)
baseline_mse = mean_squared_error(y_test, baseline_pred)

print("【ベースライン：訓練データの平均値を常に予測する場合】")
print(f"テストR²: {baseline_r2:.4f}")
print(f"テストMSE: {baseline_mse:.4f}")
print(f"解釈：何もしなければR²は {baseline_r2:.4f}")
print()

# 2. 現在のモデル
model = LinearRegression()
model.fit(X_train, y_train)
y_test_pred = model.predict(X_test)
current_r2 = r2_score(y_test, y_test_pred)
current_mse = mean_squared_error(y_test, y_test_pred)

print("【現在のモデル：線形回帰（全特徴量8個）】")
print(f"テストR²: {current_r2:.4f}")
print(f"テストMSE: {current_mse:.4f}")
print()

# 3. R²の相対的な改善度
improvement = (current_r2 - baseline_r2) / (1 - baseline_r2)
print(f"【性能の相対的改善度】")
print(f"ベースライン (R²=0.00) から現在のモデルへの改善：")
print(f"  R² が {baseline_r2:.4f} から {current_r2:.4f} に改善")
print(f"  相対改善率：{improvement*100:.1f}%")
print()

# 4. データのばらつきを定量化
y_test_variance = np.var(y_test)
y_test_std = np.std(y_test)
rmse = np.sqrt(current_mse)

print(f"【テストデータの統計量】")
print(f"平均価格：${y_test.mean()*100000:.0f}")
print(f"標準偏差：${y_test_std*100000:.0f}")
print(f"最小値：${y_test.min()*100000:.0f}")
print(f"最大値：${y_test.max()*100000:.0f}")
print()

print(f"【モデルの誤差との比較】")
print(f"RMSE（モデルの予測誤差）：${rmse*100000:.0f}")
print(f"データ標準偏差：${y_test_std*100000:.0f}")
print(f"誤差 / 標準偏差 = {rmse / y_test_std:.2f}")
print(f"  → モデルの誤差は、データのばらつきの {(rmse/y_test_std)*100:.1f}%")
print()

# 5. 予測誤差の分布
residuals = y_test - y_test_pred
print(f"【予測誤差（残差）の統計】")
print(f"平均誤差（バイアス）：{residuals.mean():.4f}")
print(f"標準偏差：{residuals.std():.4f}")
print(f"最大絶対誤差：{np.abs(residuals).max():.4f}")
print(f"  → 最悪ケースでも${np.abs(residuals).max()*100000:.0f}のズレ")
print()

# グラフ描画
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 左上：データの分布
axes[0, 0].hist(y_test, bins=30, alpha=0.7, color='blue', edgecolor='black')
axes[0, 0].axvline(y_test.mean(), color='red', linestyle='--', linewidth=2, label='平均')
axes[0, 0].axvline(y_test.mean() + y_test_std, color='orange', linestyle='--', linewidth=1, label='±1σ')
axes[0, 0].axvline(y_test.mean() - y_test_std, color='orange', linestyle='--', linewidth=1)
axes[0, 0].set_xlabel('住宅価格（10万ドル単位）')
axes[0, 0].set_ylabel('件数')
axes[0, 0].set_title('テストデータの価格分布')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 右上：R²の比較
models = ['ベースライン\n(平均値予測)', '現在のモデル\n(線形回帰)']
r2_scores = [baseline_r2, current_r2]
colors = ['gray', 'blue']
bars = axes[0, 1].bar(models, r2_scores, color=colors, alpha=0.7, edgecolor='black')
axes[0, 1].set_ylabel('R²スコア')
axes[0, 1].set_title('モデル性能の比較')
axes[0, 1].set_ylim([0, 1])
for bar, score in zip(bars, r2_scores):
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{score:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 左下：予測 vs 実際
axes[1, 0].scatter(y_test, y_test_pred, alpha=0.6, s=20)
axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 0].set_xlabel("実際の価格（10万ドル単位）")
axes[1, 0].set_ylabel("予測価格（10万ドル単位）")
axes[1, 0].set_title(f'予測の精度（RMSE = ${rmse*100000:.0f}）')
axes[1, 0].grid(True, alpha=0.3)

# 右下：残差分布
axes[1, 1].hist(residuals, bins=30, alpha=0.7, color='green', edgecolor='black')
axes[1, 1].axvline(residuals.mean(), color='red', linestyle='--', linewidth=2, label='平均')
axes[1, 1].axvline(residuals.mean() + residuals.std(), color='orange', linestyle='--', linewidth=1, label='±1σ')
axes[1, 1].axvline(residuals.mean() - residuals.std(), color='orange', linestyle='--', linewidth=1)
axes[1, 1].set_xlabel('予測誤差（実際 - 予測）')
axes[1, 1].set_ylabel('件数')
axes[1, 1].set_title('予測誤差の分布')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('data_noise_analysis_california.png', dpi=100)
print("グラフを data_noise_analysis_california.png に保存しました")
plt.show()

print()
print("=" * 70)
print("結論")
print("=" * 70)
print()
print(f"このモデルの「R² = {current_r2:.4f}」は")
print(f"「ランダムに予測した場合（R² = {baseline_r2:.4f}）」と比べて")
print(f"{improvement*100:.1f}%改善しています。")
print()
print("予測誤差（${:.0f}）はデータのばらつき（${:.0f}）の".format(rmse*100000, y_test_std*100000))
print("{:.1f}%程度に抑えられています。".format((rmse/y_test_std)*100))
