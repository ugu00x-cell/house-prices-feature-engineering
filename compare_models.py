import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# Boston Housing データセット読み込み
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
X = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
y = np.hstack([raw_df.values[::2, -1], raw_df.values[1::2, -1]])

# データ分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=" * 80)
print("複数モデルの性能比較：理論上の上限を探る")
print("=" * 80)
print()

# 各モデルを学習・評価
results = []

# 1. 線形回帰
print("1. 線形回帰を学習中...")
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
y_pred_lr = model_lr.predict(X_test)
r2_lr = r2_score(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
results.append({
    'model': '線形回帰',
    'r2': r2_lr,
    'rmse': rmse_lr,
    'predictions': y_pred_lr
})
print(f"   R² = {r2_lr:.4f}, RMSE = ${rmse_lr*1000:.0f}")

# 2. ランダムフォレスト（浅い）
print("2. ランダムフォレスト（深さ5）を学習中...")
model_rf_shallow = RandomForestRegressor(max_depth=5, n_estimators=100, random_state=42, n_jobs=-1)
model_rf_shallow.fit(X_train, y_train)
y_pred_rf_shallow = model_rf_shallow.predict(X_test)
r2_rf_shallow = r2_score(y_test, y_pred_rf_shallow)
rmse_rf_shallow = np.sqrt(mean_squared_error(y_test, y_pred_rf_shallow))
results.append({
    'model': 'ランダムフォレスト(深さ5)',
    'r2': r2_rf_shallow,
    'rmse': rmse_rf_shallow,
    'predictions': y_pred_rf_shallow
})
print(f"   R² = {r2_rf_shallow:.4f}, RMSE = ${rmse_rf_shallow*1000:.0f}")

# 3. ランダムフォレスト（深い）
print("3. ランダムフォレスト（深さ無制限）を学習中...")
model_rf_deep = RandomForestRegressor(max_depth=None, n_estimators=100, random_state=42, n_jobs=-1)
model_rf_deep.fit(X_train, y_train)
y_pred_rf_deep = model_rf_deep.predict(X_test)
r2_rf_deep = r2_score(y_test, y_pred_rf_deep)
rmse_rf_deep = np.sqrt(mean_squared_error(y_test, y_pred_rf_deep))
results.append({
    'model': 'ランダムフォレスト(深さ無制限)',
    'r2': r2_rf_deep,
    'rmse': rmse_rf_deep,
    'predictions': y_pred_rf_deep
})
print(f"   R² = {r2_rf_deep:.4f}, RMSE = ${rmse_rf_deep*1000:.0f}")

# 4. SVM
print("4. SVM（サポートベクターマシン）を学習中...")
model_svm = SVR(kernel='rbf', C=100, epsilon=0.1)
model_svm.fit(X_train, y_train)
y_pred_svm = model_svm.predict(X_test)
r2_svm = r2_score(y_test, y_pred_svm)
rmse_svm = np.sqrt(mean_squared_error(y_test, y_pred_svm))
results.append({
    'model': 'SVM (RBFカーネル)',
    'r2': r2_svm,
    'rmse': rmse_svm,
    'predictions': y_pred_svm
})
print(f"   R² = {r2_svm:.4f}, RMSE = ${rmse_svm*1000:.0f}")

print()
print("=" * 80)
print("性能比較")
print("=" * 80)
print()

# DataFrame で整理
df_results = pd.DataFrame(results)
print(df_results[['model', 'r2', 'rmse']].to_string(index=False))

print()
print("=" * 80)
print("理論上の上限計算")
print("=" * 80)
print()

# テストデータの統計
y_test_std = np.std(y_test)
y_test_var = np.var(y_test)

print(f"テストデータの標準偏差：${y_test_std*1000:.0f}")
print(f"テストデータの分散：{y_test_var:.4f}")
print()

# ベースライン（何もしない）のMSE
baseline_mse = y_test_var
print(f"ベースライン（平均値予測）のMSE：{baseline_mse:.4f}")
print()

# 各モデルの相対的な改善
print("ベースラインからの改善率：")
for idx, row in df_results.iterrows():
    improvement = (baseline_mse - row['rmse']**2) / baseline_mse * 100
    print(f"  {row['model']:30s}：{improvement:.1f}% 改善")

print()
print("=" * 80)
print("重要：線形回帰 vs 非線形モデルの改善度")
print("=" * 80)
print()

print(f"現在の線形回帰：R² = {r2_lr:.4f}")
print(f"ランダムフォレスト：R² = {r2_rf_deep:.4f}")
print()
print(f"改善幅：{(r2_rf_deep - r2_lr):.4f} （約{(r2_rf_deep - r2_lr)*100:.1f}ポイント）")
print()

if r2_rf_deep - r2_lr < 0.05:
    print("判定：非線形モデルでも大幅な改善がない")
    print("このデータセットではデータノイズが大きく、")
    print("線形モデルすら十分な性能を発揮していることを示唆します")
else:
    print("判定：非線形モデルで大幅な改善がある")
    print("線形回帰は過度に単純すぎるモデルの可能性があります")

print()
print("=" * 80)

# グラフ描画
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左：R²の比較
models = [row['model'] for _, row in df_results.iterrows()]
r2_values = [row['r2'] for _, row in df_results.iterrows()]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
bars = axes[0].barh(models, r2_values, color=colors, alpha=0.7, edgecolor='black')
axes[0].set_xlabel('R²スコア')
axes[0].set_title('モデル性能比較：R²')
axes[0].set_xlim([0, 1])
for bar, value in zip(bars, r2_values):
    axes[0].text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                 f'{value:.4f}', va='center', fontsize=10, fontweight='bold')
axes[0].grid(True, alpha=0.3, axis='x')

# 右：RMSE の比較
rmse_values = [row['rmse'] for _, row in df_results.iterrows()]
bars = axes[1].barh(models, rmse_values, color=colors, alpha=0.7, edgecolor='black')
axes[1].set_xlabel('RMSE')
axes[1].set_title('モデル性能比較：RMSE')
for bar, value in zip(bars, rmse_values):
    axes[1].text(value + 0.1, bar.get_y() + bar.get_height()/2, 
                 f'${value*1000:.0f}', va='center', fontsize=10, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=100)
print("グラフを model_comparison.png に保存しました")
plt.show()

print()
print("=" * 80)
print("最終結論")
print("=" * 80)
print()
best_model = df_results.loc[df_results['r2'].idxmax()]
print(f"テストR²が最高のモデル：{best_model['model']}")
print(f"  R² = {best_model['r2']:.4f}")
print(f"  RMSE = ${best_model['rmse']*1000:.0f}")
print()
print(f"線形回帰との差：{(best_model['r2'] - r2_lr):.4f} ポイント")
