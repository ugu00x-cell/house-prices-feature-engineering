import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("House Prices：線形回帰 vs ランダムフォレスト比較")
print("=" * 80)
print()

# データ読み込み
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 高相関5個の特徴量
top_features = [
    'OverallQual',
    'GrLivArea',
    'GarageCars',
    'GarageArea',
    'TotalBsmtSF',
]

# データセット構築
X = train[top_features].copy()
y = train['SalePrice'].copy()

# 欠損値処理
for col in top_features:
    if X[col].isnull().sum() > 0:
        X[col] = X[col].fillna(X[col].median())

# 訓練・テストデータ分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"特徴量：{len(top_features)}個")
print(f"訓練データ：{X_train.shape[0]}件")
print(f"テストデータ：{X_test.shape[0]}件")
print()

# ========== 線形回帰 ==========
print("=" * 80)
print("1. 線形回帰")
print("=" * 80)
print()

model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

y_train_pred_lr = model_lr.predict(X_train)
y_test_pred_lr = model_lr.predict(X_test)

lr_train_r2 = r2_score(y_train, y_train_pred_lr)
lr_test_r2 = r2_score(y_test, y_test_pred_lr)
lr_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))
lr_gap = lr_train_r2 - lr_test_r2

print(f"訓練R²：{lr_train_r2:.4f}")
print(f"テストR²：{lr_test_r2:.4f}")
print(f"テストRMSE：${lr_test_rmse:,.0f}")
print(f"過学習ギャップ：{lr_gap:.4f}")
print()

# ========== ランダムフォレスト（深さ10） ==========
print("=" * 80)
print("2. ランダムフォレスト（深さ10）")
print("=" * 80)
print()

model_rf10 = RandomForestRegressor(
    max_depth=10,
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model_rf10.fit(X_train, y_train)

y_train_pred_rf10 = model_rf10.predict(X_train)
y_test_pred_rf10 = model_rf10.predict(X_test)

rf10_train_r2 = r2_score(y_train, y_train_pred_rf10)
rf10_test_r2 = r2_score(y_test, y_test_pred_rf10)
rf10_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_rf10))
rf10_gap = rf10_train_r2 - rf10_test_r2

print(f"訓練R²：{rf10_train_r2:.4f}")
print(f"テストR²：{rf10_test_r2:.4f}")
print(f"テストRMSE：${rf10_test_rmse:,.0f}")
print(f"過学習ギャップ：{rf10_gap:.4f}")
print()

# ========== ランダムフォレスト（深さ無制限） ==========
print("=" * 80)
print("3. ランダムフォレスト（深さ無制限）")
print("=" * 80)
print()

model_rf_deep = RandomForestRegressor(
    max_depth=None,
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model_rf_deep.fit(X_train, y_train)

y_train_pred_rf_deep = model_rf_deep.predict(X_train)
y_test_pred_rf_deep = model_rf_deep.predict(X_test)

rf_deep_train_r2 = r2_score(y_train, y_train_pred_rf_deep)
rf_deep_test_r2 = r2_score(y_test, y_test_pred_rf_deep)
rf_deep_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_rf_deep))
rf_deep_gap = rf_deep_train_r2 - rf_deep_test_r2

print(f"訓練R²：{rf_deep_train_r2:.4f}")
print(f"テストR²：{rf_deep_test_r2:.4f}")
print(f"テストRMSE：${rf_deep_test_rmse:,.0f}")
print(f"過学習ギャップ：{rf_deep_gap:.4f}")
print()

# ========== 比較 ==========
print("=" * 80)
print("モデル性能比較")
print("=" * 80)
print()

comparison = pd.DataFrame({
    'モデル': ['線形回帰', 'RF(深さ10)', 'RF(無制限)'],
    '訓練R²': [lr_train_r2, rf10_train_r2, rf_deep_train_r2],
    'テストR²': [lr_test_r2, rf10_test_r2, rf_deep_test_r2],
    'テストRMSE': [lr_test_rmse, rf10_test_rmse, rf_deep_test_rmse],
    '過学習ギャップ': [lr_gap, rf10_gap, rf_deep_gap]
})

print(comparison.to_string(index=False))
print()

# 改善度の計算
print("=" * 80)
print("非線形モデルによる改善度")
print("=" * 80)
print()

improvement_rf10 = rf10_test_r2 - lr_test_r2
improvement_rf_deep = rf_deep_test_r2 - lr_test_r2

print(f"RF(深さ10)の改善：{improvement_rf10:.4f}ポイント ({improvement_rf10*100:.2f}%)")
print(f"RF(無制限)の改善：{improvement_rf_deep:.4f}ポイント ({improvement_rf_deep*100:.2f}%)")
print()

if improvement_rf_deep > 0.05:
    print("→ 非線形モデルで大幅改善：線形モデルは不十分")
elif improvement_rf_deep > 0.02:
    print("→ 非線形モデルで軽微な改善：線形モデルでほぼ十分")
else:
    print("→ ほぼ改善なし：線形モデルが最適")

print()

# 特徴量の重要度（ランダムフォレスト）
print("=" * 80)
print("特徴量の重要度（ランダムフォレスト）")
print("=" * 80)
print()

importances = model_rf_deep.feature_importances_
importance_df = pd.DataFrame({
    '特徴量': top_features,
    '重要度': importances
}).sort_values('重要度', ascending=False)

for idx, row in importance_df.iterrows():
    bar_len = int(row['重要度'] * 50)
    bar = '█' * bar_len
    print(f"{row['特徴量']:15s}: {bar} {row['重要度']:.4f}")

print()

# グラフ描画
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 左上：モデル性能比較（テストR²）
models = ['線形回帰', 'RF(深さ10)', 'RF(無制限)']
test_r2s = [lr_test_r2, rf10_test_r2, rf_deep_test_r2]
colors = ['blue', 'orange', 'green']
bars = axes[0, 0].bar(models, test_r2s, color=colors, alpha=0.7, edgecolor='black')
axes[0, 0].set_ylabel('テストR²')
axes[0, 0].set_title('モデル性能比較（テストR²）')
axes[0, 0].set_ylim([0, 1])
for bar, r2 in zip(bars, test_r2s):
    height = bar.get_height()
    axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{r2:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 右上：訓練 vs テストR²（過学習診断）
x = np.arange(len(models))
width = 0.35
bars1 = axes[0, 1].bar(x - width/2, [lr_train_r2, rf10_train_r2, rf_deep_train_r2],
                        width, label='訓練R²', alpha=0.8, color='skyblue')
bars2 = axes[0, 1].bar(x + width/2, test_r2s, width, label='テストR²', alpha=0.8, color='salmon')
axes[0, 1].set_ylabel('R²')
axes[0, 1].set_title('訓練 vs テスト（過学習評価）')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(models)
axes[0, 1].legend()
axes[0, 1].set_ylim([0, 1])
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 左下：最高性能モデルの予測 vs 実際
best_pred = y_test_pred_rf_deep
best_r2 = rf_deep_test_r2
axes[1, 0].scatter(y_test, best_pred, alpha=0.6, s=30, color='green')
axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 0].set_xlabel("実際の価格")
axes[1, 0].set_ylabel("予測価格")
axes[1, 0].set_title(f"最高性能モデル（ランダムフォレスト無制限）R² = {best_r2:.4f}")
axes[1, 0].grid(True, alpha=0.3)

# 右下：特徴量の重要度
axes[1, 1].barh(importance_df['特徴量'], importance_df['重要度'], color='teal', alpha=0.7)
axes[1, 1].set_xlabel('重要度')
axes[1, 1].set_title('特徴量の重要度（ランダムフォレスト）')
axes[1, 1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('model_comparison_lr_vs_rf.png', dpi=100, bbox_inches='tight')
print("グラフを model_comparison_lr_vs_rf.png に保存しました")
plt.show()

print()
print("=" * 80)
print("最終結論")
print("=" * 80)
print()

best_model = comparison.loc[comparison['テストR²'].idxmax()]
print(f"最高性能モデル：{best_model['モデル']}")
print(f"  テストR²：{best_model['テストR²']:.4f}")
print(f"  テストRMSE：${best_model['テストRMSE']:,.0f}")
print(f"  過学習ギャップ：{best_model['過学習ギャップ']:.4f}")
print()

if best_model['過学習ギャップ'] < 0.10:
    print(f"✓ {best_model['モデル']}は実装に適切です")
else:
    print(f"⚠ {best_model['モデル']}は過学習リスクがあります")
