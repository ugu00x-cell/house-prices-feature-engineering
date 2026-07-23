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

# XGBoostのインポート
try:
    from xgboost import XGBRegressor
    xgboost_available = True
except ImportError:
    print("XGBoostがインストールされていません")
    print("インストール：pip install xgboost")
    xgboost_available = False

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("House Prices：複数モデルの総合比較")
print("=" * 80)
print()

if not xgboost_available:
    print("XGBoostのインストールが必要です。")
    print("コマンドプロンプトで以下を実行してください：")
    print("  pip install xgboost")
    print()
    exit()

# データ読み込み
train = pd.read_csv('train.csv')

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

print(f"データセット：")
print(f"  特徴量：{len(top_features)}個")
print(f"  訓練データ：{X_train.shape[0]}件")
print(f"  テストデータ：{X_test.shape[0]}件")
print()

# ========== モデル1：線形回帰 ==========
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
lr_test_mae = mean_absolute_error(y_test, y_test_pred_lr)
lr_gap = lr_train_r2 - lr_test_r2

print(f"訓練R²：{lr_train_r2:.4f}")
print(f"テストR²：{lr_test_r2:.4f}")
print(f"テストRMSE：${lr_test_rmse:,.0f}")
print(f"テストMAE：${lr_test_mae:,.0f}")
print(f"過学習ギャップ：{lr_gap:.4f}")
print()

# ========== モデル2：ランダムフォレスト（深さ10） ==========
print("=" * 80)
print("2. ランダムフォレスト（深さ10）")
print("=" * 80)
print()

model_rf = RandomForestRegressor(
    max_depth=10,
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model_rf.fit(X_train, y_train)

y_train_pred_rf = model_rf.predict(X_train)
y_test_pred_rf = model_rf.predict(X_test)

rf_train_r2 = r2_score(y_train, y_train_pred_rf)
rf_test_r2 = r2_score(y_test, y_test_pred_rf)
rf_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
rf_test_mae = mean_absolute_error(y_test, y_test_pred_rf)
rf_gap = rf_train_r2 - rf_test_r2

print(f"訓練R²：{rf_train_r2:.4f}")
print(f"テストR²：{rf_test_r2:.4f}")
print(f"テストRMSE：${rf_test_rmse:,.0f}")
print(f"テストMAE：${rf_test_mae:,.0f}")
print(f"過学習ギャップ：{rf_gap:.4f}")
print()

# ========== モデル3：XGBoost ==========
print("=" * 80)
print("3. XGBoost")
print("=" * 80)
print()

model_xgb = XGBRegressor(
    max_depth=6,
    learning_rate=0.1,
    n_estimators=100,
    random_state=42,
    verbosity=0,
    n_jobs=-1
)
model_xgb.fit(X_train, y_train)

y_train_pred_xgb = model_xgb.predict(X_train)
y_test_pred_xgb = model_xgb.predict(X_test)

xgb_train_r2 = r2_score(y_train, y_train_pred_xgb)
xgb_test_r2 = r2_score(y_test, y_test_pred_xgb)
xgb_test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_xgb))
xgb_test_mae = mean_absolute_error(y_test, y_test_pred_xgb)
xgb_gap = xgb_train_r2 - xgb_test_r2

print(f"訓練R²：{xgb_train_r2:.4f}")
print(f"テストR²：{xgb_test_r2:.4f}")
print(f"テストRMSE：${xgb_test_rmse:,.0f}")
print(f"テストMAE：${xgb_test_mae:,.0f}")
print(f"過学習ギャップ：{xgb_gap:.4f}")
print()

# ========== 比較 ==========
print("=" * 80)
print("モデル性能比較")
print("=" * 80)
print()

comparison = pd.DataFrame({
    'モデル': ['線形回帰', 'ランダムフォレスト', 'XGBoost'],
    '訓練R²': [lr_train_r2, rf_train_r2, xgb_train_r2],
    'テストR²': [lr_test_r2, rf_test_r2, xgb_test_r2],
    'テストRMSE': [lr_test_rmse, rf_test_rmse, xgb_test_rmse],
    'テストMAE': [lr_test_mae, rf_test_mae, xgb_test_mae],
    '過学習ギャップ': [lr_gap, rf_gap, xgb_gap]
})

print(comparison.to_string(index=False))
print()

# ========== 改善度分析 ==========
print("=" * 80)
print("改善度分析")
print("=" * 80)
print()

baseline_r2 = lr_test_r2
print(f"基準（線形回帰）：テストR² = {baseline_r2:.4f}")
print()

print(f"ランダムフォレスト：")
print(f"  改善幅 = {(rf_test_r2 - baseline_r2):.4f}ポイント ({(rf_test_r2 - baseline_r2)*100:.2f}%)")
print(f"  RMSE削減 = ${(lr_test_rmse - rf_test_rmse):,.0f}")
print()

print(f"XGBoost：")
print(f"  改善幅 = {(xgb_test_r2 - baseline_r2):.4f}ポイント ({(xgb_test_r2 - baseline_r2)*100:.2f}%)")
print(f"  RMSE削減 = ${(lr_test_rmse - xgb_test_rmse):,.0f}")
print()

# ========== 安全性評価 ==========
print("=" * 80)
print("安全性評価（過学習リスク）")
print("=" * 80)
print()

def risk_level(gap):
    if gap < 0.05:
        return "✓ 安全"
    elif gap < 0.10:
        return "⚠ 軽微"
    elif gap < 0.15:
        return "⚠⚠ 中程度"
    else:
        return "✗ 危険"

print(f"線形回帰：{risk_level(lr_gap)}（ギャップ={lr_gap:.4f}）")
print(f"ランダムフォレスト：{risk_level(rf_gap)}（ギャップ={rf_gap:.4f}）")
print(f"XGBoost：{risk_level(xgb_gap)}（ギャップ={xgb_gap:.4f}）")
print()

# グラフ描画
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 上段：左 - テストR²比較
models = ['線形回帰', 'ランダムフォレスト', 'XGBoost']
test_r2s = [lr_test_r2, rf_test_r2, xgb_test_r2]
colors = ['blue', 'orange', 'green']
bars = axes[0, 0].bar(models, test_r2s, color=colors, alpha=0.7, edgecolor='black', width=0.6)
axes[0, 0].set_ylabel('テストR²')
axes[0, 0].set_title('テストR² 比較（高いほど良い）')
axes[0, 0].set_ylim([0, 1])
for bar, r2 in zip(bars, test_r2s):
    height = bar.get_height()
    axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{r2:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 上段：中央 - テストRMSE比較
test_rmses = [lr_test_rmse, rf_test_rmse, xgb_test_rmse]
bars = axes[0, 1].bar(models, test_rmses, color=colors, alpha=0.7, edgecolor='black', width=0.6)
axes[0, 1].set_ylabel('テストRMSE（$）')
axes[0, 1].set_title('テストRMSE 比較（低いほど良い）')
for bar, rmse in zip(bars, test_rmses):
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                   f'${height:,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 上段：右 - 過学習ギャップ比較
gaps = [lr_gap, rf_gap, xgb_gap]
bar_colors = ['green' if g < 0.05 else 'orange' if g < 0.10 else 'red' for g in gaps]
bars = axes[0, 2].bar(models, gaps, color=bar_colors, alpha=0.7, edgecolor='black', width=0.6)
axes[0, 2].axhline(y=0.05, color='orange', linestyle='--', linewidth=1, alpha=0.5)
axes[0, 2].axhline(y=0.10, color='red', linestyle='--', linewidth=1, alpha=0.5)
axes[0, 2].set_ylabel('過学習ギャップ')
axes[0, 2].set_title('過学習リスク（低いほど良い）')
for bar, gap in zip(bars, gaps):
    height = bar.get_height()
    axes[0, 2].text(bar.get_x() + bar.get_width()/2., height,
                   f'{gap:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0, 2].grid(True, alpha=0.3, axis='y')

# 下段：左 - 訓練 vs テスト（全モデル比較）
x = np.arange(len(models))
width = 0.35
train_r2s = [lr_train_r2, rf_train_r2, xgb_train_r2]
axes[1, 0].bar(x - width/2, train_r2s, width, label='訓練R²', alpha=0.8, color='skyblue')
axes[1, 0].bar(x + width/2, test_r2s, width, label='テストR²', alpha=0.8, color='salmon')
axes[1, 0].set_ylabel('R²')
axes[1, 0].set_title('訓練 vs テスト（過学習の可視化）')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(models)
axes[1, 0].legend()
axes[1, 0].set_ylim([0, 1])
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 下段：中央 - XGBoost の予測精度
axes[1, 1].scatter(y_test, y_test_pred_xgb, alpha=0.6, s=30, color='green')
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 1].set_xlabel('実際の価格')
axes[1, 1].set_ylabel('予測価格')
axes[1, 1].set_title(f'XGBoost 予測精度（R²={xgb_test_r2:.4f}）')
axes[1, 1].grid(True, alpha=0.3)

# 下段：右 - 改善幅の可視化
improvements = [0, rf_test_r2 - lr_test_r2, xgb_test_r2 - lr_test_r2]
model_names = ['基準\n(線形回帰)', 'ランダムフォレスト', 'XGBoost']
bars = axes[1, 2].bar(model_names, [lr_test_r2] + improvements[1:], 
                       color=colors, alpha=0.7, edgecolor='black', width=0.6)
axes[1, 2].set_ylabel('テストR²')
axes[1, 2].set_title('改善度の可視化')
for i, (bar, imp) in enumerate(zip(bars, [lr_test_r2] + improvements[1:])):
    height = bar.get_height()
    if i == 0:
        label = f'{height:.4f}\n(基準)'
    else:
        label = f'{height:.4f}\n(+{improvements[i]:.4f})'
    axes[1, 2].text(bar.get_x() + bar.get_width()/2., height,
                   label, ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[1, 2].set_ylim([0.75, 0.95])
axes[1, 2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('model_comparison_lr_rf_xgb.png', dpi=100, bbox_inches='tight')
print("グラフを model_comparison_lr_rf_xgb.png に保存しました")
plt.show()

print()
print("=" * 80)
print("最終推奨")
print("=" * 80)
print()

best_model = comparison.loc[comparison['テストR²'].idxmax()]
print(f"最高性能モデル：{best_model['モデル']}")
print(f"  テストR² = {best_model['テストR²']:.4f}")
print(f"  テストRMSE = ${best_model['テストRMSE']:,.0f}")
print(f"  過学習ギャップ = {best_model['過学習ギャップ']:.4f}")
print()

if best_model['過学習ギャップ'] < 0.10:
    print(f"✓ {best_model['モデル']}は本番投入に適切です")
elif best_model['過学習ギャップ'] < 0.15:
    print(f"⚠ {best_model['モデル']}はわずかな注意が必要ですが、実用的です")
else:
    print(f"✗ {best_model['モデル']}は過学習リスクが高いです")
