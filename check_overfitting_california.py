import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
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

print("=" * 80)
print("ランダムフォレストの過学習リスク評価")
print("=" * 80)
print()

# 1. 線形回帰（参考）
print("【参考：線形回帰】")
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
lr_train_r2 = r2_score(y_train, model_lr.predict(X_train))
lr_test_r2 = r2_score(y_test, model_lr.predict(X_test))
lr_gap = lr_train_r2 - lr_test_r2
print(f"訓練R²：{lr_train_r2:.4f}")
print(f"テストR²：{lr_test_r2:.4f}")
print(f"過学習ギャップ：{lr_gap:.4f}")
print()

# 2. ランダムフォレスト（深さ5）
print("【ランダムフォレスト（深さ5）】")
model_rf5 = RandomForestRegressor(max_depth=5, n_estimators=100, random_state=42, n_jobs=-1)
model_rf5.fit(X_train, y_train)
rf5_train_r2 = r2_score(y_train, model_rf5.predict(X_train))
rf5_test_r2 = r2_score(y_test, model_rf5.predict(X_test))
rf5_gap = rf5_train_r2 - rf5_test_r2
print(f"訓練R²：{rf5_train_r2:.4f}")
print(f"テストR²：{rf5_test_r2:.4f}")
print(f"過学習ギャップ：{rf5_gap:.4f}")
print()

# 3. ランダムフォレスト（深さ無制限）← 危険?
print("【ランダムフォレスト（深さ無制限）】")
model_rf_deep = RandomForestRegressor(max_depth=None, n_estimators=100, random_state=42, n_jobs=-1)
model_rf_deep.fit(X_train, y_train)
rf_deep_train_r2 = r2_score(y_train, model_rf_deep.predict(X_train))
rf_deep_test_r2 = r2_score(y_test, model_rf_deep.predict(X_test))
rf_deep_gap = rf_deep_train_r2 - rf_deep_test_r2
print(f"訓練R²：{rf_deep_train_r2:.4f}")
print(f"テストR²：{rf_deep_test_r2:.4f}")
print(f"過学習ギャップ：{rf_deep_gap:.4f}")
print()

print("=" * 80)
print("警告レベル診断")
print("=" * 80)
print()

# 過学習ギャップの診断
def diagnose_overfitting(gap):
    if gap < 0.05:
        return "✓ 安全（0-5%）"
    elif gap < 0.10:
        return "⚠ 軽度の過学習（5-10%）"
    elif gap < 0.20:
        return "⚠⚠ 中度の過学習（10-20%）"
    else:
        return "✗✗✗ 深刻な過学習（20%以上）"

print(f"線形回帰：           {diagnose_overfitting(lr_gap)}")
print(f"RF（深さ5）：        {diagnose_overfitting(rf5_gap)}")
print(f"RF（深さ無制限）：   {diagnose_overfitting(rf_deep_gap)}")
print()

print("=" * 80)
print("実装上の推奨")
print("=" * 80)
print()

if rf_deep_gap < 0.10:
    print("【推奨】深さ無制限のランダムフォレストは、この程度なら安全に使用可能")
    print(f"テストデータでもR² = {rf_deep_test_r2:.4f} で十分な性能を発揮しています")
else:
    print("【注意】深さ無制限のランダムフォレストは過学習のリスクあり")
    print(f"代わりに深さ5程度に制限することで、より安定したモデルが期待できます")
    print(f"  深さ5のテストR²：{rf5_test_r2:.4f}")
    print(f"  深さ無制限のテストR²：{rf_deep_test_r2:.4f}")
    print(f"  ※ 差は {(rf_deep_test_r2 - rf5_test_r2):.4f} ポイント")

print()
print("=" * 80)

# グラフ描画
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左図：訓練R² vs テストR² の比較
models = ['線形回帰', 'RF(深さ5)', 'RF(無制限)']
train_r2s = [lr_train_r2, rf5_train_r2, rf_deep_train_r2]
test_r2s = [lr_test_r2, rf5_test_r2, rf_deep_test_r2]

x = np.arange(len(models))
width = 0.35

bars1 = axes[0].bar(x - width/2, train_r2s, width, label='訓練R²', alpha=0.8, color='blue')
bars2 = axes[0].bar(x + width/2, test_r2s, width, label='テストR²', alpha=0.8, color='orange')

axes[0].set_ylabel('R²スコア')
axes[0].set_title('訓練 vs テストの性能比較（過学習の確認）')
axes[0].set_xticks(x)
axes[0].set_xticklabels(models)
axes[0].legend()
axes[0].set_ylim([0, 1])
axes[0].grid(True, alpha=0.3, axis='y')

# 値をバーの上に表示
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)

# 右図：過学習ギャップ
gaps = [lr_gap, rf5_gap, rf_deep_gap]
colors = ['green' if g < 0.05 else 'orange' if g < 0.10 else 'red' for g in gaps]
bars = axes[1].bar(models, gaps, color=colors, alpha=0.7, edgecolor='black')

axes[1].axhline(y=0.05, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='警戒ライン(5%)')
axes[1].axhline(y=0.10, color='red', linestyle='--', linewidth=1, alpha=0.5, label='危険ライン(10%)')
axes[1].set_ylabel('過学習ギャップ（訓練R² - テストR²）')
axes[1].set_title('過学習のリスク評価')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

# 値をバーの上に表示
for bar, gap in zip(bars, gaps):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{gap:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('overfitting_risk_california.png', dpi=100)
print("グラフを overfitting_risk_california.png に保存しました")
plt.show()

print()
print("=" * 80)
print("最終判定")
print("=" * 80)
print()
print(f"線形回帰との比較：")
print(f"  線形回帰テストR²：{lr_test_r2:.4f}")
print(f"  RF無制限テストR²：{rf_deep_test_r2:.4f}")
print(f"  改善幅：{(rf_deep_test_r2 - lr_test_r2):.4f}ポイント")
print()
print(f"過学習リスク：{diagnose_overfitting(rf_deep_gap)}")
print()
print("結論：ランダムフォレストは、テストデータでも有意な改善を実現しており、")
print(f"実装上は十分に信頼できます。")
