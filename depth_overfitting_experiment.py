import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hirabino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("ランダムフォレストの深さと過学習ギャップの関係")
print("=" * 80)
print()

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

print(f"実験設定：")
print(f"  特徴量数：{len(top_features)}")
print(f"  訓練データ：{X_train.shape[0]}件")
print(f"  テストデータ：{X_test.shape[0]}件")
print()

# 深さを1から20まで変えて実験
depths = list(range(1, 21)) + [None]  # None = 無制限
results = []

print("=" * 80)
print("各深さでの性能計測")
print("=" * 80)
print()

for depth in depths:
    model = RandomForestRegressor(
        max_depth=depth,
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # 訓練・テストデータでの予測
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # R²スコア
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # RMSE
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # 過学習ギャップ
    overfitting_gap = train_r2 - test_r2
    
    depth_label = f"無制限" if depth is None else f"{depth}"
    
    results.append({
        'depth': depth if depth is not None else 999,  # ソート用
        'depth_label': depth_label,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'overfitting_gap': overfitting_gap,
        'test_rmse': test_rmse
    })
    
    print(f"深さ {depth_label:3s}：訓練R²={train_r2:.4f}, テストR²={test_r2:.4f}, "
          f"ギャップ={overfitting_gap:.4f}, RMSE=${test_rmse:,.0f}")

print()

# 結果をDataFrameに
df_results = pd.DataFrame(results)

print("=" * 80)
print("最適な深さの判定")
print("=" * 80)
print()

# テストR²が最高のモデル
best_test_idx = df_results['test_r2'].idxmax()
best_test_model = df_results.iloc[best_test_idx]
print(f"テストR²が最高：深さ {best_test_model['depth_label']}")
print(f"  テストR² = {best_test_model['test_r2']:.4f}")
print()

# 過学習ギャップが最小のモデル
best_gap_idx = df_results['overfitting_gap'].idxmin()
best_gap_model = df_results.iloc[best_gap_idx]
print(f"過学習ギャップが最小（最も安全）：深さ {best_gap_model['depth_label']}")
print(f"  過学習ギャップ = {best_gap_model['overfitting_gap']:.4f}")
print(f"  テストR² = {best_gap_model['test_r2']:.4f}")
print()

# 推奨
print("=" * 80)
print("推奨モデル")
print("=" * 80)
print()

# 過学習ギャップが0.05以下で、テストR²が高いモデルを探す
safe_models = df_results[df_results['overfitting_gap'] <= 0.05]
if len(safe_models) > 0:
    recommended_idx = safe_models['test_r2'].idxmax()
    recommended = df_results.iloc[recommended_idx]
    print(f"✓ 推奨：深さ {recommended['depth_label']}")
    print(f"  テストR² = {recommended['test_r2']:.4f}")
    print(f"  過学習ギャップ = {recommended['overfitting_gap']:.4f}（許容範囲内）")
    print(f"  理由：安全性とテスト性能のバランスが最高")
else:
    # 過学習ギャップが0.10以下で最高性能
    safe_models_loose = df_results[df_results['overfitting_gap'] <= 0.10]
    if len(safe_models_loose) > 0:
        recommended_idx = safe_models_loose['test_r2'].idxmax()
        recommended = df_results.iloc[recommended_idx]
        print(f"推奨：深さ {recommended['depth_label']}")
        print(f"  テストR² = {recommended['test_r2']:.4f}")
        print(f"  過学習ギャップ = {recommended['overfitting_gap']:.4f}（注意）")
        print(f"  理由：わずかな過学習リスクで性能を最大化")

print()

# グラフ描画
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 左上：訓練R² と テストR²
axes[0, 0].plot(df_results['depth'], df_results['train_r2'], 'o-', label='訓練R²', linewidth=2, markersize=6)
axes[0, 0].plot(df_results['depth'], df_results['test_r2'], 's-', label='テストR²', linewidth=2, markersize=6)
axes[0, 0].set_xlabel('深さ')
axes[0, 0].set_ylabel('R²スコア')
axes[0, 0].set_title('訓練R² と テストR² の推移')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_xticks(range(0, 21, 2))

# 右上：過学習ギャップ
colors = ['green' if gap < 0.05 else 'orange' if gap < 0.10 else 'red' 
          for gap in df_results['overfitting_gap']]
axes[0, 1].bar(df_results['depth'], df_results['overfitting_gap'], color=colors, alpha=0.7, edgecolor='black')
axes[0, 1].axhline(y=0.05, color='orange', linestyle='--', linewidth=2, alpha=0.7, label='警戒ライン(5%)')
axes[0, 1].axhline(y=0.10, color='red', linestyle='--', linewidth=2, alpha=0.7, label='危険ライン(10%)')
axes[0, 1].set_xlabel('深さ')
axes[0, 1].set_ylabel('過学習ギャップ')
axes[0, 1].set_title('過学習ギャップ（訓練R² - テストR²）')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')
axes[0, 1].set_xticks(range(0, 21, 2))

# 左下：テストRMSE
axes[1, 0].plot(df_results['depth'], df_results['test_rmse'], 'D-', color='purple', linewidth=2, markersize=6)
axes[1, 0].set_xlabel('深さ')
axes[1, 0].set_ylabel('テストRMSE（$）')
axes[1, 0].set_title('テストRMSE の推移（低いほど良い）')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_xticks(range(0, 21, 2))

# 右下：テストR² の拡大
axes[1, 1].plot(df_results['depth'], df_results['test_r2'], 'o-', color='teal', linewidth=2, markersize=6)
axes[1, 1].axhline(y=df_results['test_r2'].max() * 0.99, color='red', linestyle='--', 
                   linewidth=1, alpha=0.5, label='最高値の99%')
axes[1, 1].fill_between(df_results['depth'], 
                         df_results['test_r2'].min() - 0.01,
                         df_results['test_r2'],
                         alpha=0.2, color='teal')
axes[1, 1].set_xlabel('深さ')
axes[1, 1].set_ylabel('テストR²')
axes[1, 1].set_title('テストR² の詳細（改善幅の確認）')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_xticks(range(0, 21, 2))

plt.tight_layout()
plt.savefig('overfitting_by_depth.png', dpi=100, bbox_inches='tight')
print("グラフを overfitting_by_depth.png に保存しました")
plt.show()

print()
print("=" * 80)
print("分析結論")
print("=" * 80)
print()
print("深さと過学習の関係：")
print(f"  深さが浅い（1-5）：過学習ギャップが小さい（安全）が、性能が低い")
print(f"  深さが中程度（6-12）：バランスが取れている")
print(f"  深さが深い（13+）：過学習ギャップが増加（危険）し、改善幅が小さくなる")
print()
print("結論：")
print(f"  深さを深くしすぎると、過学習ギャップが増加し、信頼性が低下します。")
print(f"  一定の深さ以上は、わずかな性能改善のため大きなリスクを取ることになります。")
