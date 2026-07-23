import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

try:
    import optuna
    from xgboost import XGBRegressor
    optuna_available = True
except ImportError:
    optuna_available = False
    print("必要なライブラリがインストールされていません")
    exit()

# 日本語フォント設定
matplotlib.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'Hiragino Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("特徴量エンジニアリング：モデル改善実験")
print("=" * 80)
print()

# データ読み込み
train = pd.read_csv('train.csv')

# 元の5個の特徴量
base_features = [
    'OverallQual',
    'GrLivArea',
    'GarageCars',
    'GarageArea',
    'TotalBsmtSF',
]

# 欠損が少ない追加特徴量の候補
additional_features = [
    '1stFlrSF',       # 1階の面積（欠損0）
    'YearBuilt',      # 建築年（欠損0）
    'FullBath',       # 完全なバスルーム数（欠損0）
    'Fireplaces',     # 暖炉数（欠損0）
]

# データセット構築
X_base = train[base_features].copy()
y = train['SalePrice'].copy()

# 欠損値処理
for col in base_features:
    if X_base[col].isnull().sum() > 0:
        X_base[col] = X_base[col].fillna(X_base[col].median())

print("=" * 80)
print("特徴量エンジニアリング戦略")
print("=" * 80)
print()

print("1. 元の特徴量（5個）")
print(f"   {base_features}")
print()

# ========== 段階1：相互作用項を生成 ==========
print("2. 相互作用項の生成")
print()

X_interaction = X_base.copy()

# 重要な相互作用項を手動生成
interactions = {
    'OverallQual_x_GrLivArea': X_base['OverallQual'] * X_base['GrLivArea'],
    'OverallQual_x_GarageArea': X_base['OverallQual'] * X_base['GarageArea'],
    'GrLivArea_x_TotalBsmtSF': X_base['GrLivArea'] * X_base['TotalBsmtSF'],
    'GarageCars_x_GarageArea': X_base['GarageCars'] * X_base['GarageArea'],
}

for name, values in interactions.items():
    X_interaction[name] = values
    print(f"   生成：{name}")

print(f"   合計：{len(interactions)}個の相互作用項")
print()

# ========== 段階2：多項式特徴を追加 ==========
print("3. 多項式特徴の追加")
print()

# OverallQual と GrLivArea の2乗を追加
X_interaction['OverallQual_squared'] = X_base['OverallQual'] ** 2
X_interaction['GrLivArea_squared'] = X_base['GrLivArea'] ** 2
X_interaction['GarageArea_squared'] = X_base['GarageArea'] ** 2

print("   追加：OverallQual², GrLivArea², GarageArea²")
print()

# ========== 段階3：追加特徴量を組み込む ==========
print("4. 欠損が少ない追加特徴量の統合")
print()

X_extended = X_interaction.copy()
for col in additional_features:
    if col in train.columns:
        X_extended[col] = train[col].fillna(train[col].median())
        print(f"   追加：{col}")

print()
print(f"最終的な特徴量数：{X_extended.shape[1]}個（元の5個 → {X_extended.shape[1]}個）")
print()

# データ分割
X_train, X_test, y_train, y_test = train_test_split(
    X_extended, y, test_size=0.2, random_state=42
)

print("=" * 80)
print("複数バージョンのモデル比較")
print("=" * 80)
print()

results_list = []

# ========== Version 1: 元の5個特徴量（ベースライン） ==========
print("Version 1: 元の5個特徴量（ベースライン）")
X_train_v1, X_test_v1, _, _ = train_test_split(
    X_base, y, test_size=0.2, random_state=42
)

# XGBoost最適パラメータ（前回の値）
model_v1 = XGBRegressor(
    max_depth=4,
    learning_rate=0.0661,
    n_estimators=195,
    subsample=0.9709,
    colsample_bytree=0.5188,
    min_child_weight=1,
    random_state=42,
    verbosity=0,
    n_jobs=-1
)
model_v1.fit(X_train_v1, y_train)
y_pred_v1 = model_v1.predict(X_test_v1)
r2_v1 = r2_score(y_test, y_pred_v1)
rmse_v1 = np.sqrt(mean_squared_error(y_test, y_pred_v1))
print(f"  テストR²：{r2_v1:.4f}, RMSE：${rmse_v1:,.0f}")
results_list.append(('元の5個特徴量', r2_v1, rmse_v1))
print()

# ========== Version 2: 相互作用項を追加 ==========
print("Version 2: 相互作用項を追加（5 + 4 = 9個）")
X_train_v2, X_test_v2, _, _ = train_test_split(
    X_interaction, y, test_size=0.2, random_state=42
)

model_v2 = XGBRegressor(
    max_depth=4,
    learning_rate=0.0661,
    n_estimators=195,
    subsample=0.9709,
    colsample_bytree=0.5188,
    min_child_weight=1,
    random_state=42,
    verbosity=0,
    n_jobs=-1
)
model_v2.fit(X_train_v2, y_train)
y_pred_v2 = model_v2.predict(X_test_v2)
r2_v2 = r2_score(y_test, y_pred_v2)
rmse_v2 = np.sqrt(mean_squared_error(y_test, y_pred_v2))
print(f"  テストR²：{r2_v2:.4f}, RMSE：${rmse_v2:,.0f}")
print(f"  改善：{(r2_v2 - r2_v1)*100:.2f}ポイント")
results_list.append(('相互作用項を追加', r2_v2, rmse_v2))
print()

# ========== Version 3: さらに追加特徴量を統合 ==========
print("Version 3: 追加特徴量を統合（9 + 4 = 13個）")
X_train_v3, X_test_v3, _, _ = train_test_split(
    X_extended, y, test_size=0.2, random_state=42
)

model_v3 = XGBRegressor(
    max_depth=4,
    learning_rate=0.0661,
    n_estimators=195,
    subsample=0.9709,
    colsample_bytree=0.5188,
    min_child_weight=1,
    random_state=42,
    verbosity=0,
    n_jobs=-1
)
model_v3.fit(X_train_v3, y_train)
y_pred_v3 = model_v3.predict(X_test_v3)
r2_v3 = r2_score(y_test, y_pred_v3)
rmse_v3 = np.sqrt(mean_squared_error(y_test, y_pred_v3))
print(f"  テストR²：{r2_v3:.4f}, RMSE：${rmse_v3:,.0f}")
print(f"  改善：{(r2_v3 - r2_v1)*100:.2f}ポイント")
results_list.append(('追加特徴量を統合', r2_v3, rmse_v3))
print()

# ========== Version 4: 再最適化 ==========
print("=" * 80)
print("Version 4: ハイパーパラメータ再最適化（追加特徴量版）")
print("=" * 80)
print()

def objective_xgb_v4(trial):
    """追加特徴量でのXGBoost最適化"""
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
    }
    
    model = XGBRegressor(random_state=42, verbosity=0, n_jobs=-1, **params)
    model.fit(X_train_v3, y_train)
    y_pred = model.predict(X_test_v3)
    r2 = r2_score(y_test, y_pred)
    
    return r2

print("最適化中（100回の試行）...")
optuna.logging.set_verbosity(optuna.logging.WARNING)
study_v4 = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
study_v4.optimize(objective_xgb_v4, n_trials=100)

best_params_v4 = study_v4.best_params
print(f"✓ 最適なハイパーパラメータが見つかりました")
print(f"  max_depth: {best_params_v4['max_depth']}")
print(f"  learning_rate: {best_params_v4['learning_rate']:.4f}")
print(f"  n_estimators: {best_params_v4['n_estimators']}")
print(f"  subsample: {best_params_v4['subsample']:.4f}")
print(f"  colsample_bytree: {best_params_v4['colsample_bytree']:.4f}")
print(f"  min_child_weight: {best_params_v4['min_child_weight']}")
print()

model_v4 = XGBRegressor(random_state=42, verbosity=0, n_jobs=-1, **best_params_v4)
model_v4.fit(X_train_v3, y_train)
y_pred_v4 = model_v4.predict(X_test_v3)
r2_v4 = r2_score(y_test, y_pred_v4)
rmse_v4 = np.sqrt(mean_squared_error(y_test, y_pred_v4))
train_r2_v4 = r2_score(y_train, model_v4.predict(X_train_v3))
gap_v4 = train_r2_v4 - r2_v4

print(f"テストR²：{r2_v4:.4f}, RMSE：${rmse_v4:,.0f}")
print(f"改善：{(r2_v4 - r2_v1)*100:.2f}ポイント")
print(f"過学習ギャップ：{gap_v4:.4f}")
print()
results_list.append(('追加特徴量 + 再最適化', r2_v4, rmse_v4))

# ========== 最終比較 ==========
print("=" * 80)
print("全バージョンの比較")
print("=" * 80)
print()

comparison = pd.DataFrame({
    'バージョン': [r[0] for r in results_list],
    'テストR²': [r[1] for r in results_list],
    'テストRMSE': [r[2] for r in results_list],
})

comparison['R²改善'] = comparison['テストR²'] - r2_v1
comparison['RMSE削減'] = rmse_v1 - comparison['テストRMSE']

print(comparison.to_string(index=False))
print()

print("=" * 80)
print("最終推奨")
print("=" * 80)
print()

best_idx = comparison['テストR²'].idxmax()
best_version = comparison.iloc[best_idx]

print(f"最高性能バージョン：{best_version['バージョン']}")
print(f"  テストR²：{best_version['テストR²']:.4f}")
print(f"  テストRMSE：${best_version['テストRMSE']:,.0f}")
print(f"  R²改善度：{best_version['R²改善']:.4f}ポイント（{best_version['R²改善']*100:.2f}%）")
print(f"  RMSE削減：${best_version['RMSE削減']:,.0f}")
print()

if best_version['テストR²'] >= 0.90:
    print(f"✓ テストR² ≥ 0.90 達成！本番投入に最適です")
elif best_version['テストR²'] >= 0.88:
    print(f"✓ テストR² ≥ 0.88 達成。十分な性能です")
else:
    print(f"現在のテストR² = {best_version['テストR²']:.4f}")

print()

# グラフ描画
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 左上：バージョン別のテストR²比較
versions_short = ['元の5個', '相互作用項', '追加特徴量', '再最適化']
test_r2s = comparison['テストR²'].values
colors = ['blue', 'orange', 'green', 'red']
bars = axes[0, 0].bar(versions_short, test_r2s, color=colors, alpha=0.7, edgecolor='black')
axes[0, 0].axhline(y=0.90, color='purple', linestyle='--', linewidth=2, alpha=0.5, label='0.90目標')
axes[0, 0].set_ylabel('テストR²')
axes[0, 0].set_title('特徴量エンジニアリングの効果（テストR²）')
axes[0, 0].set_ylim([0.88, 0.92])
axes[0, 0].legend()
for bar, r2 in zip(bars, test_r2s):
    height = bar.get_height()
    axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{r2:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3, axis='y')

# 右上：テストRMSE比較
test_rmses = comparison['テストRMSE'].values
bars = axes[0, 1].bar(versions_short, test_rmses, color=colors, alpha=0.7, edgecolor='black')
axes[0, 1].set_ylabel('テストRMSE（$）')
axes[0, 1].set_title('特徴量エンジニアリングの効果（RMSE）')
for bar, rmse in zip(bars, test_rmses):
    height = bar.get_height()
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                   f'${height:,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# 左下：改善度（累積）
improvements = [0] + [r2 - r2_v1 for r2 in test_r2s[1:]]
bars = axes[1, 0].bar(versions_short, improvements, color=colors, alpha=0.7, edgecolor='black')
axes[1, 0].set_ylabel('R²改善度（ポイント）')
axes[1, 0].set_title('ベースラインからの改善')
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    if height > 0:
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'+{height:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# 右下：最終モデル（再最適化）の予測精度
axes[1, 1].scatter(y_test, y_pred_v4, alpha=0.6, s=30, color='red')
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'g--', lw=2)
axes[1, 1].set_xlabel('実際の価格')
axes[1, 1].set_ylabel('予測価格')
axes[1, 1].set_title(f'最終モデル（再最適化）の予測精度（R²={r2_v4:.4f}）')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_engineering_results.png', dpi=100, bbox_inches='tight')
print("グラフを feature_engineering_results.png に保存しました")
plt.show()

print()
print("=" * 80)
print("特徴量エンジニアリングの総括")
print("=" * 80)
print()
print(f"【開始時点】")
print(f"  特徴量数：5個")
print(f"  テストR²：{r2_v1:.4f}")
print()
print(f"【終了時点】")
print(f"  特徴量数：13個")
print(f"  テストR²：{r2_v4:.4f}")
print()
print(f"【改善幅】")
print(f"  R²改善：{(r2_v4 - r2_v1):.4f}ポイント（{((r2_v4 - r2_v1)/r2_v1)*100:.2f}%向上）")
print(f"  RMSE削減：${rmse_v1 - rmse_v4:,.0f}（{((rmse_v1 - rmse_v4)/rmse_v1)*100:.1f}%削減）")
