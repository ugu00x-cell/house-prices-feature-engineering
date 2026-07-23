# House Prices Feature Engineering & Model Selection

Kaggle の **House Prices Advanced Regression Techniques** データセットを使用した、包括的な統計モデル実装検証プロジェクトです。

## 📋 プロジェクト概要

このプロジェクトでは、以下のプロセスを実装検証しました：

1. **EDA（探索的データ分析）** - データ理解
2. **特徴量選定** - 高相関特徴量の絞り込み
3. **ベースライン測定** - 線形回帰による基準値設定
4. **モデル比較** - 複数アルゴリズムの検証
5. **ハイパーパラメータ最適化** - Optunaによる自動最適化
6. **特徴量エンジニアリング** - 相互作用項・多項式特徴の効果検証

## 🎯 主な成果

### 最終モデル（推奨）
```
Optuna最適化 XGBoost（5個特徴量）
  テストR²：0.8966
  テストRMSE：$28,162
  過学習ギャップ：0.0319（最も安全）
  特徴量数：5個（シンプル）
```

### 実験結果の遷移
| バージョン | テストR² | RMSE | 過学習ギャップ | 評価 |
|----------|---------|------|---------|------|
| 線形回帰 | 0.7916 | $39,979 | -0.0417 | ベースライン |
| ランダムフォレスト(深さ10) | 0.8757 | $30,882 | 0.0810 | 安全 |
| ランダムフォレスト(Optuna最適化) | 0.8786 | $30,512 | 0.0881 | 安全 |
| XGBoost(手動設定) | 0.8625 | $32,479 | 0.1078 | 過学習リスク |
| XGBoost(Optuna最適化) | 0.8966 | $28,162 | 0.0319 | **✓ 最適** |
| 特徴量エンジニアリング(16個) | 0.9021 | $27,398 | 0.0965 | 複雑さに見合わない |

## 📊 重要な洞察

### 1. 複雑さ ≠ 改善
```
特徴量を5個 → 16個に増やすと、
  - テストR²の改善：0.64%（微々たるもの）
  - 過学習ギャップ：0.0319 → 0.0965（悪化）
  - 複雑さが大幅に増加

結論：不必要な複雑さは避けるべき
```

### 2. ハイパーパラメータ最適化の威力
```
XGBoost（手動）：R² = 0.8625（失敗）
XGBoost（Optuna）：R² = 0.8966（成功）
  改善幅：3.41%（改善ポイントではなく改善率）
  
ハイパーパラメータの正しい調整が、
アルゴリズム選択と同等に重要
```

### 3. 過学習リスク管理
```
訓練R² と テストR² のギャップが重要

安全：ギャップ < 0.05
許容：ギャップ < 0.10
警告：ギャップ ≥ 0.10

本プロジェクトの最終モデル：ギャップ = 0.0319（最も安全）
```

## 📁 ファイル構成

```
house-prices-feature-engineering/
├── README.md                                  # このファイル
├── eda_house_desktop.py                       # ステップ1：EDA
├── linear_regression_top5.py                  # ステップ2：ベースライン測定
├── compare_lr_rf.py                           # ステップ3：モデル比較（線形 vs 非線形）
├── compare_all_models.py                      # ステップ4：複数モデル比較
├── optuna_hyperparameter_optimization.py      # ステップ5：Optuna最適化
├── depth_overfitting_experiment.py            # 参考：ランダムフォレストの深さ実験
├── feature_engineering.py                     # ステップ6：特徴量エンジニアリング
├── results/
│   ├── eda_results.txt
│   ├── model_comparison_results.txt
│   ├── optuna_optimization_results.txt
│   └── feature_engineering_results.txt
└── data/
    ├── train.csv                              # Kaggleから取得
    └── test.csv                               # Kaggleから取得
```

## 🚀 使用方法

### 1. 必要なライブラリのインストール
```bash
pip install pandas numpy scikit-learn xgboost optuna matplotlib
```

### 2. Kaggleデータセットの取得
```bash
# Kaggleアカウントが必要
pip install kaggle
kaggle competitions download -c house-prices-advanced-regression-techniques
```

### 3. スクリプトの実行（順序推奨）
```bash
# ステップ1：EDA
python eda_house_desktop.py

# ステップ2：ベースライン
python linear_regression_top5.py

# ステップ3：線形 vs 非線形
python compare_lr_rf.py

# ステップ4：複数モデル比較
python compare_all_models.py

# ステップ5：Optuna最適化
python optuna_hyperparameter_optimization.py

# ステップ6：特徴量エンジニアリング
python feature_engineering.py
```

## 📈 実装検証フロー

このプロジェクトが示す、実装検証の実務的フロー：

```
1️⃣ データ理解
   └→ EDAで特徴量と目的変数の関係を把握

2️⃣ 特徴量選定
   └→ 高相関特徴量15個 → 5個に絞る判定

3️⃣ ベースラインモデル
   └→ 線形回帰でシンプルな上限を設定（R²=0.79）

4️⃣ 複雑さの必要性を検証
   └→ ランダムフォレストで改善可能か試す（R²=0.88）

5️⃣ 最適なアルゴリズムを探索
   └→ 複数モデルを検証（XGBoost選定）

6️⃣ ハイパーパラメータ最適化
   └→ Optunaで自動最適化（R²=0.90）

7️⃣ 必要な複雑さを判定
   └→ 特徴量追加での改善が微々たるため不採用

8️⃣ 最終判定
   └→ シンプルで再現性の高いモデルを選定
```

## 🔍 主な学習ポイント

### AIコード検証・判定能力の獲得
- ✓ 「このアルゴリズムは妥当か」を判定
- ✓ 「このハイパーパラメータで十分か」を判定
- ✓ 「この複雑さは必要か」を判定
- ✓ 「過学習リスクはないか」を判定

### 実務的な意思決定基準
- ✓ 性能数字だけでなく、過学習ギャップを重視
- ✓ わずかな改善のための複雑化を避ける
- ✓ 再現性と実装性のバランスを考慮
- ✓ ビジネス要件に基づいた判定

## 📊 可視化結果

各スクリプト実行後に以下の画像ファイルが生成されます：

- `linear_regression_top5_features.png` - 線形回帰の予測精度
- `model_comparison_lr_vs_rf.png` - 線形 vs ランダムフォレスト比較
- `model_comparison_lr_rf_xgb.png` - 3モデル総合比較
- `optuna_optimization_results.png` - Optuna最適化過程
- `overfitting_by_depth.py` - ランダムフォレストの深さと過学習の関係
- `feature_engineering_results.png` - 特徴量エンジニアリングの効果

## 💡 ビジネス適用例

このプロジェクトの実装検証フローは、以下のシナリオに応用可能です：

- **売上予測モデル** - 複数変数の相互作用を考慮した予測
- **顧客チャーン予測** - 最適なアルゴリズム選定
- **不動産価値評価** - データドリブンな資産評価
- **需要予測** - 時系列データでの複雑さ判定

## 🎓 重要な結論

```
「より複雑なモデル = より良い結果」ではない。

データの本質を理解し、
必要にして十分な複雑さを判定することが、
実務的なデータエンジニアリングの本質である。
```

## 📝 備考

- このプロジェクトは **実装先行・理論後追い** のアプローチで実施されました
- すべてのコードはAIアシスタントによって生成され、データと実験で検証されています
- ハイパーパラメータ最適化は再現性確保のため seed=42 で固定されています

## 📧 Author

github.com/ugu00x-cell

## 📚 参考資料

- Kaggle: House Prices - Advanced Regression Techniques
- scikit-learn Documentation
- XGBoost Documentation
- Optuna Framework

---

**最終更新：2026年7月23日**
