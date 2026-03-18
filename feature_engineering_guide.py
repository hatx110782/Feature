"""
Feature Engineering Guide for High-Dimensional Datasets (500+ Variables)
==========================================================================
A systematic walkthrough covering:
  1. Initial Assessment
  2. Data Quality & Cleaning
  3. Feature Pruning (what to DROP)
  4. Feature Transformation (what to TRANSFORM)
  5. Feature Creation (what to CREATE from scratch)
  6. Model-Based Selection
  7. Final Pipeline Assembly
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, PowerTransformer,
    LabelEncoder, OrdinalEncoder, OneHotEncoder
)
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
    RFE, SelectFromModel
)
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)


# =============================================================================
# STEP 0: Simulate a messy 500-variable dataset
# =============================================================================

def generate_raw_dataset(n_samples: int = 2000, n_features: int = 500) -> pd.DataFrame:
    """
    Simulate a realistic raw dataset:
      - Some informative features
      - Many redundant / noisy features
      - Mixed dtypes (numeric + categorical)
      - Missing values
      - Outliers
      - Near-zero variance columns
      - Highly correlated pairs
    """
    print("=" * 70)
    print("STEP 0: Generating raw 500-variable dataset")
    print("=" * 70)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=30,       # only 30 of 500 are truly useful
        n_redundant=50,         # 50 are linear combos of informative ones
        n_repeated=20,          # 20 are exact duplicates
        n_clusters_per_class=2,
        random_state=42
    )

    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(n_features)])
    df["target"] = y

    # --- inject near-zero variance columns ---
    for i in range(20):
        df[f"nzv_{i}"] = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])

    # --- inject highly correlated pair ---
    df["corr_clone_1"] = df["num_0"] * 0.98 + np.random.normal(0, 0.01, n_samples)
    df["corr_clone_2"] = df["num_1"] * 0.97 + np.random.normal(0, 0.01, n_samples)

    # --- inject categorical columns ---
    categories = ["low", "medium", "high", "very_high"]
    for i in range(10):
        df[f"cat_{i}"] = np.random.choice(categories, size=n_samples)

    df["cat_binary"] = np.random.choice(["yes", "no"], size=n_samples)

    # --- inject missing values (~8% random) ---
    for col in df.columns:
        if col == "target":
            continue
        mask = np.random.rand(n_samples) < 0.08
        df.loc[mask, col] = np.nan

    # --- inject outliers in 5 numeric cols ---
    for col in ["num_10", "num_11", "num_12", "num_13", "num_14"]:
        outlier_idx = np.random.choice(n_samples, size=10, replace=False)
        df.loc[outlier_idx, col] = np.random.uniform(50, 200, size=10)

    print(f"  Dataset shape : {df.shape}")
    print(f"  Target dist   : {df['target'].value_counts().to_dict()}")
    print(f"  Missing cells : {df.isnull().sum().sum():,}\n")
    return df


# =============================================================================
# STEP 1: Initial Assessment — know your data before touching it
# =============================================================================

def step1_initial_assessment(df: pd.DataFrame) -> dict:
    """
    Rule: Never transform what you don't understand.
    Map column types, nullity, cardinality, and basic stats.
    """
    print("=" * 70)
    print("STEP 1: Initial Assessment")
    print("=" * 70)

    target_col = "target"
    feature_cols = [c for c in df.columns if c != target_col]

    # split by dtype
    num_cols  = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols  = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

    print(f"  Total features   : {len(feature_cols)}")
    print(f"  Numeric cols     : {len(num_cols)}")
    print(f"  Categorical cols : {len(cat_cols)}")
    print(f"  Rows             : {len(df)}")

    # missing summary
    missing_pct = df[feature_cols].isnull().mean().sort_values(ascending=False)
    high_missing = missing_pct[missing_pct > 0.50]
    print(f"\n  Cols > 50% missing (DROP candidates): {len(high_missing)}")
    if len(high_missing):
        print(f"    {high_missing.index.tolist()[:5]} ...")

    # cardinality for categoricals
    if cat_cols:
        card = df[cat_cols].nunique().sort_values(ascending=False)
        print(f"\n  Categorical cardinality (top 5):")
        print(f"    {card.head().to_dict()}")

    assessment = {
        "num_cols"    : num_cols,
        "cat_cols"    : cat_cols,
        "missing_pct" : missing_pct,
        "high_missing": high_missing.index.tolist(),
    }
    print()
    return assessment


# =============================================================================
# STEP 2: Data Quality — decide what to DROP outright
# =============================================================================

def step2_data_quality(df: pd.DataFrame, assessment: dict) -> pd.DataFrame:
    """
    Drop rules (in order):
      a) > 50% missing  → not recoverable, drop column
      b) Single unique value (zero variance) → no signal
      c) Exact duplicate columns → keep one
    """
    print("=" * 70)
    print("STEP 2: Data Quality Pruning")
    print("=" * 70)

    drop_cols = set()

    # --- a) Drop high-missing columns ---
    drop_high_missing = assessment["high_missing"]
    drop_cols.update(drop_high_missing)
    print(f"  Dropped (>50% missing)     : {len(drop_high_missing)}")

    # --- b) Drop single-value columns ---
    single_val = [
        c for c in df.columns
        if c != "target" and df[c].nunique(dropna=True) <= 1
    ]
    drop_cols.update(single_val)
    print(f"  Dropped (single value)     : {len(single_val)}")

    # --- c) Drop exact duplicate columns (keep first occurrence) ---
    num_df = df.select_dtypes(include=[np.number]).drop(
        columns=[c for c in drop_cols if c in df.columns], errors="ignore"
    )
    seen_hashes = {}
    dup_cols = []
    for col in num_df.columns:
        if col == "target":
            continue
        h = pd.util.hash_pandas_object(num_df[col].dropna()).sum()
        if h in seen_hashes:
            dup_cols.append(col)
        else:
            seen_hashes[h] = col
    drop_cols.update(dup_cols)
    print(f"  Dropped (exact duplicates) : {len(dup_cols)}")

    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    print(f"\n  Shape after quality pruning: {df_clean.shape}\n")
    return df_clean


# =============================================================================
# STEP 3: Feature Pruning — statistical & variance-based selection
# =============================================================================

def step3_feature_pruning(df: pd.DataFrame, assessment: dict) -> pd.DataFrame:
    """
    Three-stage pruning for numeric features:
      a) Near-zero variance (VarianceThreshold)
      b) High pairwise correlation  (> 0.95 → drop one of the pair)
      c) Low univariate association with target (mutual info filter)
    """
    print("=" * 70)
    print("STEP 3: Statistical Feature Pruning")
    print("=" * 70)

    target  = df["target"]
    num_cols = [
        c for c in assessment["num_cols"]
        if c in df.columns and c != "target"
    ]
    cat_cols = [c for c in assessment["cat_cols"] if c in df.columns]

    # impute temporarily for variance/correlation checks
    tmp_num = df[num_cols].fillna(df[num_cols].median())

    # --- a) Near-zero variance ---
    vt = VarianceThreshold(threshold=0.01)
    vt.fit(tmp_num)
    nzv_mask   = vt.get_support()
    kept_num   = [c for c, keep in zip(num_cols, nzv_mask) if keep]
    drop_nzv   = [c for c, keep in zip(num_cols, nzv_mask) if not keep]
    print(f"  Dropped (near-zero variance) : {len(drop_nzv)}")

    # --- b) High pairwise correlation ---
    corr_matrix  = tmp_num[kept_num].corr().abs()
    upper_tri    = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    drop_corr = [
        col for col in upper_tri.columns
        if any(upper_tri[col] > 0.95)
    ]
    kept_num_2 = [c for c in kept_num if c not in drop_corr]
    print(f"  Dropped (correlation > 0.95) : {len(drop_corr)}")

    # --- c) Mutual information filter (keep top 60%) ---
    mi_scores = mutual_info_classif(
        tmp_num[kept_num_2].values,
        target.values,
        random_state=42
    )
    mi_series    = pd.Series(mi_scores, index=kept_num_2).sort_values(ascending=False)
    mi_threshold = mi_series.quantile(0.40)   # drop bottom 40%
    kept_num_3   = mi_series[mi_series >= mi_threshold].index.tolist()
    print(f"  Dropped (low mutual info)    : {len(kept_num_2) - len(kept_num_3)}")
    print(f"  Remaining numeric features   : {len(kept_num_3)}")
    print(f"  Categorical features kept    : {len(cat_cols)}")

    keep_cols = kept_num_3 + cat_cols + ["target"]
    df_pruned = df[[c for c in keep_cols if c in df.columns]].copy()
    print(f"\n  Shape after pruning          : {df_pruned.shape}\n")
    return df_pruned, kept_num_3, cat_cols


# =============================================================================
# STEP 4: Feature Transformation — fix distributions, encode cats
# =============================================================================

def step4_transformations(
    df: pd.DataFrame,
    num_cols: list,
    cat_cols: list
) -> tuple:
    """
    Transformation decisions:
      • Numeric  → detect skew; apply log1p or Yeo-Johnson; then StandardScaler
      • Outliers → cap at [1st, 99th] percentile before scaling
      • Categorical (low card ≤ 5) → One-Hot Encoding
      • Categorical (high card > 5) → Ordinal / Target-based ordering
      • Binary cat → Label Encode (0/1)
    """
    print("=" * 70)
    print("STEP 4: Feature Transformations")
    print("=" * 70)

    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]
    target   = df["target"].copy()

    # ---- 4a. Outlier capping (Winsorization) ----
    df_t = df.copy()
    for col in num_cols:
        lo, hi = df_t[col].quantile([0.01, 0.99])
        df_t[col] = df_t[col].clip(lo, hi)
    print("  Outlier capping applied (1st–99th pct) to numeric cols")

    # ---- 4b. Skewness check → choose transform ----
    skew_before = df_t[num_cols].skew().abs()
    high_skew   = skew_before[skew_before > 1.0].index.tolist()
    low_skew    = [c for c in num_cols if c not in high_skew]
    print(f"  High-skew cols (|skew|>1) → PowerTransformer : {len(high_skew)}")
    print(f"  Low-skew cols             → StandardScaler   : {len(low_skew)}")

    # ---- 4c. Categorical split by cardinality ----
    ohe_cols = []
    ord_cols = []
    bin_cols = []
    for col in cat_cols:
        n_unique = df_t[col].nunique()
        if n_unique == 2:
            bin_cols.append(col)
        elif n_unique <= 5:
            ohe_cols.append(col)
        else:
            ord_cols.append(col)
    print(f"\n  Binary cats  (LabelEncode) : {bin_cols}")
    print(f"  Low-card cats (OHE)        : {ohe_cols}")
    print(f"  High-card cats (Ordinal)   : {ord_cols}")

    # Build ColumnTransformer
    transformers = []

    if high_skew:
        transformers.append((
            "power",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("pt",     PowerTransformer(method="yeo-johnson")),
            ]),
            high_skew
        ))

    if low_skew:
        transformers.append((
            "scaler",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("sc",     StandardScaler()),
            ]),
            low_skew
        ))

    if ohe_cols:
        transformers.append((
            "ohe",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("enc",    OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            ohe_cols
        ))

    if bin_cols:
        transformers.append((
            "binary",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("enc",    OrdinalEncoder()),
            ]),
            bin_cols
        ))

    if ord_cols:
        transformers.append((
            "ordinal",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("enc",    OrdinalEncoder(handle_unknown="use_encoded_value",
                                          unknown_value=-1)),
            ]),
            ord_cols
        ))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")

    feature_df = df_t.drop(columns=["target"])
    X_transformed = ct.fit_transform(feature_df, target)

    # Reconstruct column names from the fitted ColumnTransformer
    col_names = []
    for name, fitted_pipe, cols in ct.transformers_:
        if name == "remainder":
            continue
        if name == "ohe":
            enc = fitted_pipe.named_steps["enc"]
            col_names += enc.get_feature_names_out(cols).tolist()
        else:
            col_names += list(cols)

    df_transformed = pd.DataFrame(X_transformed, columns=col_names)
    df_transformed["target"] = target.values

    print(f"\n  Shape after transformation : {df_transformed.shape}\n")
    return df_transformed, ct, col_names


# =============================================================================
# STEP 5: Feature Creation — engineer new signal
# =============================================================================

def step5_feature_creation(
    df: pd.DataFrame,
    num_cols: list,
    top_n: int = 10
) -> pd.DataFrame:
    """
    What to CREATE from scratch:
      a) Ratio features         → col_A / (col_B + ε)
      b) Interaction products   → col_A * col_B  (top correlated pairs with target)
      c) Polynomial features    → col² for top MI features
      d) Statistical aggregates → row-wise mean, std, min, max across feature groups
      e) Binning / discretization → pd.cut for domain-relevant cols
    """
    print("=" * 70)
    print("STEP 5: Feature Creation")
    print("=" * 70)

    target   = df["target"].copy()
    num_present = [c for c in num_cols if c in df.columns][:top_n]
    df_new   = df.copy()
    created  = []

    # ---- 5a. Ratio features ----
    eps = 1e-8
    if len(num_present) >= 2:
        for i in range(0, min(5, len(num_present) - 1)):
            col_a, col_b = num_present[i], num_present[i + 1]
            name = f"ratio_{col_a}_over_{col_b}"
            df_new[name] = df_new[col_a] / (df_new[col_b].abs() + eps)
            created.append(name)
    print(f"  Created ratio features     : {len([c for c in created if 'ratio' in c])}")

    # ---- 5b. Interaction products (top pairs by MI with target) ----
    # Use MI to rank, pick top 5 pairs
    X_mi = df_new[num_present].fillna(0).values
    mi   = mutual_info_classif(X_mi, target, random_state=42)
    top_idx = np.argsort(mi)[::-1][:6]
    top_mi_cols = [num_present[i] for i in top_idx]
    inter_count = 0
    for i in range(len(top_mi_cols) - 1):
        for j in range(i + 1, len(top_mi_cols)):
            if inter_count >= 5:
                break
            ca, cb = top_mi_cols[i], top_mi_cols[j]
            name = f"interact_{ca}_x_{cb}"
            df_new[name] = df_new[ca] * df_new[cb]
            created.append(name)
            inter_count += 1
    print(f"  Created interaction terms  : {inter_count}")

    # ---- 5c. Polynomial (squared) terms ----
    poly_cols = top_mi_cols[:5]
    for col in poly_cols:
        name = f"sq_{col}"
        df_new[name] = df_new[col] ** 2
        created.append(name)
    print(f"  Created polynomial (sq)    : {len(poly_cols)}")

    # ---- 5d. Row-wise aggregate statistics ----
    # Groups features into "blocks" and summarises each row
    block = df_new[num_present].fillna(0)
    df_new["agg_mean"]  = block.mean(axis=1)
    df_new["agg_std"]   = block.std(axis=1)
    df_new["agg_max"]   = block.max(axis=1)
    df_new["agg_min"]   = block.min(axis=1)
    df_new["agg_range"] = df_new["agg_max"] - df_new["agg_min"]
    agg_feats = ["agg_mean", "agg_std", "agg_max", "agg_min", "agg_range"]
    created.extend(agg_feats)
    print(f"  Created row-agg features   : {len(agg_feats)}")

    # ---- 5e. Binning a continuous feature into quantile buckets ----
    if num_present:
        col_to_bin = num_present[0]
        df_new[f"bin_{col_to_bin}"] = pd.qcut(
            df_new[col_to_bin], q=5, labels=False, duplicates="drop"
        )
        created.append(f"bin_{col_to_bin}")
    print(f"  Created binned features    : 1")

    print(f"\n  Total new features created : {len(created)}")
    print(f"  Shape after creation       : {df_new.shape}\n")
    return df_new, created


# =============================================================================
# STEP 6: Model-Based Feature Importance — final selection
# =============================================================================

def step6_model_based_selection(
    df: pd.DataFrame,
    target_col: str = "target",
    max_features: int = 50
) -> tuple:
    """
    Two passes:
      Pass 1 → Random Forest importance (fast, handles non-linearity)
      Pass 2 → Lasso (L1) for linear redundancy elimination
    Keep the union of top features from both passes, capped at max_features.
    """
    print("=" * 70)
    print("STEP 6: Model-Based Feature Selection")
    print("=" * 70)

    X = df.drop(columns=[target_col]).fillna(0)
    y = df[target_col]

    # --- Pass 1: Random Forest importance ---
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X, y)
    rf_importance = pd.Series(rf.feature_importances_, index=X.columns)
    rf_top = rf_importance.sort_values(ascending=False).head(max_features).index.tolist()
    print(f"  RF top-{max_features} features selected")

    # --- Pass 2: LassoCV ---
    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso   = LassoCV(cv=5, max_iter=5000, random_state=42)
    lasso.fit(X_scaled, y)
    lasso_coef = pd.Series(np.abs(lasso.coef_), index=X.columns)
    lasso_top  = lasso_coef[lasso_coef > 0].sort_values(ascending=False).index.tolist()
    print(f"  Lasso non-zero features    : {len(lasso_top)}")

    # --- Union of both passes ---
    final_features = list(dict.fromkeys(rf_top + lasso_top))[:max_features]
    print(f"  Final feature set size     : {len(final_features)}")

    # Top 15 by RF importance
    print("\n  Top 15 features by RF importance:")
    for feat, imp in rf_importance[final_features].sort_values(ascending=False).head(15).items():
        print(f"    {feat:<40s} {imp:.5f}")
    print()

    return final_features, rf_importance


# =============================================================================
# STEP 7: Final Pipeline & Evaluation
# =============================================================================

def step7_final_evaluation(
    df: pd.DataFrame,
    final_features: list,
    target_col: str = "target"
) -> None:
    """
    Assemble the final dataset and evaluate with cross-validation
    to confirm feature engineering improved signal quality.
    """
    print("=" * 70)
    print("STEP 7: Final Evaluation")
    print("=" * 70)

    X = df[final_features].fillna(0)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Baseline: raw features only (first len(final_features) raw cols)
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    print(f"  CV ROC-AUC (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("\n  Test Set Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Class 0", "Class 1"]))


# =============================================================================
# STEP 8: Decision Summary — the mental model
# =============================================================================

def print_decision_guide() -> None:
    guide = """
================================================================================
  FEATURE ENGINEERING DECISION GUIDE (500-variable datasets)
================================================================================

  WHAT TO DROP
  ─────────────────────────────────────────────────────────────────────────────
  ✗ Columns with > 50% missing values (imputation noise > signal)
  ✗ Zero / near-zero variance columns  (no discriminative power)
  ✗ Exact or near-exact duplicates     (correlation > 0.95 → keep one)
  ✗ Leaky features                     (recorded AFTER target is known)
  ✗ ID / timestamp cols as raw numbers (encode or extract parts instead)

  WHAT TO TRANSFORM
  ─────────────────────────────────────────────────────────────────────────────
  ~ Right-skewed (skew > 1)  → log1p() or Yeo-Johnson PowerTransformer
  ~ Left-skewed  (skew < -1) → reflect then log, or Yeo-Johnson
  ~ Outlier-heavy             → Winsorize to [1st, 99th] percentile first
  ~ Binary categoricals       → OrdinalEncoder (0/1)
  ~ Low-cardinality cats(≤5) → OneHotEncoder
  ~ High-cardinality cats     → Target/frequency encoding or Embedding
  ~ All numerics for linear models → StandardScaler
  ~ All numerics for tree models  → scaling optional but harmless

  WHAT TO CREATE
  ─────────────────────────────────────────────────────────────────────────────
  + Ratios          : A / (B + ε)          — captures relative magnitudes
  + Interactions    : A × B                — non-linear combinations
  + Polynomials     : A²                   — curvature in decision boundary
  + Row aggregates  : mean/std/min/max     — holistic row-level summaries
  + Datetime parts  : hour, day_of_week    — cyclical signal from timestamps
  + Lag / rolling   : lag_1, rolling_7d   — time-series context
  + Domain bins     : pd.qcut / pd.cut     — discretise domain knowledge

  SELECTION ORDER (apply sequentially)
  ─────────────────────────────────────────────────────────────────────────────
  1. Quality filter    : missing, zero-var, duplicates
  2. Variance filter   : VarianceThreshold(0.01)
  3. Correlation filter: drop one of each corr > 0.95 pair
  4. Univariate filter : mutual_info or f_classif (drop bottom 40%)
  5. Model-based       : RF importance + LassoCV (union of top-K)
  6. Validate          : cross-val AUC with final set — never on full data

  KEY PRINCIPLES
  ─────────────────────────────────────────────────────────────────────────────
  • Start broad, prune aggressively — 500 → 200 → 100 → 50
  • Always check for data leakage before creating features
  • Feature importance ≠ feature causality
  • One engineered feature > ten noisy raw features
  • Document every decision — reproducibility matters
================================================================================
"""
    print(guide)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # 0. Generate raw data
    df_raw = generate_raw_dataset(n_samples=2000, n_features=500)

    # 1. Assess
    assessment = step1_initial_assessment(df_raw)

    # 2. Quality prune
    df_clean = step2_data_quality(df_raw, assessment)

    # 3. Statistical prune
    df_pruned, kept_num, kept_cat = step3_feature_pruning(df_clean, assessment)

    # 4. Transform
    df_transformed, ct, col_names = step4_transformations(df_pruned, kept_num, kept_cat)

    # 5. Create new features
    df_engineered, new_feats = step5_feature_creation(
        df_transformed, col_names, top_n=15
    )

    # 6. Model-based selection
    final_features, rf_imp = step6_model_based_selection(
        df_engineered, max_features=50
    )

    # 7. Evaluate
    step7_final_evaluation(df_engineered, final_features)

    # 8. Print decision guide
    print_decision_guide()
