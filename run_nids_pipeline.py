"""
NIDS-ML Complete Pipeline
=========================
Loads cicids2017_binary_balanced.csv, preprocesses it, trains multiple ML models,
compares them, and saves results + plots.
"""

import os
import sys
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings('ignore')

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE   = Path(__file__).resolve().parent
DATA   = BASE / 'cicids2017_binary_balanced.csv'
RESULTS = BASE / 'results'
MODELS  = BASE / 'models'
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# ─── Sklearn imports ──────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] xgboost not installed – skipping XGBoost.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – Load Data
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 1: LOADING DATASET")
print("="*60)

df = pd.read_csv(DATA)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nTarget distribution:\n{df['Attack_Binary'].value_counts()}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – Preprocessing
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 2: PREPROCESSING")
print("="*60)

# Separate features and target
TARGET = 'Attack_Binary'
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Encode target if string
if y.dtype == object:
    le = LabelEncoder()
    y = le.fit_transform(y)
    print(f"Target classes: {le.classes_}")
else:
    y = y.astype(int)
    print(f"Target unique values: {np.unique(y)}")

# Drop non-numeric columns
non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print(f"Dropping non-numeric columns: {non_numeric}")
    X = X.drop(columns=non_numeric)

print(f"Features after type filter: {X.shape[1]}")

# Replace inf with NaN then fill
X.replace([np.inf, -np.inf], np.nan, inplace=True)
missing_before = X.isnull().sum().sum()
print(f"Missing/Inf values: {missing_before}")
X.fillna(X.median(), inplace=True)

# Remove zero-variance columns
var = X.var()
zero_var = var[var == 0].index.tolist()
if zero_var:
    print(f"Removing zero-variance features: {zero_var}")
    X.drop(columns=zero_var, inplace=True)

print(f"Features after cleaning: {X.shape[1]}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – Feature Selection (top 20)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 3: FEATURE SELECTION (Top 20 via ANOVA F-score)")
print("="*60)

K_FEATURES = 20
selector = SelectKBest(f_classif, k=min(K_FEATURES, X.shape[1]))
X_sel = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()].tolist()
print(f"Selected features:\n{selected_features}")

# Save feature importance plot
scores = pd.Series(selector.scores_[selector.get_support()], index=selected_features).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
scores.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Top 20 Feature Importance (ANOVA F-score)', fontsize=14)
ax.set_xlabel('F-score')
plt.tight_layout()
fig.savefig(RESULTS / 'feature_importance.png', dpi=150)
plt.close()
print("Saved: results/feature_importance.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 – Train/Test Split + Scaling
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 4: TRAIN/TEST SPLIT & SCALING")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train class dist: {np.bincount(y_train)}")
print(f"Test  class dist: {np.bincount(y_test)}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
y_train = np.array(y_train)
y_test  = np.array(y_test)
joblib.dump(scaler, MODELS / 'scaler.pkl')

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 – Define Models
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 5: TRAINING MODELS")
print("="*60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    'Decision Tree':       DecisionTreeClassifier(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'KNN':                 KNeighborsClassifier(n_neighbors=5, n_jobs=-1, algorithm='ball_tree'),
    'Naive Bayes':         GaussianNB(),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=50, max_depth=3, subsample=0.5, random_state=42),
}
if HAS_XGB:
    models['XGBoost'] = XGBClassifier(
        n_estimators=100, random_state=42, n_jobs=-1,
        use_label_encoder=False, eval_metric='logloss', verbosity=0
    )

# KNN is slow on large data – subsample train set for KNN only
KNN_MAX = 50000
knn_subsample = KNN_MAX < len(X_train_sc)
if knn_subsample:
    idx = np.random.RandomState(42).choice(len(X_train_sc), KNN_MAX, replace=False)
    X_train_knn = X_train_sc[idx]
    y_train_knn = y_train[idx] if isinstance(y_train, np.ndarray) else np.array(y_train)[idx]
    print(f"[KNN] Using {KNN_MAX} training samples (subsampled for speed)")
else:
    X_train_knn = X_train_sc
    y_train_knn = y_train

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 – Train, Evaluate, Compare
# ══════════════════════════════════════════════════════════════════════════════
results = {}
roc_data = {}

for name, model in models.items():
    print(f"\n--- {name} ---")
    t0 = time.time()
    if name == 'KNN':
        model.fit(X_train_knn, y_train_knn)
    else:
        model.fit(X_train_sc, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test_sc)
    pred_time = time.time() - t0

    y_prob = None
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test_sc)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_prob = model.decision_function(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    roc  = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan

    results[name] = {
        'Accuracy':  round(acc * 100, 2),
        'Precision': round(prec * 100, 2),
        'Recall':    round(rec * 100, 2),
        'F1 Score':  round(f1 * 100, 2),
        'ROC-AUC':   round(roc * 100, 2) if not np.isnan(roc) else 'N/A',
        'Train Time (s)': round(train_time, 2),
        'Pred Time (s)':  round(pred_time, 4),
    }

    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc)

    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall   : {rec*100:.2f}%")
    print(f"  F1 Score : {f1*100:.2f}%")
    print(f"  ROC-AUC  : {roc*100:.2f}%" if not np.isnan(roc) else "  ROC-AUC  : N/A")
    print(f"  Train Time: {train_time:.2f}s  |  Pred Time: {pred_time:.4f}s")
    print(f"\n{classification_report(y_test, y_pred, target_names=['BENIGN','ATTACK'])}")

    # Save model
    joblib.dump(model, MODELS / f"{name.replace(' ','_')}.pkl")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['BENIGN','ATTACK'],
                yticklabels=['BENIGN','ATTACK'])
    ax.set_title(f'Confusion Matrix – {name}', fontsize=12)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    fig.savefig(RESULTS / f"cm_{name.replace(' ','_')}.png", dpi=150)
    plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 – Summary Table
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 7: COMPARISON SUMMARY")
print("="*60)

results_df = pd.DataFrame(results).T
results_df.index.name = 'Model'
print(results_df.to_string())

results_df.to_csv(RESULTS / 'model_comparison.csv')
print("\nSaved: results/model_comparison.csv")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 – Comparison Bar Chart
# ══════════════════════════════════════════════════════════════════════════════
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
plot_df = results_df[metrics_to_plot].copy()

# Convert to numeric (ROC-AUC might be 'N/A')
for col in metrics_to_plot:
    plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
colors = plt.cm.Set2(np.linspace(0, 1, len(plot_df)))

for i, metric in enumerate(metrics_to_plot):
    ax = axes[i]
    vals = plot_df[metric].sort_values(ascending=False)
    bars = ax.bar(vals.index, vals.values, color=colors)
    ax.set_title(metric, fontsize=13, fontweight='bold')
    ax.set_ylabel('%')
    ax.set_ylim([max(0, vals.min() - 5), 100])
    ax.set_xticklabels(vals.index, rotation=30, ha='right', fontsize=9)
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

plt.suptitle('Algorithm Comparison – NIDS (CICIDS2017)', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig(RESULTS / 'algorithm_comparison.png', dpi=150)
plt.close()
print("Saved: results/algorithm_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 – ROC Curve (all models)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 7))
for name, (fpr, tpr, roc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=1.8, label=f'{name} (AUC={roc_val:.4f})')
ax.plot([0,1],[0,1],'k--', lw=1)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
fig.savefig(RESULTS / 'roc_curves.png', dpi=150)
plt.close()
print("Saved: results/roc_curves.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 – Best Model
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 10: BEST MODEL")
print("="*60)

f1_scores = pd.to_numeric(results_df['F1 Score'], errors='coerce')
best_model = f1_scores.idxmax()
print(f"Best model by F1 Score: {best_model}  ({f1_scores[best_model]:.2f}%)")
print("\n✓ Pipeline complete! All results saved to: results/")
print("  - results/feature_importance.png")
print("  - results/algorithm_comparison.png")
print("  - results/roc_curves.png")
print("  - results/cm_<ModelName>.png  (per model)")
print("  - results/model_comparison.csv")
