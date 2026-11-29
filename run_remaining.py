"""
Run remaining models (KNN, Naive Bayes, Gradient Boosting, XGBoost)
and merge with already-computed results.
"""

import os, sys, warnings, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

warnings.filterwarnings('ignore')

BASE    = Path(__file__).resolve().parent
DATA    = BASE / 'cicids2017_binary_balanced.csv'
RESULTS = BASE / 'results'
MODELS  = BASE / 'models'
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Load & prep (same as main script) ────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA)
TARGET = 'Attack_Binary'
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int).values

X = X.select_dtypes(include=[np.number])
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.median(), inplace=True)
var = X.var()
X.drop(columns=var[var == 0].index, inplace=True)

selector = SelectKBest(f_classif, k=20)
X_sel = selector.fit_transform(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=42, stratify=y
)
y_train = np.array(y_train)
y_test  = np.array(y_test)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Train: {X_train_sc.shape}, Test: {X_test_sc.shape}")

# Already-computed results
existing = {
    'Logistic Regression': {'Accuracy':87.97,'Precision':81.53,'Recall':98.20,'F1 Score':89.09,'ROC-AUC':94.11,'Train Time (s)':11.74,'Pred Time (s)':0.0101},
    'Decision Tree':       {'Accuracy':99.45,'Precision':99.66,'Recall':99.25,'F1 Score':99.45,'ROC-AUC':99.65,'Train Time (s)':17.98,'Pred Time (s)':0.0278},
    'Random Forest':       {'Accuracy':99.51,'Precision':99.74,'Recall':99.27,'F1 Score':99.51,'ROC-AUC':99.96,'Train Time (s)':78.06,'Pred Time (s)':0.3036},
}

# KNN subsample
KNN_MAX = 50000
idx = np.random.RandomState(42).choice(len(X_train_sc), KNN_MAX, replace=False)
X_train_knn = X_train_sc[idx]
y_train_knn = y_train[idx]

models_to_run = {
    'KNN':              (KNeighborsClassifier(n_neighbors=5, n_jobs=-1, algorithm='ball_tree'), X_train_knn, y_train_knn),
    'Naive Bayes':      (GaussianNB(), X_train_sc, y_train),
    'Gradient Boosting':(GradientBoostingClassifier(n_estimators=50, max_depth=3, subsample=0.5, random_state=42), X_train_sc, y_train),
}
if HAS_XGB:
    models_to_run['XGBoost'] = (
        XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1,
                      eval_metric='logloss', verbosity=0),
        X_train_sc, y_train
    )

new_results = {}
roc_data = {}

for name, (model, Xtr, ytr) in models_to_run.items():
    print(f"\n--- {name} ---")
    t0 = time.time()
    model.fit(Xtr, ytr)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test_sc)
    pred_time = time.time() - t0

    y_prob = model.predict_proba(X_test_sc)[:, 1] if hasattr(model, 'predict_proba') else None

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    roc  = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan

    new_results[name] = {
        'Accuracy':  round(acc*100, 2),
        'Precision': round(prec*100, 2),
        'Recall':    round(rec*100, 2),
        'F1 Score':  round(f1*100, 2),
        'ROC-AUC':   round(roc*100, 2) if not np.isnan(roc) else 'N/A',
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
    if not np.isnan(roc): print(f"  ROC-AUC  : {roc*100:.2f}%")
    print(f"  Train:{train_time:.1f}s  Pred:{pred_time:.4f}s")
    print(classification_report(y_test, y_pred, target_names=['BENIGN','ATTACK']))

    joblib.dump(model, MODELS / f"{name.replace(' ','_')}.pkl")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['BENIGN','ATTACK'], yticklabels=['BENIGN','ATTACK'])
    ax.set_title(f'Confusion Matrix – {name}')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.tight_layout()
    fig.savefig(RESULTS / f"cm_{name.replace(' ','_')}.png", dpi=150)
    plt.close()

# ── Merge & save ─────────────────────────────────────────────────────────────
all_results = {**existing, **new_results}
results_df = pd.DataFrame(all_results).T
results_df.index.name = 'Model'

print("\n" + "="*70)
print("FULL ALGORITHM COMPARISON")
print("="*70)
print(results_df.to_string())
results_df.to_csv(RESULTS / 'model_comparison.csv')
print("\nSaved: results/model_comparison.csv")

# ── Comparison bar chart ──────────────────────────────────────────────────────
metrics = ['Accuracy','Precision','Recall','F1 Score']
plot_df = results_df[metrics].apply(pd.to_numeric, errors='coerce')

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
axes = axes.flatten()
palette = plt.cm.Set2(np.linspace(0, 1, len(plot_df)))

for i, metric in enumerate(metrics):
    ax = axes[i]
    vals = plot_df[metric].sort_values(ascending=False)
    bars = ax.bar(range(len(vals)), vals.values, color=palette)
    ax.set_title(metric, fontsize=13, fontweight='bold')
    ax.set_ylabel('%')
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(vals.index, rotation=35, ha='right', fontsize=9)
    ax.set_ylim([max(0, vals.min()-5), 100])
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

plt.suptitle('Algorithm Comparison – NIDS (CICIDS2017 Binary)', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig(RESULTS / 'algorithm_comparison.png', dpi=150)
plt.close()
print("Saved: results/algorithm_comparison.png")

# ── ROC with existing DT/RF + new models ─────────────────────────────────────
# Re-compute ROC for LR, DT, RF quickly
existing_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    'Decision Tree':       DecisionTreeClassifier(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
}
print("\nRecomputing ROC for base models (fast)...")
for mname, m in existing_models.items():
    m.fit(X_train_sc, y_train)
    yp = m.predict_proba(X_test_sc)[:,1]
    fpr, tpr, _ = roc_curve(y_test, yp)
    roc_data[mname] = (fpr, tpr, roc_auc_score(y_test, yp))

fig, ax = plt.subplots(figsize=(10, 7))
for mname, (fpr, tpr, rval) in roc_data.items():
    ax.plot(fpr, tpr, lw=1.8, label=f'{mname} (AUC={rval:.4f})')
ax.plot([0,1],[0,1],'k--',lw=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
plt.tight_layout()
fig.savefig(RESULTS / 'roc_curves.png', dpi=150)
plt.close()
print("Saved: results/roc_curves.png")

# ── Best model ────────────────────────────────────────────────────────────────
f1s = pd.to_numeric(results_df['F1 Score'], errors='coerce')
best = f1s.idxmax()
print(f"\n✓ Best model by F1 Score: {best}  ({f1s[best]:.2f}%)")
print("\n✓ All done! Check the 'results/' folder for plots and CSV.")
