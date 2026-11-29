"""
NIDS-ML Full Pipeline - All Algorithms Comparison
===================================================
Dataset : cicids2017_binary_balanced.csv  (851,388 rows, balanced 50/50)
Target  : Attack_Binary  (0=BENIGN, 1=ATTACK)
Models  : Logistic Regression, Decision Tree, Random Forest,
          KNN, Naive Bayes, Gradient Boosting, XGBoost
"""

import warnings, time, sys, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
warnings.filterwarnings('ignore')

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# -- Paths --------------------------------------------------------------------
BASE    = Path(__file__).resolve().parent
DATA    = BASE / 'cicids2017_binary_balanced.csv'
RESULTS = BASE / 'results'
MODELS  = BASE / 'models'
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# -- Imports ------------------------------------------------------------------
from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import StandardScaler
from sklearn.feature_selection  import SelectKBest, f_classif
from sklearn.metrics            import (accuracy_score, precision_score,
                                        recall_score, f1_score, roc_auc_score,
                                        confusion_matrix, classification_report,
                                        roc_curve)
from sklearn.linear_model       import LogisticRegression
from sklearn.tree               import DecisionTreeClassifier
from sklearn.ensemble           import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors          import KNeighborsClassifier
from sklearn.naive_bayes        import GaussianNB
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost not available, skipping.")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 1 - LOAD DATASET")
print("="*65)
t0 = time.time()
df = pd.read_csv(DATA)
print(f"  Shape      : {df.shape}")
print(f"  Load time  : {time.time()-t0:.1f}s")
print(f"  Target dist:\n{df['Attack_Binary'].value_counts().to_string()}")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 2 - PREPROCESSING")
print("="*65)
TARGET = 'Attack_Binary'
X = df.drop(columns=[TARGET]).select_dtypes(include=[np.number])
y = df[TARGET].astype(int).values

# Clean infinities / NaN
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.median(), inplace=True)

# Drop zero-variance
zv = X.columns[X.var() == 0].tolist()
if zv:
    X.drop(columns=zv, inplace=True)
    print(f"  Dropped zero-variance: {zv}")
print(f"  Features after cleaning : {X.shape[1]}")
print(f"  Missing values remaining: {X.isnull().sum().sum()}")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 3 - FEATURE SELECTION  (ANOVA F-score, top 20)")
print("="*65)
sel = SelectKBest(f_classif, k=20)
X_sel = sel.fit_transform(X, y)
feat_names = X.columns[sel.get_support()].tolist()
feat_scores = sel.scores_[sel.get_support()]

print("  Selected features:")
for fn, fs in sorted(zip(feat_names, feat_scores), key=lambda x: -x[1]):
    print(f"    {fn:<40}  F={fs:.1f}")

# Feature importance bar chart
fig, ax = plt.subplots(figsize=(10, 7))
s = pd.Series(feat_scores, index=feat_names).sort_values()
s.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Top-20 Features - ANOVA F-score', fontsize=13, fontweight='bold')
ax.set_xlabel('F-score')
plt.tight_layout()
fig.savefig(RESULTS / 'feature_importance.png', dpi=150)
plt.close()

# Correlation heatmap of selected features
corr = pd.DataFrame(X_sel, columns=feat_names).corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap='coolwarm', center=0, linewidths=0.3, ax=ax,
            xticklabels=True, yticklabels=True)
ax.set_title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')
plt.tight_layout()
fig.savefig(RESULTS / 'correlation_heatmap.png', dpi=150)
plt.close()

# ==============================================================================
print("\n" + "="*65)
print(" STEP 4 - TRAIN / TEST SPLIT  (80/20 stratified)")
print("="*65)
X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y, test_size=0.2, random_state=42, stratify=y)
y_train = np.array(y_train)
y_test  = np.array(y_test)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)
joblib.dump(scaler, MODELS / 'scaler.pkl')

print(f"  Train size : {Xtr.shape}")
print(f"  Test  size : {Xte.shape}")
print(f"  Train dist : BENIGN={np.sum(y_train==0):,}  ATTACK={np.sum(y_train==1):,}")
print(f"  Test  dist : BENIGN={np.sum(y_test==0):,}   ATTACK={np.sum(y_test==1):,}")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 5 - TRAIN & EVALUATE ALL MODELS")
print("="*65)

# KNN uses a 50K subsample of train set for speed
KNN_N = 50000
rng   = np.random.RandomState(42)
kidx  = rng.choice(len(Xtr), KNN_N, replace=False)

MODEL_DEFS = {
    'Logistic Regression': (LogisticRegression(max_iter=1000, C=1.0, random_state=42, n_jobs=-1),
                            Xtr, y_train),
    'Decision Tree':       (DecisionTreeClassifier(max_depth=20, random_state=42),
                            Xtr, y_train),
    'Random Forest':       (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                            Xtr, y_train),
    'KNN (50k sample)':    (KNeighborsClassifier(n_neighbors=5, n_jobs=-1, algorithm='ball_tree'),
                            Xtr[kidx], y_train[kidx]),
    'Naive Bayes':         (GaussianNB(),
                            Xtr, y_train),
    'Gradient Boosting':   (GradientBoostingClassifier(n_estimators=80, max_depth=4,
                                                       subsample=0.5, random_state=42),
                            Xtr, y_train),
}
if HAS_XGB:
    MODEL_DEFS['XGBoost'] = (
        XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                      random_state=42, n_jobs=-1, eval_metric='logloss', verbosity=0),
        Xtr, y_train
    )

results  = {}
roc_data = {}

for name, (model, Xt, yt) in MODEL_DEFS.items():
    print(f"\n{'-'*55}")
    print(f"  Model : {name}")
    print(f"{'-'*55}")

    t0 = time.time()
    model.fit(Xt, yt)
    tr_t = time.time() - t0

    t0 = time.time()
    yp  = model.predict(Xte)
    pr_t = time.time() - t0

    yprob = model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else None

    acc  = accuracy_score(y_test, yp)
    prec = precision_score(y_test, yp, zero_division=0)
    rec  = recall_score(y_test, yp, zero_division=0)
    f1   = f1_score(y_test, yp, zero_division=0)
    roc  = roc_auc_score(y_test, yprob) if yprob is not None else np.nan

    results[name] = dict(
        Accuracy  = round(acc*100, 2),
        Precision = round(prec*100, 2),
        Recall    = round(rec*100, 2),
        F1_Score  = round(f1*100, 2),
        ROC_AUC   = round(roc*100, 2) if not np.isnan(roc) else np.nan,
        Train_s   = round(tr_t, 2),
        Pred_s    = round(pr_t, 4),
    )

    if yprob is not None:
        fpr, tpr, _ = roc_curve(y_test, yprob)
        roc_data[name] = (fpr, tpr, roc)

    print(f"  Accuracy   : {acc*100:.2f}%")
    print(f"  Precision  : {prec*100:.2f}%")
    print(f"  Recall     : {rec*100:.2f}%")
    print(f"  F1-Score   : {f1*100:.2f}%")
    print(f"  ROC-AUC    : {roc*100:.2f}%" if not np.isnan(roc) else "  ROC-AUC    : N/A")
    print(f"  Train time : {tr_t:.2f}s   Predict time: {pr_t:.4f}s")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, yp, target_names=['BENIGN','ATTACK']))

    # Save model
    joblib.dump(model, MODELS / f"{name.replace(' ','_').replace('(','').replace(')','')}.pkl")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, yp)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['BENIGN','ATTACK'], yticklabels=['BENIGN','ATTACK'])
    ax.set_title(f'Confusion Matrix - {name}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.tight_layout()
    fig.savefig(RESULTS / f"cm_{name.replace(' ','_').replace('(','').replace(')','')}.png", dpi=150)
    plt.close()

# ==============================================================================
print("\n" + "="*65)
print(" STEP 6 - RESULTS SUMMARY TABLE")
print("="*65)

rdf = pd.DataFrame(results).T
rdf.index.name = 'Model'
rdf.columns    = ['Accuracy%','Precision%','Recall%','F1%','ROC-AUC%','Train(s)','Pred(s)']
print(rdf.to_string())
rdf.to_csv(RESULTS / 'model_comparison.csv')
print("\n  Saved: results/model_comparison.csv")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 7 - PLOTS")
print("="*65)

# 1. Side-by-side metric comparison
metrics4 = ['Accuracy%','Precision%','Recall%','F1%']
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
axes = axes.flatten()
palette = plt.cm.tab10(np.linspace(0, 0.9, len(rdf)))

for i, m in enumerate(metrics4):
    ax  = axes[i]
    vals = rdf[m].sort_values(ascending=False)
    bars = ax.bar(range(len(vals)), vals.values, color=palette)
    ax.set_title(m, fontsize=13, fontweight='bold')
    ax.set_ylabel('%')
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(vals.index, rotation=35, ha='right', fontsize=8)
    mn = vals.min()
    ax.set_ylim([max(0, mn-5), 100.5])
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.15,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=7.5)

plt.suptitle('Algorithm Comparison - NIDS CICIDS2017 (Binary Classification)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(RESULTS / 'algorithm_comparison.png', dpi=150)
plt.close()
print("  Saved: results/algorithm_comparison.png")

# 2. ROC curves
fig, ax = plt.subplots(figsize=(10, 7))
colors  = plt.cm.tab10(np.linspace(0, 0.9, len(roc_data)))
for (mname, (fpr, tpr, rv)), col in zip(roc_data.items(), colors):
    ax.plot(fpr, tpr, lw=2, color=col, label=f'{mname}  (AUC={rv:.4f})')
ax.plot([0,1],[0,1],'k--',lw=1,label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=8)
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
plt.tight_layout()
fig.savefig(RESULTS / 'roc_curves.png', dpi=150)
plt.close()
print("  Saved: results/roc_curves.png")

# 3. Radar / spider chart
from matplotlib.patches import FancyArrowPatch
categories = ['Accuracy%','Precision%','Recall%','F1%','ROC-AUC%']
plot_rdf = rdf[categories].copy()
# fill NaN with 0
plot_rdf.fillna(0, inplace=True)

N   = len(categories)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
colors2 = plt.cm.tab10(np.linspace(0, 0.9, len(plot_rdf)))
for (mname, row), col in zip(plot_rdf.iterrows(), colors2):
    vals = row.tolist() + [row.tolist()[0]]
    ax.plot(angles, vals, lw=2, color=col, label=mname)
    ax.fill(angles, vals, alpha=0.07, color=col)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylim(80, 101)
ax.set_title('Algorithm Performance Radar', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)
plt.tight_layout()
fig.savefig(RESULTS / 'radar_chart.png', dpi=150)
plt.close()
print("  Saved: results/radar_chart.png")

# 4. Training time bar
fig, ax = plt.subplots(figsize=(10, 5))
tt = rdf['Train(s)'].sort_values(ascending=False)
bars = ax.bar(tt.index, tt.values, color=plt.cm.Oranges(np.linspace(0.4, 0.9, len(tt))))
ax.set_title('Training Time per Model', fontsize=13, fontweight='bold')
ax.set_ylabel('Seconds')
ax.set_xticklabels(tt.index, rotation=35, ha='right', fontsize=9)
for bar, val in zip(bars, tt.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{val:.1f}s', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
fig.savefig(RESULTS / 'training_time.png', dpi=150)
plt.close()
print("  Saved: results/training_time.png")

# ==============================================================================
print("\n" + "="*65)
print(" STEP 8 - BEST MODEL")
print("="*65)
f1s  = rdf['F1%'].astype(float)
best = f1s.idxmax()
print(f"\n  >>> Best model by F1-Score : {best}  ({f1s[best]:.2f}%)")
print(f"     Accuracy  : {rdf.loc[best,'Accuracy%']:.2f}%")
print(f"     ROC-AUC   : {rdf.loc[best,'ROC-AUC%']:.2f}%")
print(f"     Train time: {rdf.loc[best,'Train(s)']:.2f}s")

print("\n" + "="*65)
print(" ✓  PIPELINE COMPLETE")
print("="*65)
print("  Output files in  results/")
print("    feature_importance.png")
print("    correlation_heatmap.png")
print("    algorithm_comparison.png")
print("    roc_curves.png")
print("    radar_chart.png")
print("    training_time.png")
print("    cm_<model>.png   (one per model)")
print("    model_comparison.csv")
