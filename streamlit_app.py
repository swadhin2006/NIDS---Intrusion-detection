"""
NIDS-ML Streamlit Dashboard
Run: python -m streamlit run streamlit_app.py
"""
import sys, io, warnings
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIDS-ML Dashboard",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE    = Path(__file__).resolve().parent
RESULTS = BASE / "results"

# ── Custom Dark Theme CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0d1117;}
.block-container{padding:1.5rem 2.5rem 2rem !important;}
section[data-testid="stSidebar"]{background:#161b22 !important;border-right:1px solid #30363d;}
.stTabs [data-baseweb="tab-list"]{background:#161b22;border-radius:10px;padding:4px;gap:4px;}
.stTabs [data-baseweb="tab"]{color:#8b949e;border-radius:7px;font-weight:600;font-size:0.88rem;}
.stTabs [aria-selected="true"]{background:#1f6feb !important;color:white !important;}
footer{visibility:hidden;}
#MainMenu{visibility:hidden;}
.metric-card{background:linear-gradient(135deg,#161b22,#1c2128);border:1px solid #30363d;
  border-radius:14px;padding:1.3rem 1.5rem;text-align:center;margin-bottom:.5rem;}
.metric-card:hover{border-color:#1f6feb;}
.mc-label{color:#8b949e;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;}
.mc-value{color:#58a6ff;font-size:2rem;font-weight:800;margin:.2rem 0;}
.mc-delta{color:#3fb950;font-size:.8rem;font-weight:600;}
.sec-hdr{background:linear-gradient(90deg,rgba(31,111,235,.12),transparent);
  border-left:3px solid #1f6feb;padding:.55rem 1rem;border-radius:0 8px 8px 0;
  margin:1.5rem 0 1rem;color:#c9d1d9;font-size:1rem;font-weight:700;}
.best-pill{background:linear-gradient(135deg,#238636,#2ea043);color:#fff;border-radius:20px;
  padding:.25rem .9rem;font-size:.75rem;font-weight:700;display:inline-block;}
div[data-testid="metric-container"]{background:#161b22;border:1px solid #30363d;
  border-radius:10px;padding:.8rem 1rem;}
div[data-testid="metric-container"] label{color:#8b949e !important;font-size:.78rem !important;}
div[data-testid="metric-container"] div[data-testid="stMetricValue"]{color:#58a6ff !important;font-size:1.6rem !important;}
</style>
""", unsafe_allow_html=True)

# ── Load Results ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(RESULTS / "model_comparison.csv")
    df.columns = df.columns.str.strip()
    # Normalise column names (handle both old and new formats)
    rename = {
        "Accuracy%":  "Accuracy",
        "Precision%": "Precision",
        "Recall%":    "Recall",
        "F1%":        "F1 Score",
        "ROC-AUC%":   "ROC-AUC",
        "Train(s)":   "Train_s",
        "Pred(s)":    "Pred_s",
        "Accuracy":   "Accuracy",
        "Precision":  "Precision",
        "Recall":     "Recall",
        "F1 Score":   "F1 Score",
        "ROC-AUC":    "ROC-AUC",
        "Train Time (s)": "Train_s",
        "Pred Time (s)":  "Pred_s",
    }
    df.rename(columns={c: rename[c] for c in df.columns if c in rename}, inplace=True)
    df["Model"] = df["Model"].str.strip()
    df.set_index("Model", inplace=True)
    for col in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC","Train_s","Pred_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

df = load_data()
models   = df.index.tolist()
BEST     = df["F1 Score"].idxmax()

PALETTE = ["#58a6ff","#3fb950","#f78166","#d2a8ff","#ffa657","#79c0ff","#56d364"]
# rgba versions for semi-transparent fills (Plotly only accepts rgba, not 8-digit hex)
PALETTE_RGBA = [
    "rgba(88,166,255,0.5)",
    "rgba(63,185,80,0.5)",
    "rgba(247,129,102,0.5)",
    "rgba(210,168,255,0.5)",
    "rgba(255,166,87,0.5)",
    "rgba(121,192,255,0.5)",
    "rgba(86,211,100,0.5)",
]
PALETTE_FILL = [   # lighter fill for radar
    "rgba(88,166,255,0.1)",
    "rgba(63,185,80,0.1)",
    "rgba(247,129,102,0.1)",
    "rgba(210,168,255,0.1)",
    "rgba(255,166,87,0.1)",
    "rgba(121,192,255,0.1)",
    "rgba(86,211,100,0.1)",
]
COLOR_MAP = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
    font=dict(color="#c9d1d9", family="Inter"),
    margin=dict(l=20, r=20, t=30, b=20),
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## NIDS-ML")
    st.markdown("**Network Intrusion Detection**")
    st.divider()
    st.markdown("**Dataset Info**")
    st.metric("Samples", "851,388")
    st.metric("Features Selected", "20")
    st.metric("Train / Test", "80% / 20%")
    st.divider()
    st.markdown("**Models**")
    for m in models:
        tag = " 🏆" if m == BEST else ""
        st.markdown(f"{'🟢' if m == BEST else '🔵'} {m}{tag}")
    st.divider()
    st.success(f"**Best:** {BEST}\n\nF1: {df.loc[BEST,'F1 Score']:.2f}%")

# ── Header ────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([4, 1])
with c1:
    st.markdown("## NIDS-ML · Algorithm Comparison Dashboard")
    st.caption("CICIDS 2017 · Binary Classification · 7 ML Algorithms · 851,388 Samples")
with c2:
    st.markdown(f"<div style='padding-top:1rem;text-align:right'><span class='best-pill'>Best: {BEST}</span></div>",
                unsafe_allow_html=True)

st.divider()

# ── KPI Row ───────────────────────────────────────────────────────────────────
k1,k2,k3,k4,k5,k6 = st.columns(6)
kpis = [
    ("Samples",      "851,388",                   "Balanced 50/50"),
    ("Models",       str(len(models)),             "Algorithms trained"),
    ("Best Accuracy",f"{df['Accuracy'].max():.2f}%", BEST),
    ("Best F1",      f"{df['F1 Score'].max():.2f}%", BEST),
    ("Best AUC",     f"{df['ROC-AUC'].max():.2f}%",  df['ROC-AUC'].idxmax()),
    ("Fastest",      f"{df['Train_s'].min():.1f}s",  df['Train_s'].idxmin()),
]
for col, (lbl, val, sub) in zip([k1,k2,k3,k4,k5,k6], kpis):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
          <div class='mc-label'>{lbl}</div>
          <div class='mc-value'>{val}</div>
          <div class='mc-delta'>{sub}</div>
        </div>""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5 = st.tabs([
    "📊 Results Table",
    "📈 Bar Charts",
    "🕸️ Radar & Scatter",
    "🔥 Confusion Matrices",
    "📉 ROC & Features",
])

# ═══════════════════════════════ TAB 1 — TABLE ════════════════════════════════
with t1:
    st.markdown("<div class='sec-hdr'>Full Algorithm Comparison</div>", unsafe_allow_html=True)

    display_df = df[["Accuracy","Precision","Recall","F1 Score","ROC-AUC","Train_s","Pred_s"]].copy()
    display_df.columns = ["Accuracy %","Precision %","Recall %","F1-Score %","ROC-AUC %","Train (s)","Pred (s)"]

    # Plotly table
    cell_colors = []
    for col in display_df.columns:
        row_colors = []
        for m in display_df.index:
            if m == BEST:
                row_colors.append("#1a2f1e")
            else:
                row_colors.append("#0d1117")
        cell_colors.append(row_colors)

    fig_tbl = go.Figure(go.Table(
        columnwidth=[200,100,100,100,110,110,90,90],
        header=dict(
            values=["<b>Model</b>"] + [f"<b>{c}</b>" for c in display_df.columns],
            fill_color="#161b22",
            font=dict(color="#58a6ff", size=12),
            align="center", height=38,
            line_color="#30363d",
        ),
        cells=dict(
            values=[
                [("🏆 " if m == BEST else "") + m for m in display_df.index],
                *[display_df[c].round(2).tolist() for c in display_df.columns],
            ],
            fill_color=["#1a2f1e" if m == BEST else "#0d1117" for m in display_df.index],
            font=dict(
                color=["#3fb950" if m == BEST else "#c9d1d9" for m in display_df.index],
                size=12,
            ),
            align="center", height=34,
            line_color="#21262d",
        )
    ))
    fig_tbl.update_layout(**PLOTLY_LAYOUT, height=320)
    st.plotly_chart(fig_tbl, use_container_width=True)

    # Rank by each metric
    st.markdown("<div class='sec-hdr'>Rankings by Metric</div>", unsafe_allow_html=True)
    r1,r2,r3,r4 = st.columns(4)
    for col, metric in zip([r1,r2,r3,r4], ["F1-Score %","Accuracy %","ROC-AUC %","Precision %"]):
        with col:
            ranked = display_df[metric].sort_values(ascending=False).reset_index()
            ranked.columns = ["Model", metric]
            ranked.index = ranked.index + 1
            ranked[metric] = ranked[metric].map(lambda x: f"{x:.2f}%")
            st.markdown(f"**{metric}**")
            st.dataframe(ranked, use_container_width=True)

# ════════════════════════════ TAB 2 — BAR CHARTS ══════════════════════════════
with t2:
    bc1, bc2 = st.columns(2)
    with bc1:
        st.markdown("<div class='sec-hdr'>Accuracy</div>", unsafe_allow_html=True)
        s = df["Accuracy"].sort_values()
        fig = go.Figure(go.Bar(
            x=s.values, y=s.index, orientation="h",
            marker=dict(color=[COLOR_MAP[m] for m in s.index],
                        line=dict(color="#30363d",width=.5)),
            text=[f"{v:.2f}%" for v in s.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=11),
        ))
        fig.update_layout(**PLOTLY_LAYOUT,
            xaxis=dict(range=[70,102],gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(color="#c9d1d9"), height=330)
        st.plotly_chart(fig, use_container_width=True)

    with bc2:
        st.markdown("<div class='sec-hdr'>F1-Score</div>", unsafe_allow_html=True)
        s = df["F1 Score"].sort_values()
        fig = go.Figure(go.Bar(
            x=s.values, y=s.index, orientation="h",
            marker=dict(color=[COLOR_MAP[m] for m in s.index],
                        line=dict(color="#30363d",width=.5)),
            text=[f"{v:.2f}%" for v in s.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=11),
        ))
        fig.update_layout(**PLOTLY_LAYOUT,
            xaxis=dict(range=[60,102],gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(color="#c9d1d9"), height=330)
        st.plotly_chart(fig, use_container_width=True)

    # Grouped all metrics
    st.markdown("<div class='sec-hdr'>All Metrics — Grouped Bar</div>", unsafe_allow_html=True)
    metric_cols = ["Accuracy","Precision","Recall","F1 Score"]
    metric_colors = ["#58a6ff","#3fb950","#ffa657","#d2a8ff"]
    metric_rgba   = [
        "rgba(88,166,255,0.75)",
        "rgba(63,185,80,0.75)",
        "rgba(255,166,87,0.75)",
        "rgba(210,168,255,0.75)",
    ]
    fig_grp = go.Figure()
    for mc, clr, rgba in zip(metric_cols, metric_colors, metric_rgba):
        fig_grp.add_trace(go.Bar(
            name=mc, x=models, y=df[mc].values,
            marker_color=rgba,
            marker_line_color=clr, marker_line_width=1.5,
            text=[f"{v:.1f}%" for v in df[mc].values],
            textposition="outside", textfont=dict(size=9),
        ))
    fig_grp.update_layout(
        **PLOTLY_LAYOUT, barmode="group",
        xaxis=dict(gridcolor="#21262d", color="#8b949e", tickangle=-25),
        yaxis=dict(gridcolor="#21262d", color="#8b949e", range=[55,105]),
        legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9"),
                    orientation="h",yanchor="bottom",y=1,xanchor="right",x=1),
        height=420,
    )
    st.plotly_chart(fig_grp, use_container_width=True)

    # Training time
    bc3, bc4 = st.columns(2)
    with bc3:
        st.markdown("<div class='sec-hdr'>Training Time (s)</div>", unsafe_allow_html=True)
        s = df["Train_s"].sort_values(ascending=False)
        fig = go.Figure(go.Bar(
            x=s.index, y=s.values,
            marker=dict(color=[COLOR_MAP[m] for m in s.index]),
            text=[f"{v:.1f}s" for v in s.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=10),
        ))
        fig.update_layout(**PLOTLY_LAYOUT,
            xaxis=dict(color="#8b949e",gridcolor="#21262d",tickangle=-30),
            yaxis=dict(color="#8b949e",gridcolor="#21262d"),
            height=320)
        st.plotly_chart(fig, use_container_width=True)

    with bc4:
        st.markdown("<div class='sec-hdr'>Prediction Time (s, 170K samples)</div>", unsafe_allow_html=True)
        s2 = df["Pred_s"].sort_values(ascending=False)
        fig2 = go.Figure(go.Bar(
            x=s2.index, y=s2.values,
            marker=dict(color=[COLOR_MAP[m] for m in s2.index]),
            text=[f"{v:.2f}s" for v in s2.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=10),
        ))
        fig2.update_layout(**PLOTLY_LAYOUT,
            xaxis=dict(color="#8b949e",gridcolor="#21262d",tickangle=-30),
            yaxis=dict(color="#8b949e",gridcolor="#21262d"),
            height=320)
        st.plotly_chart(fig2, use_container_width=True)

# ════════════════════════ TAB 3 — RADAR & SCATTER ════════════════════════════
with t3:
    rc1, rc2 = st.columns([1.1, 1])

    with rc1:
        st.markdown("<div class='sec-hdr'>Radar Chart — Multi-Metric</div>", unsafe_allow_html=True)
        radar_metrics = ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"]
        fig_radar = go.Figure()
        for i, m in enumerate(models):
            vals = df.loc[m, radar_metrics].tolist()
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=radar_metrics + [radar_metrics[0]],
                fill="toself", name=m,
                line=dict(color=PALETTE[i], width=2.5),
                fillcolor=PALETTE_FILL[i], opacity=0.9,
            ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#161b22",
                radialaxis=dict(visible=True, range=[60,101],
                               color="#8b949e", gridcolor="#30363d"),
                angularaxis=dict(color="#c9d1d9", linecolor="#30363d"),
            ),
            paper_bgcolor="#0d1117",
            font=dict(color="#c9d1d9", family="Inter"),
            legend=dict(bgcolor="#161b22", font=dict(color="#c9d1d9",size=10),
                       orientation="v", x=1.02),
            margin=dict(l=30,r=120,t=30,b=30), height=460,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with rc2:
        st.markdown("<div class='sec-hdr'>F1 vs Accuracy Scatter</div>", unsafe_allow_html=True)
        fig_sc = go.Figure()
        for i, m in enumerate(models):
            fig_sc.add_trace(go.Scatter(
                x=[df.loc[m,"Accuracy"]], y=[df.loc[m,"F1 Score"]],
                mode="markers+text",
                marker=dict(size=16, color=PALETTE[i],
                           line=dict(color="white",width=1.5)),
                text=[m.split()[0]], textposition="top center",
                textfont=dict(size=10, color="#c9d1d9"),
                name=m,
            ))
        fig_sc.update_layout(
            **PLOTLY_LAYOUT,
            xaxis=dict(title="Accuracy %", range=[70,101],
                      gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(title="F1-Score %", range=[65,101],
                      gridcolor="#21262d",color="#8b949e"),
            showlegend=False, height=460,
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    # ROC-AUC comparison bar
    st.markdown("<div class='sec-hdr'>ROC-AUC Score Comparison</div>", unsafe_allow_html=True)
    s_auc = df["ROC-AUC"].sort_values(ascending=True)
    fig_auc = go.Figure(go.Bar(
        x=s_auc.values, y=s_auc.index, orientation="h",
        marker=dict(
            color=s_auc.values,
            colorscale=[[0,"#1f4068"],[0.5,"#1f6feb"],[1,"#58a6ff"]],
            line=dict(color="#30363d",width=.5),
            showscale=True,
            colorbar=dict(tickcolor="#8b949e",tickfont=dict(color="#8b949e"))
        ),
        text=[f"{v:.2f}%" for v in s_auc.values],
        textposition="outside", textfont=dict(color="#c9d1d9",size=11),
    ))
    fig_auc.update_layout(**PLOTLY_LAYOUT,
        xaxis=dict(range=[78,101],gridcolor="#21262d",color="#8b949e"),
        yaxis=dict(color="#c9d1d9"), height=320)
    st.plotly_chart(fig_auc, use_container_width=True)

# ════════════════════════ TAB 4 — CONFUSION MATRICES ═════════════════════════
with t4:
    st.markdown("<div class='sec-hdr'>Confusion Matrices — All 7 Models</div>", unsafe_allow_html=True)

    per_class = 85139  # balanced test set

    rows = [models[:4], models[4:]]
    for row in rows:
        cols = st.columns(len(row))
        for col, m in zip(cols, row):
            with col:
                prec_v = df.loc[m,"Precision"] / 100
                rec_v  = df.loc[m,"Recall"] / 100
                TP = int(round(rec_v * per_class))
                FN = per_class - TP
                FP = int(round(TP * (1 - prec_v) / prec_v)) if prec_v > 0 else 0
                TN = per_class - FP

                z    = [[TN, FP],[FN, TP]]
                text = [[f"{TN:,}", f"{FP:,}"],[f"{FN:,}",f"{TP:,}"]]
                anno = [["TN","FP"],["FN","TP"]]

                fig_cm = make_subplots(rows=1, cols=1)
                fig_cm.add_trace(go.Heatmap(
                    z=z,
                    x=["Pred: BENIGN","Pred: ATTACK"],
                    y=["Act: BENIGN", "Act: ATTACK"],
                    text=[[f"<b>{v}</b><br><sub>{a}</sub>"
                           for v,a in zip(tr,ar)] for tr,ar in zip(text,anno)],
                    texttemplate="%{text}",
                    textfont=dict(size=11,color="white"),
                    colorscale=[
                        [0.0,"#0d2b1a"],[0.3,"#163d28"],
                        [0.5,"#1f6feb"],[1.0,"#58a6ff"]
                    ],
                    showscale=False,
                    hovertemplate="%{text}<extra></extra>",
                ))
                acc_v = df.loc[m,"Accuracy"]
                f1_v  = df.loc[m,"F1 Score"]
                fig_cm.update_layout(
                    title=dict(
                        text=f"<b>{m}</b><br><sup>Acc {acc_v:.1f}% · F1 {f1_v:.1f}%</sup>",
                        font=dict(size=12,color="#c9d1d9")
                    ),
                    paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                    xaxis=dict(color="#8b949e",side="bottom",
                              tickfont=dict(size=10)),
                    yaxis=dict(color="#8b949e",tickfont=dict(size=10)),
                    margin=dict(l=5,r=5,t=65,b=5),
                    height=240,
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    # Also show saved PNG confusion matrices
    st.markdown("<div class='sec-hdr'>Saved Plots</div>", unsafe_allow_html=True)
    img_names = {
        "Logistic Regression": "cm_Logistic_Regression.png",
        "Decision Tree":       "cm_Decision_Tree.png",
        "Random Forest":       "cm_Random_Forest.png",
        "KNN":                 "cm_KNN.png",
        "Naive Bayes":         "cm_Naive_Bayes.png",
        "Gradient Boosting":   "cm_Gradient_Boosting.png",
        "XGBoost":             "cm_XGBoost.png",
    }
    img_cols = st.columns(4)
    for i, (mname, fname) in enumerate(img_names.items()):
        p = RESULTS / fname
        if p.exists():
            with img_cols[i % 4]:
                st.image(str(p), caption=mname, use_container_width=True)

# ════════════════════════ TAB 5 — ROC & FEATURES ═════════════════════════════
with t5:
    # ROC image
    st.markdown("<div class='sec-hdr'>ROC Curves (Saved from Pipeline)</div>",
                unsafe_allow_html=True)
    rp = RESULTS / "roc_curves.png"
    if rp.exists():
        st.image(str(rp), use_container_width=True)

    # Other saved plots
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("<div class='sec-hdr'>Algorithm Comparison (Saved)</div>",
                    unsafe_allow_html=True)
        ap = RESULTS / "algorithm_comparison.png"
        if ap.exists():
            st.image(str(ap), use_container_width=True)

    with p2:
        st.markdown("<div class='sec-hdr'>Training Time (Saved)</div>",
                    unsafe_allow_html=True)
        tp = RESULTS / "training_time.png"
        if tp.exists():
            st.image(str(tp), use_container_width=True)

    p3, p4 = st.columns(2)
    with p3:
        st.markdown("<div class='sec-hdr'>Feature Importance (Saved)</div>",
                    unsafe_allow_html=True)
        fp = RESULTS / "feature_importance.png"
        if fp.exists():
            st.image(str(fp), use_container_width=True)

    with p4:
        st.markdown("<div class='sec-hdr'>Correlation Heatmap (Saved)</div>",
                    unsafe_allow_html=True)
        cp = RESULTS / "correlation_heatmap.png"
        if cp.exists():
            st.image(str(cp), use_container_width=True)

    # Interactive feature importance
    st.markdown("<div class='sec-hdr'>Feature Importances — Interactive</div>",
                unsafe_allow_html=True)
    features = {
        "Bwd Packet Length Mean":358307,"Bwd Packet Length Std":344294,
        "Bwd Packet Length Max":342567,"Packet Length Std":323976,
        "Max Packet Length":309349,"Packet Length Mean":285605,
        "Average Packet Size":278369,"Packet Length Variance":232889,
        "Fwd IAT Std":220895,"Idle Max":207491,"Flow IAT Max":206297,
        "Fwd IAT Max":205884,"Idle Mean":199589,"Min Packet Length":187685,
        "Idle Min":184015,"Bwd Packet Length Min":183674,
        "Flow IAT Std":177458,"Fwd IAT Total":98714,
        "Flow Duration":98377,"Flow IAT Mean":61665,
    }
    feat_df = pd.DataFrame(list(features.items()), columns=["Feature","F-Score"])
    feat_df  = feat_df.sort_values("F-Score")
    fig_feat = go.Figure(go.Bar(
        x=feat_df["F-Score"], y=feat_df["Feature"],
        orientation="h",
        marker=dict(
            color=feat_df["F-Score"],
            colorscale="Blues", showscale=False,
        ),
        text=[f"{v:,.0f}" for v in feat_df["F-Score"]],
        textposition="outside",
        textfont=dict(color="#c9d1d9",size=10),
    ))
    fig_feat.update_layout(
        **PLOTLY_LAYOUT,
        xaxis=dict(gridcolor="#21262d",color="#8b949e"),
        yaxis=dict(color="#c9d1d9",tickfont=dict(size=11)),
        margin=dict(l=10,r=80,t=20,b=10),
        height=580,
    )
    st.plotly_chart(fig_feat, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center;color:#484f58;font-size:.8rem;padding:.5rem;'>
NIDS-ML Dashboard &nbsp;·&nbsp; CICIDS 2017 Binary Dataset &nbsp;·&nbsp;
7 ML Algorithms &nbsp;·&nbsp; 851,388 Samples &nbsp;·&nbsp;
Best Model: <b style='color:#3fb950'>Random Forest (F1: 99.51%)</b>
</div>
""", unsafe_allow_html=True)
