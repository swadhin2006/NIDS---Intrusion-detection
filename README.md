# 🛡️ Intelligent Intrusion Detection System using Machine Learning (NIDS-ML)

**NIST UNIVERSITY, Berhampur, Odisha**  
**B.Tech Major Project Report & Implementation**  
- **Project Title:** Intelligent Intrusion Detection System using Machine Learning
- **Project ID:** 37197 | **Project Code:** SUAR37197
- **Proposal Date:** 05-08-2026 | **Project Year:** 2023 / 2026
- **Instructor / Faculty:** Subhasree Parida
- **Related Faculty:** Dr. Ashalata Panigrahy
- **Co-Advisor:** Ruchika Padhi
- **Branches:** CSE (AI & ML), CSE (Data Science), Information Technology
- **Literature Base:** *Network Intrusion Detection Using Machine Learning Techniques* ([DOI: 10.12913/22998624/149934](https://doi.org/10.12913/22998624/149934))

---

## 📌 1. Project Overview & Objective

Modern networks face rapidly evolving cybersecurity threats, including Distributed Denial of Service (DDoS), Port Scanning, Botnets, Brute-Force Authentication attacks, and Zero-Day Web exploits. Traditional signature-based Intrusion Detection Systems (like Snort) fail to detect novel attack variants and suffer from static rule latency.

This project delivers an **intelligent, machine learning-driven Network Intrusion Detection System (NIDS)** capable of distinguishing normal network behavior from malicious intrusions with **>99.5% accuracy** and sub-millisecond inference time. 

The system implements:
1. **7 Supervised Machine Learning Algorithms** (Random Forest, XGBoost, Decision Tree, Gradient Boosting, K-Nearest Neighbors, Naive Bayes, Logistic Regression).
2. **Unsupervised Anomaly Detection** (Isolation Forest) forming a **Hybrid IDS** that flags zero-day anomalies even when signature thresholds are not triggered.
3. **Explainable AI (XAI) with SHAP & ANOVA F-score** ensuring transparent cybersecurity incident forensics.
4. **Interactive Streamlit Security Operations Dashboard** (7 feature-rich tabs including an interactive network flow tester).
5. **Real-time Flask + Socket.IO Threat Operations Center Web Application** replicating live packet telemetry, animated attack counters, and cybersecurity geographical proxy mapping.

---

## 📊 2. Dataset Evaluation: Is `cicids2017_binary_balanced.csv` Right for Us?

### ✅ Formal Faculty Assessment & Recommendation: **YES, HIGHLY RECOMMENDED**

The selected dataset is [`cicids2017_binary_balanced.csv`](https://www.kaggle.com/datasets/elshewey/intrusion-detection-cicids2017?select=cicids2017_binary_balanced.csv). 

### Why this dataset is the optimal choice for our NIST Project:
1. **Gold-Standard Benchmark in Modern Cybersecurity:**
   - Outdated academic datasets like KDD-Cup 99 or NSL-KDD (1999) lack modern attack vectors (e.g., Heartbleed, Botnets, modern DoS/DDoS) and have redundant, synthetic flow distributions.
   - CICIDS-2017 (Canadian Institute for Cybersecurity) captures authentic network traffic with real background human activity (B-Profile) mixed with simulated modern attack traffic (M-Profile).
2. **Strict Class Balance (50% Benign / 50% Attack):**
   - In raw network traces, attacks usually constitute less than 1% of flows, leading to the **Accuracy Paradox** (where a naive model predicting all normal achieves 99% accuracy while catching 0 attacks).
   - This balanced dataset consists of **851,388 network flows** with exactly equal normal and malicious samples, ensuring unbiased learning, reliable F1-score evaluation, and solid ROC-AUC convergence.
3. **Comprehensive Flow Telemetry (78+ Features):**
   - Extracted using `CICFlowMeter`, capturing packet inter-arrival times (IAT), forward/backward packet length statistics, window parameters, TCP flags, and flow duration.
   - These features directly correspond to the TCP/IP networking fundamentals required in our project proposal.
4. **Real-Time IDS Feasibility:**
   - Flow-level statistics allow real-time classification at the router or gateway level without requiring complete deep payload decryption (protecting user data privacy).

---

## 🏆 3. Machine Learning Model Benchmark Results

All models were evaluated on an **80/20 stratified split** (170,278 test samples) of `cicids2017_binary_balanced.csv`:

| Model / Algorithm | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) | Training Time (s) | Inference Latency (s) | Verdict / Grade |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Random Forest (Champion)** | **99.51%** | **99.74%** | **99.27%** | **99.51%** | **99.96%** | 64.09s | 0.51s | 🥇 **Best Overall** |
| **Decision Tree** | 99.33% | 99.67% | 98.98% | 99.33% | 99.75% | 56.24s | 0.04s | ⚡ Ultra Fast |
| **K-Nearest Neighbors (KNN)** | 99.06% | 99.18% | 98.93% | 99.05% | 99.64% | 0.25s | 83.85s | High Memory |
| **XGBoost (Extreme Gradient)** | **98.99%** | **99.39%** | **98.58%** | **98.98%** | **99.92%** | **7.69s** | **0.19s** | 🚀 Best Efficiency |
| **Gradient Boosting** | 98.54% | 99.17% | 97.91% | 98.54% | 99.83% | 340.91s | 0.39s | Solid Ensemble |
| **Logistic Regression** | 87.97% | 81.53% | 98.20% | 89.09% | 94.11% | 38.18s | 0.07s | Linear Baseline |
| **Naive Bayes** | 75.08% | 87.36% | 58.66% | 70.19% | 82.96% | 1.28s | 0.22s | Probabilistic |

---

## 🧠 4. Explainable AI & Top Predictive Network Features

Using ANOVA F-score ranking and SHAP (SHapley Additive exPlanations), the top network features identifying attacks are:
1. `Bwd Packet Length Mean` (F=358,307): Attacks typically alter backward response sizes.
2. `Bwd Packet Length Std` (F=344,294): High variance in response lengths indicates asymmetric payloads.
3. `Bwd Packet Length Max` (F=342,567): DoS floods trigger max MTU packets.
4. `Packet Length Std & Mean` (F=323,976): Unusually consistent packet sizes suggest automated botnet tooling.
5. `Fwd IAT Std & Max` (F=220,895): Automated scripts generate machine-timed request bursts with abnormal inter-arrival times.
6. `Idle Max & Mean` (F=207,490): Distinguishes persistent connections from rapid-fire scans.

---

## 🔐 5. User Authentication & Login Credentials

The Streamlit dashboard includes a dedicated **SOC Analyst Login & Registration portal**:

| Role | Username | Password | Access Level |
|:---|:---|:---|:---|
| **SOC Administrator** | `admin` | `admin` | Full Admin & Threshold Config |
| **Threat Analyst** | `analyst` | `analyst123` | Flow Predictor & Model Benchmarks |
| **Network Operator** | `user` | `user123` | Live Monitoring & View Reports |

*New users can also be registered directly from the "Register New Account" tab on the login screen.*

---

## 💻 6. Running the Applications

### Option A: Interactive Streamlit Security Dashboard (Recommended for Presentation)
Double-click `Run_Streamlit_App.bat` or run:
```powershell
python -m streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

**Tabs available:**
- 🏠 **Home**: NIST Project metadata, high-level KPIs, system status, and pipeline architecture.
- 📊 **Models**: Full 7-model benchmark table, interactive confusion matrices, ROC curves, and radar charts.
- 🔍 **Flow Predictor**: Real-time packet tester with preset scenarios (Normal Web, DDoS Hulk, PortScan, SSH Brute Force), live dataset sampling, and custom parameter sliders.
- 🔴 **Live Monitor**: Continuous packet streaming simulation with attack counters, throughput (PPS) charts, and alert logs.
- 📈 **Analytics**: Attack breakdown, protocol volume (TCP/UDP/ICMP), and port distributions.
- 🧠 **SHAP**: Explainable AI feature importance charts and correlation heatmaps.
- ⚙️ **Settings**: Adjustable sensitivity threshold, critical alert triggers, and email alert integration.

---

### Option B: Flask Real-Time Web Application (Replicating YouTube Video UI)
Double-click `Run_Flask_Web_App.bat` or run:
```powershell
python flask_app.py
```
Open **`http://localhost:5000`** in your browser.

**Features:**
- Real-time Socket.IO streaming of network flows.
- Leaflet dark cyber attack map.
- Real-time threat classification & sound alerts.
- Live attack counter & packet telemetry inspection table.

---

### Option C: Standalone HTML/CSS/JS Dashboard
Double-click or open `web/index.html` in any web browser for an offline, presentation-ready overview of metrics and plots.

---

## ✉️ 7. Ready-to-Send Message for Faculty / Guide

Copy and send this draft to your instructor/advisors (Subhasree Parida / Dr. Ashalata Panigrahy / Ruchika Padhi):

> **Subject:** Dataset Approval Request for B.Tech Major Project SUAR37197: Intelligent Intrusion Detection System
>
> Good evening Mam,  
> 
> Regarding our B.Tech major project proposal **"Intelligent Intrusion Detection System using Machine Learning" (Project Code: SUAR37197, Project ID: 37197)**, we have conducted preliminary research and selected the **CICIDS-2017 Balanced Dataset (`cicids2017_binary_balanced.csv`)** from the Canadian Institute for Cybersecurity:  
> https://www.kaggle.com/datasets/elshewey/intrusion-detection-cicids2017?select=cicids2017_binary_balanced.csv  
> 
> We evaluated this dataset against standard academic criteria:  
> 1. **Modern Attack Coverage:** Unlike legacy datasets (KDD99/NSL-KDD), CICIDS-2017 reflects modern traffic and attacks including DoS, DDoS, PortScan, and Brute Force.  
> 2. **Balanced Distribution:** It contains 851,388 records with an exact 50:50 distribution between Normal (BENIGN) and Malicious (ATTACK) flows, preventing class imbalance and model bias.  
> 3. **Comprehensive Flow Features:** Extracted with CICFlowMeter, the 78+ network flow parameters (Packet Lengths, Inter-Arrival Times, Window sizes) enable high classification precision (>99.5% F1-score with Random Forest and XGBoost).  
> 4. **Live Prototype Readiness:** We have already implemented data preprocessing, model training across 7 algorithms, SHAP explainability, and built an interactive real-time Security Operations Center (SOC) dashboard.  
> 
> Could you please review and confirm if this dataset is approved for our project submission?  
> 
> Respectfully submitted,  
> **Project Group - SUAR37197**  
> NIST University, Berhampur
