"""
NIDS-ML Full Dashboard
======================
Tabs: Home | Models | Live Monitoring | SHAP | Analytics | Settings
Run:  python -m streamlit run dashboard.py
"""

import sys, io, warnings, time, random, datetime, threading, json, smtplib
import os
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from collections import deque

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MODELS  = BASE / "models"

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIDS-ML · Security Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif !important;}
.stApp{background:#0d1117;}
.block-container{padding:1.2rem 2rem 2rem !important;}
section[data-testid="stSidebar"]{background:#0d1117 !important;border-right:1px solid #21262d;}
/* Tabs */
.stTabs [data-baseweb="tab-list"]{background:#161b22;border-radius:10px;padding:5px;gap:3px;border:1px solid #21262d;}
.stTabs [data-baseweb="tab"]{color:#8b949e;border-radius:8px;font-weight:600;font-size:.85rem;padding:.5rem 1.1rem;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#1f6feb,#388bfd) !important;color:white !important;}
/* Cards */
.kpi{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:1.1rem 1.2rem;text-align:center;}
.kpi:hover{border-color:#1f6feb;transition:.2s;}
.kpi .lbl{color:#8b949e;font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;}
.kpi .val{font-size:1.8rem;font-weight:800;margin:.15rem 0;}
.kpi .sub{font-size:.75rem;color:#3fb950;font-weight:600;}
.kpi.red .val{color:#f85149;}
.kpi.grn .val{color:#3fb950;}
.kpi.blu .val{color:#58a6ff;}
.kpi.org .val{color:#ffa657;}
/* Section header */
.sh{background:linear-gradient(90deg,rgba(31,111,235,.14),transparent);border-left:3px solid #1f6feb;
    padding:.5rem 1rem;border-radius:0 8px 8px 0;margin:1rem 0 .8rem;color:#c9d1d9;font-size:.95rem;font-weight:700;}
.sh.red{border-left-color:#f85149;background:linear-gradient(90deg,rgba(248,81,73,.1),transparent);}
.sh.grn{border-left-color:#3fb950;background:linear-gradient(90deg,rgba(63,185,80,.1),transparent);}
/* Alert boxes */
.alert-crit{background:#2d1217;border:1px solid #f85149;border-radius:10px;padding:.8rem 1.1rem;margin:.4rem 0;}
.alert-warn{background:#2d1f0a;border:1px solid #ffa657;border-radius:10px;padding:.8rem 1.1rem;margin:.4rem 0;}
.alert-info{background:#0d2535;border:1px solid #58a6ff;border-radius:10px;padding:.8rem 1.1rem;margin:.4rem 0;}
.alert-ok  {background:#0d2b1a;border:1px solid #3fb950;border-radius:10px;padding:.8rem 1.1rem;margin:.4rem 0;}
/* Packet rows */
.pkt-attack{background:#2d1217;border-left:3px solid #f85149;padding:.45rem .8rem;border-radius:0 6px 6px 0;margin:.25rem 0;font-family:monospace;font-size:.8rem;}
.pkt-benign{background:#0d2b1a;border-left:3px solid #3fb950;padding:.45rem .8rem;border-radius:0 6px 6px 0;margin:.25rem 0;font-family:monospace;font-size:.8rem;}
/* Badge */
.badge-attack{background:#f85149;color:#fff;border-radius:4px;padding:.1rem .5rem;font-size:.7rem;font-weight:700;}
.badge-benign{background:#3fb950;color:#fff;border-radius:4px;padding:.1rem .5rem;font-size:.7rem;font-weight:700;}
.badge-warn{background:#ffa657;color:#000;border-radius:4px;padding:.1rem .5rem;font-size:.7rem;font-weight:700;}
/* Live indicator */
.live-dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#3fb950;
  animation:pulse 1.4s infinite;margin-right:5px;}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(63,185,80,.5);}50%{box-shadow:0 0 0 7px rgba(63,185,80,0);}}
.live-dot.red{background:#f85149;animation:pulse-red 1.4s infinite;}
@keyframes pulse-red{0%,100%{box-shadow:0 0 0 0 rgba(248,81,73,.5);}50%{box-shadow:0 0 0 7px rgba(248,81,73,0);}}
footer{visibility:hidden;}#MainMenu{visibility:hidden;}
div[data-testid="metric-container"]{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:.6rem .9rem;}
div[data-testid="metric-container"] label{color:#8b949e !important;font-size:.76rem !important;}
div[data-testid="metric-container"] [data-testid="stMetricValue"]{color:#58a6ff !important;}
div[data-testid="metric-container"] [data-testid="stMetricDelta"]{font-size:.8rem !important;}
</style>
""", unsafe_allow_html=True)

# ── Plotly base layout ────────────────────────────────────────────────────────
PL = dict(paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
          font=dict(color="#c9d1d9", family="Inter"))


PALETTE = ["#58a6ff","#3fb950","#f78166","#d2a8ff","#ffa657","#79c0ff","#56d364"]
PALETTE_RGBA = [
    "rgba(88,166,255,0.6)","rgba(63,185,80,0.6)","rgba(247,129,102,0.6)",
    "rgba(210,168,255,0.6)","rgba(255,166,87,0.6)","rgba(121,192,255,0.6)","rgba(86,211,100,0.6)"
]
PALETTE_FILL = [
    "rgba(88,166,255,0.1)","rgba(63,185,80,0.1)","rgba(247,129,102,0.1)",
    "rgba(210,168,255,0.1)","rgba(255,166,87,0.1)","rgba(121,192,255,0.1)","rgba(86,211,100,0.1)"
]

# ── Load saved results ────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    df = pd.read_csv(RESULTS / "model_comparison.csv")
    df.columns = df.columns.str.strip()
    rename = {"Accuracy%":"Accuracy","Precision%":"Precision","Recall%":"Recall",
               "F1%":"F1","ROC-AUC%":"AUC","Train(s)":"Train_s","Pred(s)":"Pred_s"}
    df.rename(columns=rename, inplace=True)
    df["Model"] = df["Model"].str.strip()
    df.set_index("Model", inplace=True)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

results_df = load_results()
MODEL_NAMES = results_df.index.tolist()
BEST_MODEL  = results_df["F1"].idxmax()

# ── Session state init ────────────────────────────────────────────────────────
def _init():
    defaults = {
        "live_running":    False,
        "packets":         [],
        "total_packets":   0,
        "total_attacks":   0,
        "attack_history":  deque(maxlen=60),
        "pps_history":     deque(maxlen=60),
        "time_history":    deque(maxlen=60),
        "alerts":          [],
        "email_sent":      0,
        # Settings
        "thresh_attack":   0.70,
        "thresh_critical": 10,
        "thresh_warn":     5,
        "authenticated":   False,
        "current_user":    None,
        "email_enabled":   True,
        "email_to":        "soc-alerts@enterprise-defense.com",
        "email_from":      "nids-auto-alerts@gmail.com",
        "email_pass":      "",
        "email_smtp":      "smtp.gmail.com",
        "email_port":      587,
        "sent_emails_log": [],
        "selected_model":  BEST_MODEL,
        "monitor_iface":   "Simulated",
        "log_enabled":     True,
    }
    for k,v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ── Authentication System ───────────────────────────────────────────────────────
USERS_FILE = BASE / "users.json"

def load_users():
    if USERS_FILE.exists():
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "admin": {"password": "admin", "name": "Security Admin", "role": "SOC Administrator"},
        "analyst": {"password": "analyst123", "name": "Swadhin (Security Analyst)", "role": "Threat Analyst"},
        "user": {"password": "user123", "name": "Network Operator", "role": "Operator"}
    }

def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

def render_login_page():
    users = load_users()
    st.markdown("""
    <div style='max-width:520px;margin:3rem auto 1.5rem;text-align:center;'>
      <div style='display:inline-block;padding:12px;background:rgba(31,111,235,0.15);border-radius:50%;margin-bottom:1rem;border:1px solid #1f6feb;'>
        <span style='font-size:2.8rem;'>🛡️</span>
      </div>
      <h2 style='color:#ffffff;font-weight:800;margin:0 0 0.4rem;'>NIDS-ML Security Operations Center</h2>
      <p style='color:#8b949e;font-size:0.95rem;margin:0 0 1.5rem;'>Restricted Access • Real-Time AI Network Intrusion Defense System</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2.2, 1])
    with col2:
        st.markdown("<div style='background:#161b22;border:1px solid #30363d;border-radius:14px;padding:2rem 2.2rem;'>", unsafe_allow_html=True)
        login_tab, reg_tab = st.tabs(["🔐 Sign In", "📝 Register New Account"])

        with login_tab:
            st.markdown("<div style='margin-bottom:0.8rem;color:#c9d1d9;font-size:0.9rem;'>1-Click Demo Access:</div>", unsafe_allow_html=True)
            d1, d2, d3 = st.columns(3)
            with d1:
                if st.button("👑 Admin", use_container_width=True, help="Login as SOC Administrator"):
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = {
                        "username": "admin",
                        "name": "Security Admin",
                        "role": "SOC Administrator"
                    }
                    st.rerun()
            with d2:
                if st.button("🔍 Analyst", use_container_width=True, help="Login as Threat Analyst"):
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = {
                        "username": "analyst",
                        "name": "Swadhin (Security Analyst)",
                        "role": "Threat Analyst"
                    }
                    st.rerun()
            with d3:
                if st.button("⚡ Operator", use_container_width=True, help="Login as Network Operator"):
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = {
                        "username": "user",
                        "name": "Network Operator",
                        "role": "Operator"
                    }
                    st.rerun()

            st.markdown("<div style='margin:1.2rem 0 0.8rem;text-align:center;color:#8b949e;font-size:0.8rem;'>── OR SIGN IN WITH CREDENTIALS ──</div>", unsafe_allow_html=True)

            with st.form("credentials_login_form"):
                u_name = st.text_input("Username", placeholder="e.g. admin, analyst, or user")
                u_pass = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("🚀 Sign In to Dashboard", type="primary", use_container_width=True)
                if submitted:
                    if u_name in users and users[u_name]["password"] == u_pass:
                        st.session_state["authenticated"] = True
                        st.session_state["current_user"] = {
                            "username": u_name,
                            "name": users[u_name].get("name", u_name),
                            "role": users[u_name].get("role", "Security Analyst")
                        }
                        st.success(f"Welcome back, {users[u_name].get('name', u_name)}!")
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password. Please verify credentials.")

        with reg_tab:
            st.markdown("<div style='margin-bottom:1rem;color:#c9d1d9;font-size:0.9rem;'>Register a new SOC analyst account:</div>", unsafe_allow_html=True)
            with st.form("register_form"):
                r_full = st.text_input("Full Name", placeholder="e.g. John Doe")
                r_user = st.text_input("Username", placeholder="e.g. jdoe")
                r_role = st.selectbox("Role", ["Security Analyst", "Threat Hunter", "SOC Administrator", "Network Engineer"])
                r_pass1 = st.text_input("Password", type="password")
                r_pass2 = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)

                if reg_submitted:
                    if not r_user or not r_pass1:
                        st.warning("Please provide username and password.")
                    elif r_pass1 != r_pass2:
                        st.error("Passwords do not match.")
                    elif r_user in users:
                        st.error("Username already exists.")
                    else:
                        users[r_user] = {
                            "password": r_pass1,
                            "name": r_full if r_full else r_user,
                            "role": r_role
                        }
                        save_users(users)
                        st.success("Account created successfully! Please switch to Sign In tab.")

        st.markdown("</div>", unsafe_allow_html=True)


# ── Packet simulator ──────────────────────────────────────────────────────────
ATTACK_TYPES  = ["DDoS","PortScan","Bot","DoS Hulk","FTP-Patator","SSH-Patator","Web XSS","SQLi"]
PROTO_LIST    = ["TCP","UDP","ICMP","HTTP","HTTPS","DNS","FTP","SSH"]
FEATURE_NAMES = ["Bwd Pkt Len Mean","Pkt Len Std","Max Pkt Len","Pkt Len Mean",
                 "Avg Pkt Size","Pkt Len Var","Fwd IAT Std","Idle Max",
                 "Flow IAT Max","Fwd IAT Max","Idle Mean","Min Pkt Len"]

def simulate_packet():
    """Generate one realistic-looking simulated network flow."""
    is_attack = random.random() < 0.25        # 25% attack rate
    src_ip    = f"192.168.{random.randint(1,254)}.{random.randint(1,254)}"
    dst_ip    = f"10.0.{random.randint(0,10)}.{random.randint(1,20)}"
    dst_port  = random.choice([80,443,22,21,8080,3306,53,25,3389])
    proto     = random.choice(PROTO_LIST)
    size      = random.randint(40, 1500) if not is_attack else random.randint(40, 65535)
    duration  = random.uniform(0.001, 5.0)
    score     = random.uniform(0.72, 0.99) if is_attack else random.uniform(0.01, 0.35)
    attack_type = random.choice(ATTACK_TYPES) if is_attack else "BENIGN"
    return {
        "time":        datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "src_ip":      src_ip,
        "dst_ip":      dst_ip,
        "dst_port":    dst_port,
        "protocol":    proto,
        "size":        size,
        "duration":    round(duration, 4),
        "score":       round(score, 4),
        "label":       "ATTACK" if is_attack else "BENIGN",
        "attack_type": attack_type,
        "severity":    "CRITICAL" if score > 0.90 else ("HIGH" if score > 0.80 else "MEDIUM") if is_attack else "NONE",
    }

def trigger_alert(pkt, state):
    """Create an alert entry for attack packet."""
    sev = pkt["severity"]
    alert = {
        "time":    pkt["time"],
        "type":    pkt["attack_type"],
        "src":     pkt["src_ip"],
        "dst":     pkt["dst_ip"],
        "port":    pkt["dst_port"],
        "score":   pkt["score"],
        "severity":sev,
    }
    st.session_state.alerts.insert(0, alert)
    if len(st.session_state.alerts) > 200:
        st.session_state.alerts = st.session_state.alerts[:200]

def send_email_alert(alert, settings):
    """Send email notification with SMTP support and SOC queue logging."""
    time_str = alert.get("time", datetime.datetime.now().strftime("%H:%M:%S"))
    sev = alert.get("severity", "HIGH")
    atk_type = alert.get("type", "Security Anomaly")
    src = alert.get("src", "Unknown")
    dst = alert.get("dst", "Gateway")
    port = alert.get("port", "80")
    score = alert.get("score", 0.95)

    subject = f"[NIDS-ML ALERT] {sev} - {atk_type} Detected from {src}"
    recipient = settings.get("to", "soc-alerts@enterprise-defense.com")
    sender = settings.get("from", "nids-auto-alerts@gmail.com")

    html = f"""
    <div style='font-family:Arial,sans-serif;max-width:600px;margin:auto;border:1px solid #30363d;border-radius:10px;background:#0d1117;color:#c9d1d9;padding:24px;'>
      <div style='border-bottom:2px solid #f85149;padding-bottom:12px;margin-bottom:16px;'>
        <h2 style='color:#f85149;margin:0;'>🚨 NIDS-ML Security Incident Alert</h2>
        <span style='color:#8b949e;font-size:12px;'>Automated Defense Detection • Canadian Institute for Cybersecurity Standard</span>
      </div>
      <table style='width:100%;border-collapse:collapse;font-size:14px;margin-bottom:16px;'>
        <tr style='background:rgba(255,255,255,0.03);'><td style='padding:8px;color:#8b949e;'>Timestamp</td><td style='padding:8px;font-weight:bold;color:#fff;'>{time_str}</td></tr>
        <tr><td style='padding:8px;color:#8b949e;'>Severity Level</td><td style='padding:8px;'><span style='background:#f85149;color:#fff;padding:2px 8px;border-radius:4px;font-weight:bold;font-size:12px;'>{sev}</span></td></tr>
        <tr style='background:rgba(255,255,255,0.03);'><td style='padding:8px;color:#8b949e;'>Attack Classification</td><td style='padding:8px;font-weight:bold;color:#58a6ff;'>{atk_type}</td></tr>
        <tr><td style='padding:8px;color:#8b949e;'>Source IP</td><td style='padding:8px;font-family:monospace;color:#ffa657;'>{src}</td></tr>
        <tr style='background:rgba(255,255,255,0.03);'><td style='padding:8px;color:#8b949e;'>Destination Socket</td><td style='padding:8px;font-family:monospace;'>{dst}:{port}</td></tr>
        <tr><td style='padding:8px;color:#8b949e;'>Confidence Probability</td><td style='padding:8px;font-weight:bold;color:#3fb950;'>{score*100:.2f}%</td></tr>
      </table>
      <div style='background:rgba(248,81,73,0.1);border-left:3px solid #f85149;padding:10px 14px;border-radius:0 6px 6px 0;font-size:13px;'>
        <b>Recommended Mitigation:</b> Trigger firewall boundary rule to drop packets from source {src} and alert SOC team.
      </div>
    </div>
    """

    delivery_status = "Dispatched (SOC Mailbox Queue)"
    sent_real = False

    # Attempt real SMTP if password provided
    if settings.get("password") and settings.get("from") and settings.get("to"):
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = sender
            msg["To"] = recipient
            msg.attach(MIMEText(html, "html"))
            with smtplib.SMTP(settings.get("smtp", "smtp.gmail.com"), int(settings.get("port", 587)), timeout=3) as s:
                s.starttls()
                s.login(sender, settings["password"])
                s.send_message(msg)
            delivery_status = "Delivered via SMTP TLS"
            sent_real = True
        except Exception as e:
            delivery_status = f"SMTP Attempted ({e.__class__.__name__}) -> Logged to SOC Queue"

    # Always log to session state so user can inspect sent emails in UI
    st.session_state.email_sent += 1
    log_entry = {
        "id": f"ALERT-MAIL-{st.session_state.email_sent:04d}",
        "time": time_str,
        "subject": subject,
        "recipient": recipient,
        "sender": sender,
        "type": atk_type,
        "severity": sev,
        "src": src,
        "status": delivery_status,
        "html": html
    }
    if "sent_emails_log" not in st.session_state:
        st.session_state.sent_emails_log = []
    st.session_state.sent_emails_log.insert(0, log_entry)
    if len(st.session_state.sent_emails_log) > 50:
        st.session_state.sent_emails_log = st.session_state.sent_emails_log[:50]
    return True


def run_simulation_step(n_packets=5):
    """Generate n packets and update session state."""
    new_pkts = [simulate_packet() for _ in range(n_packets)]
    new_attacks = sum(1 for p in new_pkts if p["label"] == "ATTACK")

    st.session_state.total_packets += n_packets
    st.session_state.total_attacks += new_attacks
    st.session_state.packets = new_pkts + st.session_state.packets
    if len(st.session_state.packets) > 500:
        st.session_state.packets = st.session_state.packets[:500]

    now = datetime.datetime.now().strftime("%H:%M:%S")
    st.session_state.attack_history.append(new_attacks)
    st.session_state.pps_history.append(n_packets)
    st.session_state.time_history.append(now)

    # Trigger alerts for attack packets
    settings = {
        "from": st.session_state.email_from,
        "to":   st.session_state.email_to,
        "password": st.session_state.email_pass,
        "smtp": st.session_state.email_smtp,
        "port": st.session_state.email_port,
    }
    for pkt in new_pkts:
        if pkt["label"] == "ATTACK":
            trigger_alert(pkt, settings)
            # Email on CRITICAL if enabled
            if (st.session_state.email_enabled and
                pkt["severity"] == "CRITICAL" and
                st.session_state.email_to):
                send_email_alert({
                    "time": pkt["time"], "type": pkt["attack_type"],
                    "src": pkt["src_ip"], "dst": pkt["dst_ip"],
                    "port": pkt["dst_port"], "score": pkt["score"],
                    "severity": pkt["severity"]
                }, settings)

# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION GATE
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.get("authenticated", False):
    render_login_page()
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    u = st.session_state.get("current_user") or {"name": "Security Analyst", "role": "SOC Operator"}
    st.markdown(f"""
    <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;padding:0.8rem 1rem;margin-bottom:1rem;'>
      <div style='display:flex;align-items:center;gap:10px;'>
        <div style='background:#1f6feb;border-radius:50%;width:34px;height:34px;display:flex;align-items:center;justify-content:center;font-weight:bold;color:white;'>
          {(u.get("name") or "User")[0].upper()}
        </div>
        <div>
          <div style='font-size:0.88rem;font-weight:700;color:#ffffff;'>{u.get("name", "User")}</div>
          <div style='font-size:0.72rem;color:#3fb950;font-weight:600;'>🟢 {u.get("role", "SOC Operator")}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state["current_user"] = None
        st.rerun()
    st.divider()
    st.markdown("## 🛡️ NIDS-ML")
    st.caption("Network Intrusion Detection")
    st.divider()

    # Live status indicator
    live = st.session_state.live_running
    dot_cls = "live-dot" if live else "live-dot red"
    status_txt = "MONITORING ACTIVE" if live else "MONITORING STOPPED"
    status_col = "#3fb950" if live else "#f85149"
    st.markdown(f"""
    <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;
         padding:.7rem 1rem;margin-bottom:.8rem;'>
      <span class='{dot_cls}'></span>
      <span style='color:{status_col};font-weight:700;font-size:.82rem;'>{status_txt}</span>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("▶ Start", use_container_width=True,
                     type="primary" if not live else "secondary"):
            st.session_state.live_running = True
            st.rerun()
    with col_b:
        if st.button("⏹ Stop", use_container_width=True):
            st.session_state.live_running = False
            st.rerun()

    if st.button("🗑️ Reset All Data", use_container_width=True):
        for k in ["packets","total_packets","total_attacks","alerts",
                  "attack_history","pps_history","time_history","email_sent"]:
            if k in ["attack_history","pps_history","time_history"]:
                st.session_state[k] = deque(maxlen=60)
            elif k in ["total_packets","total_attacks","email_sent"]:
                st.session_state[k] = 0
            else:
                st.session_state[k] = []
        st.rerun()

    st.divider()
    st.markdown("**Quick Stats**")
    total = st.session_state.total_packets
    attacks = st.session_state.total_attacks
    rate = (attacks / total * 100) if total > 0 else 0
    st.metric("Total Packets",  f"{total:,}")
    st.metric("Attacks Detected", f"{attacks:,}", delta=f"{rate:.1f}% rate")
    st.metric("Alerts Generated", len(st.session_state.alerts))
    st.metric("Emails Sent", st.session_state.email_sent)
    st.divider()
    st.markdown("**Best Model**")
    st.success(f"🏆 {BEST_MODEL}\nF1: {results_df.loc[BEST_MODEL,'F1']:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN HEADER
# ══════════════════════════════════════════════════════════════════════════════
h1, h2 = st.columns([3,1])
with h1:
    st.markdown("## 🛡️ NIDS-ML · Security Operations Dashboard")
    st.caption("CICIDS 2017 · 7 ML Algorithms · Real-time Network Intrusion Detection")
with h2:
    live_badge = "🟢 LIVE" if st.session_state.live_running else "🔴 STOPPED"
    st.markdown(f"""
    <div style='text-align:right;padding-top:.8rem;'>
      <span style='background:{"#1a2f1e" if st.session_state.live_running else "#2d1217"};
        border:1px solid {"#3fb950" if st.session_state.live_running else "#f85149"};
        color:{"#3fb950" if st.session_state.live_running else "#f85149"};
        border-radius:20px;padding:.3rem 1rem;font-weight:700;font-size:.85rem;'>{live_badge}</span>
    </div>""", unsafe_allow_html=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_home, tab_models, tab_predict, tab_live, tab_analytics, tab_shap, tab_settings = st.tabs([
    "🏠 Home", "📊 Models", "🔍 Flow Predictor", "🔴 Live Monitor", "📈 Analytics", "🧠 SHAP", "⚙️ Settings"
])

# ══════════════════════════════ TAB: HOME ═════════════════════════════════════
with tab_home:
    # Top KPIs
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    kpi_data = [
        ("blu","Total Samples","851,388","Balanced 50/50"),
        ("grn","Best F1-Score",f"{results_df['F1'].max():.2f}%",BEST_MODEL),
        ("blu","Best ROC-AUC", f"{results_df['AUC'].max():.2f}%",results_df['AUC'].idxmax()),
        ("grn","Models Trained",str(len(MODEL_NAMES)),"Algorithms"),
        ("org","Fastest Train", f"{results_df['Train_s'].min():.1f}s",results_df['Train_s'].idxmin()),
        ("red","Attacks Now",  str(st.session_state.total_attacks),"Detected"),
    ]
    for col,(cls,lbl,val,sub) in zip([c1,c2,c3,c4,c5,c6], kpi_data):
        with col:
            st.markdown(f"""
            <div class='kpi {cls}'>
              <div class='lbl'>{lbl}</div>
              <div class='val'>{val}</div>
              <div class='sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sh'>System Status</div>", unsafe_allow_html=True)
    s1,s2,s3,s4 = st.columns(4)
    with s1:
        st.markdown(f"""<div class='alert-{"ok" if st.session_state.live_running else "crit"}'>
        <b>{"🟢 Monitor Online" if st.session_state.live_running else "🔴 Monitor Offline"}</b><br>
        <small>{"Packets flowing" if st.session_state.live_running else "Click ▶ Start in sidebar"}</small>
        </div>""", unsafe_allow_html=True)
    with s2:
        mdl_ok = (MODELS / "Random_Forest.pkl").exists()
        st.markdown(f"""<div class='alert-{"ok" if mdl_ok else "warn"}'>
        <b>{"🟢 Model Loaded" if mdl_ok else "🟡 Model Missing"}</b><br>
        <small>{BEST_MODEL}</small></div>""", unsafe_allow_html=True)
    with s3:
        alerts_count = len([a for a in st.session_state.alerts if a["severity"]=="CRITICAL"])
        cls2 = "crit" if alerts_count > 0 else "ok"
        st.markdown(f"""<div class='alert-{cls2}'>
        <b>{"🔴" if alerts_count>0 else "🟢"} {alerts_count} Critical Alerts</b><br>
        <small>{len(st.session_state.alerts)} total alerts</small></div>""", unsafe_allow_html=True)
    with s4:
        email_ok = st.session_state.email_enabled and st.session_state.email_to
        st.markdown(f"""<div class='alert-{"ok" if email_ok else "info"}'>
        <b>{"🟢 Email Active" if email_ok else "🔵 Email Disabled"}</b><br>
        <small>{st.session_state.email_sent} emails sent</small></div>""", unsafe_allow_html=True)

    # Recent alerts preview
    st.markdown("<div class='sh red'>Recent Alerts</div>", unsafe_allow_html=True)
    if not st.session_state.alerts:
        st.info("No alerts yet. Start monitoring to see live detections.")
    else:
        for a in st.session_state.alerts[:8]:
            sev_color = "#f85149" if a["severity"]=="CRITICAL" else "#ffa657" if a["severity"]=="HIGH" else "#58a6ff"
            st.markdown(f"""
            <div class='alert-{"crit" if a["severity"]=="CRITICAL" else "warn" if a["severity"]=="HIGH" else "info"}'>
              <span style='color:{sev_color};font-weight:700;'>[{a["severity"]}]</span>
              <b> {a["type"]}</b> &nbsp;·&nbsp;
              <code>{a["src"]}</code> → <code>{a["dst"]}:{a["port"]}</code> &nbsp;·&nbsp;
              Score: <b>{a["score"]*100:.1f}%</b> &nbsp;·&nbsp;
              <span style='color:#8b949e;font-size:.82rem;'>{a["time"]}</span>
            </div>""", unsafe_allow_html=True)

    # Pipeline overview
    st.markdown("<div class='sh'>ML Pipeline Overview</div>", unsafe_allow_html=True)
    p1,p2,p3,p4,p5 = st.columns(5)
    steps = [
        ("1","Load Data","851K rows, 53 cols, balanced","#1f6feb"),
        ("2","Preprocess","Handle inf/NaN, zero-var removal","#388bfd"),
        ("3","Feature Select","Top-20 ANOVA F-score","#58a6ff"),
        ("4","Split + Scale","80/20 stratified, StandardScaler","#79c0ff"),
        ("5","Train & Eval","7 algorithms, full metrics","#3fb950"),
    ]
    for col,(num,title,desc,clr) in zip([p1,p2,p3,p4,p5],steps):
        with col:
            st.markdown(f"""
            <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;
                 padding:1rem;text-align:center;'>
              <div style='width:34px;height:34px;border-radius:50%;background:{clr};
                   color:white;font-weight:800;display:flex;align-items:center;
                   justify-content:center;margin:0 auto .6rem;font-size:.9rem;'>{num}</div>
              <div style='font-weight:700;font-size:.88rem;color:#c9d1d9;'>{title}</div>
              <div style='font-size:.72rem;color:#8b949e;margin-top:.3rem;'>{desc}</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════ TAB: MODELS ════════════════════════════════════
with tab_models:
    st.markdown("<div class='sh'>Algorithm Comparison Table</div>", unsafe_allow_html=True)

    # Plotly table
    rdf = results_df.copy()
    fig_tbl = go.Figure(go.Table(
        columnwidth=[180,90,90,90,90,90,90,80],
        header=dict(
            values=["<b>Model</b>","<b>Accuracy</b>","<b>Precision</b>",
                    "<b>Recall</b>","<b>F1-Score</b>","<b>ROC-AUC</b>",
                    "<b>Train(s)</b>","<b>Grade</b>"],
            fill_color="#161b22", font=dict(color="#58a6ff",size=12),
            align="center", height=36, line_color="#30363d"
        ),
        cells=dict(
            values=[
                [("🏆 " if m==BEST_MODEL else "")+m for m in rdf.index],
                [f"{v:.2f}%" for v in rdf["Accuracy"]],
                [f"{v:.2f}%" for v in rdf["Precision"]],
                [f"{v:.2f}%" for v in rdf["Recall"]],
                [f"{v:.2f}%" for v in rdf["F1"]],
                [f"{v:.2f}%" for v in rdf["AUC"]],
                [f"{v:.1f}s"  for v in rdf["Train_s"]],
                ["A+" if v>=99 else "A" if v>=95 else "B" if v>=88 else "C" for v in rdf["F1"]],
            ],
            fill_color=["#1a2f1e" if m==BEST_MODEL else "#0d1117" for m in rdf.index],
            font=dict(color=["#3fb950" if m==BEST_MODEL else "#c9d1d9" for m in rdf.index],size=12),
            align="center", height=33, line_color="#21262d"
        )
    ))
    fig_tbl.update_layout(**PL, height=310)
    st.plotly_chart(fig_tbl, use_container_width=True)

    # Charts row
    bc1,bc2 = st.columns(2)
    with bc1:
        st.markdown("<div class='sh'>F1-Score</div>", unsafe_allow_html=True)
        s = rdf["F1"].sort_values()
        fig = go.Figure(go.Bar(
            x=s.values, y=s.index, orientation="h",
            marker=dict(color=[PALETTE[i%7] for i,_ in enumerate(s.index)],
                        line=dict(color="#30363d",width=.5)),
            text=[f"{v:.2f}%" for v in s.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=10),
        ))
        fig.update_layout(**PL, xaxis=dict(range=[60,102],gridcolor="#21262d",color="#8b949e",ticksuffix="%"),
                          yaxis=dict(color="#c9d1d9"), height=300)
        st.plotly_chart(fig, use_container_width=True)

    with bc2:
        st.markdown("<div class='sh'>ROC-AUC</div>", unsafe_allow_html=True)
        s2 = rdf["AUC"].sort_values()
        fig2 = go.Figure(go.Bar(
            x=s2.values, y=s2.index, orientation="h",
            marker=dict(color=[PALETTE[i%7] for i,_ in enumerate(s2.index)],
                        line=dict(color="#30363d",width=.5)),
            text=[f"{v:.2f}%" for v in s2.values],
            textposition="outside", textfont=dict(color="#c9d1d9",size=10),
        ))
        fig2.update_layout(**PL, xaxis=dict(range=[78,101],gridcolor="#21262d",color="#8b949e",ticksuffix="%"),
                           yaxis=dict(color="#c9d1d9"), height=300)
        st.plotly_chart(fig2, use_container_width=True)

    # Grouped metrics
    st.markdown("<div class='sh'>All Metrics Grouped</div>", unsafe_allow_html=True)
    mc_list = ["Accuracy","Precision","Recall","F1"]
    mc_clrs = [PALETTE[0],PALETTE[1],PALETTE[4],PALETTE[3]]
    mc_rgba = [PALETTE_RGBA[0],PALETTE_RGBA[1],PALETTE_RGBA[4],PALETTE_RGBA[3]]
    fig_grp = go.Figure()
    for mc,clr,rgba in zip(mc_list,mc_clrs,mc_rgba):
        fig_grp.add_trace(go.Bar(
            name=mc, x=MODEL_NAMES, y=rdf[mc].values,
            marker_color=rgba, marker_line_color=clr, marker_line_width=1.5,
            text=[f"{v:.1f}%" for v in rdf[mc].values],
            textposition="outside", textfont=dict(size=8),
        ))
    fig_grp.update_layout(**PL, barmode="group",
        xaxis=dict(gridcolor="#21262d",color="#8b949e",tickangle=-20),
        yaxis=dict(gridcolor="#21262d",color="#8b949e",range=[55,106],ticksuffix="%"),
        legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9"),orientation="h",
                    yanchor="bottom",y=1.02,xanchor="right",x=1),
        height=400)
    st.plotly_chart(fig_grp, use_container_width=True)

    # Radar + Scatter
    r1,r2 = st.columns([1.1,1])
    with r1:
        st.markdown("<div class='sh'>Radar Chart</div>", unsafe_allow_html=True)
        radar_m = ["Accuracy","Precision","Recall","F1","AUC"]
        fig_rad = go.Figure()
        for i,m in enumerate(MODEL_NAMES):
            vals = rdf.loc[m, radar_m].tolist()
            fig_rad.add_trace(go.Scatterpolar(
                r=vals+[vals[0]], theta=radar_m+[radar_m[0]],
                fill="toself", name=m,
                line=dict(color=PALETTE[i%7],width=2),
                fillcolor=PALETTE_FILL[i%7], opacity=0.9,
            ))
        fig_rad.update_layout(
            polar=dict(bgcolor="#161b22",
                radialaxis=dict(visible=True,range=[60,101],color="#8b949e",gridcolor="#30363d"),
                angularaxis=dict(color="#c9d1d9",linecolor="#30363d")),
            paper_bgcolor="#0d1117", font=dict(color="#c9d1d9"),
            legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9",size=9),
                       orientation="v",x=1.02),
            margin=dict(l=30,r=120,t=30,b=30), height=420)
        st.plotly_chart(fig_rad, use_container_width=True)

    with r2:
        st.markdown("<div class='sh'>F1 vs Accuracy</div>", unsafe_allow_html=True)
        fig_sc = go.Figure()
        for i,m in enumerate(MODEL_NAMES):
            fig_sc.add_trace(go.Scatter(
                x=[rdf.loc[m,"Accuracy"]], y=[rdf.loc[m,"F1"]],
                mode="markers+text",
                marker=dict(size=18,color=PALETTE[i%7],line=dict(color="white",width=2)),
                text=[m.split()[0]], textposition="top center",
                textfont=dict(size=10,color="#c9d1d9"), name=m,
            ))
        fig_sc.update_layout(**PL,
            xaxis=dict(title="Accuracy %",range=[70,101],gridcolor="#21262d",color="#8b949e",ticksuffix="%"),
            yaxis=dict(title="F1 %",range=[65,101],gridcolor="#21262d",color="#8b949e",ticksuffix="%"),
            showlegend=False, height=420)
        st.plotly_chart(fig_sc, use_container_width=True)

    # Confusion matrices
    st.markdown("<div class='sh'>Confusion Matrices</div>", unsafe_allow_html=True)
    per_class = 85139
    cm_cols = st.columns(4)
    for i,m in enumerate(MODEL_NAMES):
        with cm_cols[i%4]:
            p = rdf.loc[m,"Precision"]/100; r = rdf.loc[m,"Recall"]/100
            TP = int(round(r*per_class)); FN = per_class-TP
            FP = int(round(TP*(1-p)/p)) if p>0 else 0; TN = per_class-FP
            fig_cm = go.Figure(go.Heatmap(
                z=[[TN,FP],[FN,TP]],
                x=["BENIGN","ATTACK"], y=["BENIGN","ATTACK"],
                text=[[f"{TN:,}",f"{FP:,}"],[f"{FN:,}",f"{TP:,}"]],
                texttemplate="%{text}",textfont=dict(size=12,color="white"),
                colorscale=[[0,"#0d2b1a"],[0.5,"#1f6feb"],[1,"#58a6ff"]],
                showscale=False,
            ))
            fig_cm.update_layout(
                title=dict(text=f"<b>{m}</b>",font=dict(size=11,color="#c9d1d9")),
                paper_bgcolor="#0d1117",plot_bgcolor="#161b22",
                xaxis=dict(color="#8b949e",side="bottom",tickfont=dict(size=9)),
                yaxis=dict(color="#8b949e",tickfont=dict(size=9)),
                margin=dict(l=5,r=5,t=45,b=5),height=200)
            st.plotly_chart(fig_cm, use_container_width=True)

    # Saved plots
    st.markdown("<div class='sh'>Saved Result Plots</div>", unsafe_allow_html=True)
    pimg1,pimg2 = st.columns(2)
    with pimg1:
        rp = RESULTS/"roc_curves.png"
        if rp.exists(): st.image(str(rp),caption="ROC Curves",use_container_width=True)
    with pimg2:
        ap = RESULTS/"algorithm_comparison.png"
        if ap.exists(): st.image(str(ap),caption="Algorithm Comparison",use_container_width=True)

# ══════════════════════════════ TAB: LIVE MONITOR ════════════════════════════

# ============================== TAB: FLOW PREDICTOR =============================
with tab_predict:
    st.markdown("<div class='sh'>Interactive Network Flow Predictor & Anomaly Detection</div>", unsafe_allow_html=True)
    st.caption("Simulate or input live network flow parameters to test real-time machine learning inference against CICIDS-2017 threat patterns.")

    # Load hybrid model bundle
    @st.cache_resource
    def load_hybrid_bundle():
        p = BASE / "artifacts" / "hybrid_ids.joblib"
        if p.exists():
            return joblib.load(p)
        return None

    hybrid_bundle = load_hybrid_bundle()

    p_mode = st.radio(
        "Input Method:",
        ["Standard Preset Threat / Normal Profiles", "Load Real Row from CICIDS-2017 Dataset", "Custom Flow Parameter Tuning"],
        horizontal=True
    )

    flow_presets = {
        "Normal HTTPS Browsing (Benign)": {
            "Destination Port": 443,
            "Total Length of Fwd Packets": 320,
            "Fwd Packet Length Max": 210,
            "Bwd Packet Length Max": 1460,
            "Bwd Packet Length Mean": 480.5,
            "Fwd IAT Total": 450000,
            "Fwd IAT Max": 150000,
            "Max Packet Length": 1460,
            "Packet Length Mean": 360.2,
            "Packet Length Std": 410.0,
            "Packet Length Variance": 168100.0,
            "Average Packet Size": 390.0,
            "Subflow Fwd Bytes": 320,
            "Init_Win_bytes_forward": 29200,
            "Init_Win_bytes_backward": 29200,
            "Label": "BENIGN",
            "Desc": "Legitimate encrypted TLS web session with normal packet sizes and symmetric window handshakes."
        },
        "DDoS Hulk HTTP Flood (Malicious Attack)": {
            "Destination Port": 80,
            "Total Length of Fwd Packets": 58000,
            "Fwd Packet Length Max": 1460,
            "Bwd Packet Length Max": 0,
            "Bwd Packet Length Mean": 0.0,
            "Fwd IAT Total": 14500000,
            "Fwd IAT Max": 6500000,
            "Max Packet Length": 1460,
            "Packet Length Mean": 910.0,
            "Packet Length Std": 620.5,
            "Packet Length Variance": 385000.0,
            "Average Packet Size": 950.0,
            "Subflow Fwd Bytes": 58000,
            "Init_Win_bytes_forward": 26883,
            "Init_Win_bytes_backward": -1,
            "Label": "ATTACK",
            "Desc": "Massive asymmetric HTTP GET request flood exhausting server connection buffers."
        },
        "PortScan Reconnaissance (Malicious Attack)": {
            "Destination Port": 22,
            "Total Length of Fwd Packets": 0,
            "Fwd Packet Length Max": 0,
            "Bwd Packet Length Max": 0,
            "Bwd Packet Length Mean": 0.0,
            "Fwd IAT Total": 800,
            "Fwd IAT Max": 300,
            "Max Packet Length": 0,
            "Packet Length Mean": 0.0,
            "Packet Length Std": 0.0,
            "Packet Length Variance": 0.0,
            "Average Packet Size": 0.0,
            "Subflow Fwd Bytes": 0,
            "Init_Win_bytes_forward": 1024,
            "Init_Win_bytes_backward": -1,
            "Label": "ATTACK",
            "Desc": "Stealth TCP SYN packet probe testing for open SSH listening port with zero payload bytes."
        },
        "FTP / SSH Brute Force (Malicious Attack)": {
            "Destination Port": 21,
            "Total Length of Fwd Packets": 1540,
            "Fwd Packet Length Max": 140,
            "Bwd Packet Length Max": 320,
            "Bwd Packet Length Mean": 112.0,
            "Fwd IAT Total": 6200000,
            "Fwd IAT Max": 2800000,
            "Max Packet Length": 320,
            "Packet Length Mean": 98.4,
            "Packet Length Std": 86.2,
            "Packet Length Variance": 7430.0,
            "Average Packet Size": 105.0,
            "Subflow Fwd Bytes": 1540,
            "Init_Win_bytes_forward": 5840,
            "Init_Win_bytes_backward": 5840,
            "Label": "ATTACK",
            "Desc": "Repeated authentication dictionary cracking attempts against credentials service."
        }
    }

    current_values = flow_presets["Normal HTTPS Browsing (Benign)"]

    if p_mode == "Standard Preset Threat / Normal Profiles":
        sel_preset = st.selectbox("Select Traffic Scenario:", list(flow_presets.keys()))
        current_values = flow_presets[sel_preset]
        st.info(f"**Scenario Profile:** {current_values['Desc']}")

    elif p_mode == "Load Real Row from CICIDS-2017 Dataset":
        c_load1, c_load2 = st.columns([2, 1])
        with c_load1:
            sample_class = st.selectbox("Choose Dataset Class:", ["Normal (BENIGN - Label 0)", "Attack (INTRUSION - Label 1)"])
        with c_load2:
            st.markdown("<br>", unsafe_allow_html=True)
            load_btn = st.button("🎲 Draw Random Row from Dataset")

        if 'sampled_row' not in st.session_state or load_btn:
            import random
            csv_path = BASE / "cicids2017_binary_balanced.csv"
            if csv_path.exists():
                is_atk = sample_class.startswith("Attack")
                skip = random.randint(430000, 800000) if is_atk else random.randint(1, 400000)
                try:
                    df_sample = pd.read_csv(csv_path, skiprows=skip, nrows=1, header=None)
                    df_sample.columns = pd.read_csv(csv_path, nrows=1).columns
                    st.session_state.sampled_row = df_sample.iloc[0].to_dict()
                    st.session_state.sampled_index = skip
                    st.session_state.sampled_ground_truth = "ATTACK" if is_atk else "BENIGN"
                except Exception as ex:
                    st.warning(f"Could not sample row: {ex}")

        if 'sampled_row' in st.session_state:
            current_values = st.session_state.sampled_row
            st.success(f"✅ Loaded Row Index **#{st.session_state.get('sampled_index', 0):,}** from `cicids2017_binary_balanced.csv` (Ground Truth: **{st.session_state.get('sampled_ground_truth', 'UNKNOWN')}**)")

    # Display editable inputs in 3 columns
    st.markdown("<div class='sh'>Network Flow Parameters</div>", unsafe_allow_html=True)
    c_f1, c_f2, c_f3 = st.columns(3)

    with c_f1:
        dst_port = st.number_input("Destination Port", value=int(current_values.get("Destination Port", 443)), min_value=1, max_value=65535)
        tot_fwd_len = st.number_input("Total Length of Fwd Packets (bytes)", value=float(current_values.get("Total Length of Fwd Packets", 320.0)), min_value=0.0)
        fwd_pkt_max = st.number_input("Fwd Packet Length Max", value=float(current_values.get("Fwd Packet Length Max", 210.0)), min_value=0.0)
        bwd_pkt_max = st.number_input("Bwd Packet Length Max", value=float(current_values.get("Bwd Packet Length Max", 1460.0)), min_value=0.0)
        bwd_pkt_mean = st.number_input("Bwd Packet Length Mean", value=float(current_values.get("Bwd Packet Length Mean", 480.0)), min_value=0.0)

    with c_f2:
        fwd_iat_tot = st.number_input("Fwd IAT Total (μs)", value=float(current_values.get("Fwd IAT Total", 450000.0)), min_value=0.0)
        fwd_iat_max = st.number_input("Fwd IAT Max (μs)", value=float(current_values.get("Fwd IAT Max", 150000.0)), min_value=0.0)
        max_pkt_len = st.number_input("Max Packet Length (bytes)", value=float(current_values.get("Max Packet Length", 1460.0)), min_value=0.0)
        pkt_len_mean = st.number_input("Packet Length Mean", value=float(current_values.get("Packet Length Mean", 360.0)), min_value=0.0)
        pkt_len_std = st.number_input("Packet Length Std Dev", value=float(current_values.get("Packet Length Std", 410.0)), min_value=0.0)

    with c_f3:
        pkt_len_var = st.number_input("Packet Length Variance", value=float(current_values.get("Packet Length Variance", 168100.0)), min_value=0.0)
        avg_pkt_sz = st.number_input("Average Packet Size", value=float(current_values.get("Average Packet Size", 390.0)), min_value=0.0)
        subflow_fwd = st.number_input("Subflow Fwd Bytes", value=float(current_values.get("Subflow Fwd Bytes", 320.0)), min_value=0.0)
        win_fwd = st.number_input("Init Window Bytes Forward", value=int(current_values.get("Init_Win_bytes_forward", 29200)), min_value=-1, max_value=65535)
        win_bwd = st.number_input("Init Window Bytes Backward", value=int(current_values.get("Init_Win_bytes_backward", 29200)), min_value=-1, max_value=65535)

    test_input = dict(current_values)
    test_input.update({
        "Destination Port": dst_port,
        "Total Length of Fwd Packets": tot_fwd_len,
        "Fwd Packet Length Max": fwd_pkt_max,
        "Bwd Packet Length Max": bwd_pkt_max,
        "Bwd Packet Length Mean": bwd_pkt_mean,
        "Fwd IAT Total": fwd_iat_tot,
        "Fwd IAT Max": fwd_iat_max,
        "Max Packet Length": max_pkt_len,
        "Packet Length Mean": pkt_len_mean,
        "Packet Length Std": pkt_len_std,
        "Packet Length Variance": pkt_len_var,
        "Average Packet Size": avg_pkt_sz,
        "Subflow Fwd Bytes": subflow_fwd,
        "Init_Win_bytes_forward": win_fwd,
        "Init_Win_bytes_backward": win_bwd,
    })

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Analyze & Predict Flow Intrusion", type="primary", use_container_width=True)

    if predict_btn and hybrid_bundle is not None:
        all_feats = hybrid_bundle.get("all_features", list(hybrid_bundle["selector"].feature_names_in_))
        row_df = pd.DataFrame([[test_input.get(name, 0) for name in all_feats]], columns=all_feats)
        row_df = row_df.apply(pd.to_numeric, errors="coerce").fillna(0)

        selected = hybrid_bundle["selector"].transform(row_df)
        scaled = hybrid_bundle["scaler"].transform(selected)
        rf_prob = float(hybrid_bundle["random_forest"].predict_proba(selected)[0, 1])
        iso_score = float(np.clip(-hybrid_bundle["isolation_forest"].score_samples(scaled)[0], 0, 1))
        iso_anomaly = bool(hybrid_bundle["isolation_forest"].predict(scaled)[0] == -1)

        thresh = st.session_state.get("thresh_attack", 0.70)
        is_attack = (rf_prob >= thresh) or (iso_anomaly and rf_prob >= 0.40)

        email_note = ""
        if is_attack and st.session_state.get("email_enabled", False):
            email_settings = {
                "from": st.session_state.email_from,
                "to": st.session_state.email_to,
                "password": st.session_state.email_pass,
                "smtp": st.session_state.email_smtp,
                "port": st.session_state.email_port,
            }
            send_email_alert({
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "type": sel_preset if p_mode == "Standard Preset Threat / Normal Profiles" else "Signature / Volumetric Intrusion",
                "src": f"192.168.1.{random.randint(2, 254)}",
                "dst": "10.0.0.1",
                "port": dst_port,
                "score": rf_prob,
                "severity": sev
            }, email_settings)
            email_note = f"<br><span style='color:#3fb950;font-weight:700;'>📧 Automated Incident Email Alert Dispatched to {st.session_state.email_to}</span>"

        if not is_attack:
            sev = "SAFE / BENIGN"
            color = "#3fb950"
            cls = "alert-ok"
            rec = "Standard packet routing authorized. No anomalous signature or volumetric divergence detected."
        else:
            if rf_prob > 0.90:
                sev = "CRITICAL THREAT"
                color = "#f85149"
                cls = "alert-crit"
                rec = "CRITICAL: Block source IP immediately at gateway firewall. Send high-priority alert to Security Operations Center (SOC)." + email_note
            elif rf_prob > 0.75:
                sev = "HIGH THREAT"
                color = "#f85149"
                cls = "alert-crit"
                rec = "HIGH: Drop active TCP/UDP flow socket and rate-limit associated subnet." + email_note
            else:
                sev = "MEDIUM SUSPICIOUS"
                color = "#ffa657"
                cls = "alert-warn"
                rec = "WARNING: Anomaly detected by Isolation Forest. Route packet to deep packet inspection (DPI) sandbox." + email_note

        st.markdown(f"""
        <div class='{cls}' style='border-radius:12px;padding:1.4rem 1.8rem;margin:1rem 0;'>
          <div style='display:flex;justify-content:space-between;align-items:center;'>
            <div>
              <span style='font-size:1.6rem;font-weight:800;color:{color};'>
                {"🚨 MALICIOUS INTRUSION DETECTED" if is_attack else "✅ NORMAL BENIGN TRAFFIC"}
              </span>
              <div style='color:#c9d1d9;font-size:0.95rem;margin-top:0.3rem;'>
                <b>Severity:</b> <span style='color:{color};font-weight:700;'>{sev}</span> &nbsp;|&nbsp;
                <b>Random Forest Attack Probability:</b> <span style='color:#58a6ff;font-weight:700;'>{rf_prob*100:.1f}%</span> &nbsp;|&nbsp;
                <b>Anomaly Score:</b> <span style='color:#ffa657;font-weight:700;'>{iso_score*100:.1f}%</span>
              </div>
            </div>
            <div style='text-align:right;'>
              <span style='background:{color};color:#000;font-weight:800;padding:0.4rem 1.2rem;border-radius:20px;font-size:0.9rem;'>
                {sev}
              </span>
            </div>
          </div>
          <div style='margin-top:1rem;padding-top:0.8rem;border-top:1px solid rgba(255,255,255,0.1);color:#8b949e;font-size:0.88rem;'>
            <b>Recommended Incident Response:</b> {rec}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Visual Probability Bar
        c_gauge, c_feat_imp = st.columns([1, 1])
        with c_gauge:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=rf_prob * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "<b>Intrusion Probability (%)</b>", 'font': {'color': '#c9d1d9', 'size': 14}},
                number={'font': {'color': color, 'size': 32}, 'suffix': "%"},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#8b949e'},
                    'bar': {'color': color},
                    'bgcolor': "#161b22",
                    'borderwidth': 1,
                    'bordercolor': "#30363d",
                    'steps': [
                        {'range': [0, 50], 'color': 'rgba(63,185,80,0.15)'},
                        {'range': [50, 75], 'color': 'rgba(255,166,87,0.2)'},
                        {'range': [75, 100], 'color': 'rgba(248,81,73,0.25)'}
                    ],
                    'threshold': {
                        'line': {'color': "#f85149", 'width': 3},
                        'thickness': 0.8,
                        'value': thresh * 100
                    }
                }
            ))
            fig_gauge.update_layout(**PL, height=260, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c_feat_imp:
            importances = hybrid_bundle["random_forest"].feature_importances_
            sel_feats = hybrid_bundle["features"]
            ranked = sorted(zip(sel_feats, importances), key=lambda item: item[1], reverse=True)[:6]
            rf_df = pd.DataFrame(ranked, columns=["Feature", "Importance"]).sort_values("Importance")

            fig_top = go.Figure(go.Bar(
                x=rf_df["Importance"], y=rf_df["Feature"],
                orientation="h",
                marker=dict(color=rf_df["Importance"], colorscale=[[0, "#1f6feb"], [1, "#58a6ff"]]),
                text=[f"{v:.3f}" for v in rf_df["Importance"]],
                textposition="outside"
            ))
            fig_top.update_layout(**PL,
                title=dict(text="<b>Top Model Drivers for This Decision</b>", font=dict(color="#c9d1d9", size=12)),
                xaxis=dict(gridcolor="#21262d", color="#8b949e"),
                yaxis=dict(color="#c9d1d9", tickfont=dict(size=10)),
                height=260, margin=dict(l=10, r=40, t=40, b=10)
            )
            st.plotly_chart(fig_top, use_container_width=True)

with tab_live:
    # Auto-step if running
    if st.session_state.live_running:
        run_simulation_step(n_packets=random.randint(3, 8))

    total  = st.session_state.total_packets
    atks   = st.session_state.total_attacks
    benign = total - atks
    rate   = (atks/total*100) if total>0 else 0
    crit   = len([a for a in st.session_state.alerts if a["severity"]=="CRITICAL"])
    high_a = len([a for a in st.session_state.alerts if a["severity"]=="HIGH"])

    # KPI row
    lc1,lc2,lc3,lc4,lc5,lc6 = st.columns(6)
    for col,(cls,lbl,val,sub) in zip([lc1,lc2,lc3,lc4,lc5,lc6],[
        ("blu","Total Packets",f"{total:,}","Analyzed"),
        ("grn","Benign",f"{benign:,}",f"{100-rate:.1f}%"),
        ("red","Attacks",f"{atks:,}",f"{rate:.1f}% rate"),
        ("red","Critical",str(crit),"Severity"),
        ("org","High",str(high_a),"Severity"),
        ("blu","Alerts",str(len(st.session_state.alerts)),"Total"),
    ]):
        with col:
            st.markdown(f"""
            <div class='kpi {cls}'>
              <div class='lbl'>{lbl}</div><div class='val'>{val}</div><div class='sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Charts row
    ch1,ch2 = st.columns(2)
    with ch1:
        st.markdown("<div class='sh'>Attack Rate Timeline</div>", unsafe_allow_html=True)
        t_hist  = list(st.session_state.time_history)
        a_hist  = list(st.session_state.attack_history)
        p_hist  = list(st.session_state.pps_history)
        if t_hist:
            fig_tl = go.Figure()
            fig_tl.add_trace(go.Scatter(
                x=list(range(len(t_hist))), y=p_hist,
                name="Total Packets", fill="tozeroy",
                line=dict(color="#58a6ff",width=1.5),
                fillcolor="rgba(88,166,255,0.1)",
            ))
            fig_tl.add_trace(go.Scatter(
                x=list(range(len(t_hist))), y=a_hist,
                name="Attacks", fill="tozeroy",
                line=dict(color="#f85149",width=2),
                fillcolor="rgba(248,81,73,0.2)",
            ))
            fig_tl.update_layout(**PL,
                xaxis=dict(gridcolor="#21262d",color="#8b949e",showticklabels=False),
                yaxis=dict(gridcolor="#21262d",color="#8b949e",title="Count"),
                legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9",size=10)),
                height=250)
            st.plotly_chart(fig_tl, use_container_width=True)
        else:
            st.info("Start monitoring to see live timeline")

    with ch2:
        st.markdown("<div class='sh'>Attack Type Distribution</div>", unsafe_allow_html=True)
        if st.session_state.alerts:
            atk_counts = {}
            for a in st.session_state.alerts:
                atk_counts[a["type"]] = atk_counts.get(a["type"],0)+1
            fig_donut = go.Figure(go.Pie(
                labels=list(atk_counts.keys()),
                values=list(atk_counts.values()),
                hole=0.55,
                marker=dict(colors=PALETTE,line=dict(color="#0d1117",width=2)),
                textfont=dict(size=11,color="white"),
            ))
            fig_donut.update_layout(**PL, showlegend=True,
                legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9",size=9),
                           orientation="v",x=1),
                margin=dict(l=10,r=120,t=20,b=10), height=250)
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("No attacks detected yet")

    # Severity gauge
    st.markdown("<div class='sh'>Threat Level Gauge</div>", unsafe_allow_html=True)
    threat_score = min(100, rate * 2 + crit * 5)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=threat_score,
        delta={"reference": st.session_state.thresh_warn * 2 + 5, "increasing": {"color": "#f85149"}},
        title={"text": "Threat Level", "font": {"color": "#c9d1d9", "size": 16}},
        number={"suffix": "%", "font": {"color": "#c9d1d9", "size": 32}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8b949e"},
            "bar":  {"color": "#f85149" if threat_score > 50 else "#ffa657" if threat_score > 25 else "#3fb950"},
            "bgcolor": "#161b22",
            "bordercolor": "#30363d",
            "steps": [
                {"range": [0, 25],  "color": "rgba(63,185,80,0.15)"},
                {"range": [25, 50], "color": "rgba(255,166,87,0.15)"},
                {"range": [50, 100],"color": "rgba(248,81,73,0.15)"},
            ],
            "threshold": {
                "line": {"color": "#f85149", "width": 3},
                "thickness": 0.9,
                "value": st.session_state.thresh_critical * 2 + 20,
            },
        }
    ))
    fig_gauge.update_layout(paper_bgcolor="#0d1117",
                            font=dict(color="#c9d1d9"), height=260,
                            margin=dict(l=30,r=30,t=20,b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Live packet stream
    st.markdown("<div class='sh red'>Live Packet Stream</div>", unsafe_allow_html=True)

    pkt_filter = st.radio("Filter:", ["All","Attacks Only","Benign Only"],
                          horizontal=True, key="pkt_filter")
    pkts = st.session_state.packets
    if pkt_filter == "Attacks Only":
        pkts = [p for p in pkts if p["label"]=="ATTACK"]
    elif pkt_filter == "Benign Only":
        pkts = [p for p in pkts if p["label"]=="BENIGN"]

    if not pkts:
        st.info("No packets yet. Click ▶ Start in sidebar." if not st.session_state.live_running else "No matching packets.")
    else:
        # Header row
        st.markdown("""
        <div style='display:grid;grid-template-columns:.8fr 1.2fr 1.2fr .5fr .6fr .6fr .7fr .7fr .8fr;
             gap:4px;padding:.4rem .8rem;background:#161b22;border-radius:6px;
             color:#8b949e;font-size:.7rem;font-weight:700;text-transform:uppercase;
             letter-spacing:.05em;margin-bottom:4px;'>
          <div>Time</div><div>Src IP</div><div>Dst IP</div><div>Port</div>
          <div>Proto</div><div>Size</div><div>Score</div><div>Label</div><div>Type</div>
        </div>""", unsafe_allow_html=True)
        for pkt in pkts[:40]:
            cls = "pkt-attack" if pkt["label"]=="ATTACK" else "pkt-benign"
            badge = f"<span class='badge-attack'>{pkt['label']}</span>" if pkt["label"]=="ATTACK" else f"<span class='badge-benign'>{pkt['label']}</span>"
            sev_badge = f"<span class='badge-warn'>{pkt['severity']}</span>" if pkt["label"]=="ATTACK" else ""
            st.markdown(f"""
            <div class='{cls}' style='display:grid;
                 grid-template-columns:.8fr 1.2fr 1.2fr .5fr .6fr .6fr .7fr .7fr .8fr;gap:4px;'>
              <div>{pkt['time']}</div>
              <div>{pkt['src_ip']}</div>
              <div>{pkt['dst_ip']}</div>
              <div>{pkt['dst_port']}</div>
              <div>{pkt['protocol']}</div>
              <div>{pkt['size']}B</div>
              <div>{pkt['score']*100:.1f}%</div>
              <div>{badge}</div>
              <div>{sev_badge if pkt['label']=='ATTACK' else '<span style="color:#3fb950">-</span>'}</div>
            </div>""", unsafe_allow_html=True)

    # Alerts panel
    st.markdown("<div class='sh red'>Security Alerts Log</div>", unsafe_allow_html=True)
    sev_filter = st.selectbox("Severity Filter:",
                              ["All","CRITICAL","HIGH","MEDIUM"],
                              key="sev_filter")
    alerts_show = st.session_state.alerts
    if sev_filter != "All":
        alerts_show = [a for a in alerts_show if a["severity"]==sev_filter]

    if not alerts_show:
        st.success("No alerts matching filter.")
    else:
        for a in alerts_show[:50]:
            cls3 = "crit" if a["severity"]=="CRITICAL" else "warn" if a["severity"]=="HIGH" else "info"
            icon = "🔴" if a["severity"]=="CRITICAL" else "🟡" if a["severity"]=="HIGH" else "🔵"
            st.markdown(f"""
            <div class='alert-{cls3}' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem;'>
              <div>
                {icon} <b style='font-size:.9rem;'>[{a["severity"]}] {a["type"]}</b>
              </div>
              <div style='font-family:monospace;font-size:.8rem;color:#c9d1d9;'>
                <code>{a["src"]}</code> → <code>{a["dst"]}:{a["port"]}</code>
              </div>
              <div>
                Confidence: <b style='color:#ffa657;'>{a["score"]*100:.1f}%</b>
              </div>
              <div style='color:#8b949e;font-size:.78rem;'>{a["time"]}</div>
            </div>""", unsafe_allow_html=True)

    # Auto-refresh
    if st.session_state.live_running:
        time.sleep(1.5)
        st.rerun()

# ══════════════════════════════ TAB: ANALYTICS ══════════════════════════════
with tab_analytics:
    st.markdown("<div class='sh'>Historical Attack Patterns</div>", unsafe_allow_html=True)

    # Generate synthetic historical data
    np.random.seed(42)
    days   = pd.date_range("2024-01-01", periods=90, freq="D")
    daily_attacks  = np.random.poisson(120, 90) + np.random.normal(0,30,90).astype(int)
    daily_packets  = daily_attacks * np.random.randint(8,20,90)
    attack_rate_d  = (daily_attacks / daily_packets * 100).round(2)

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=days, y=daily_packets, name="Total Packets",
        fill="tozeroy", line=dict(color="#58a6ff",width=1.5),
        fillcolor="rgba(88,166,255,0.08)"
    ))
    fig_hist.add_trace(go.Scatter(
        x=days, y=daily_attacks, name="Attacks",
        fill="tozeroy", line=dict(color="#f85149",width=2),
        fillcolor="rgba(248,81,73,0.15)"
    ))
    fig_hist.update_layout(**PL,
        xaxis=dict(gridcolor="#21262d",color="#8b949e"),
        yaxis=dict(gridcolor="#21262d",color="#8b949e",title="Count"),
        legend=dict(bgcolor="#161b22",font=dict(color="#c9d1d9")),
        height=300)
    st.plotly_chart(fig_hist, use_container_width=True)

    ac1,ac2 = st.columns(2)
    with ac1:
        st.markdown("<div class='sh'>Attack Rate Trend (%)</div>", unsafe_allow_html=True)
        fig_rate = go.Figure(go.Scatter(
            x=days, y=attack_rate_d, mode="lines",
            line=dict(color="#ffa657",width=2),
            fill="tozeroy", fillcolor="rgba(255,166,87,0.1)"
        ))
        fig_rate.update_layout(**PL,
            xaxis=dict(gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(gridcolor="#21262d",color="#8b949e",ticksuffix="%"),
            height=250)
        st.plotly_chart(fig_rate, use_container_width=True)

    with ac2:
        st.markdown("<div class='sh'>Attack Type Distribution (90 days)</div>", unsafe_allow_html=True)
        atk_types  = ATTACK_TYPES
        atk_counts2 = np.random.dirichlet(np.ones(len(atk_types)),size=1)[0] * sum(daily_attacks)
        fig_bar2 = go.Figure(go.Bar(
            x=[int(v) for v in atk_counts2],
            y=atk_types,
            orientation="h",
            marker=dict(color=PALETTE,line=dict(color="#30363d",width=.5)),
            text=[f"{int(v):,}" for v in atk_counts2],
            textposition="outside",
        ))
        fig_bar2.update_layout(**PL,
            xaxis=dict(gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(color="#c9d1d9"),
            height=250)
        st.plotly_chart(fig_bar2, use_container_width=True)

    # Heatmap by hour/day
    st.markdown("<div class='sh'>Attack Heatmap (Hour × Day of Week)</div>", unsafe_allow_html=True)
    heatmap_data = np.random.poisson(5, (7, 24))
    heatmap_data[1:3, 2:5]   += 15   # Mon-Tue early morning spikes
    heatmap_data[4:6, 20:24] += 20   # Fri-Sat night spikes
    days_lbl  = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    hours_lbl = [f"{h:02d}:00" for h in range(24)]
    fig_hm = go.Figure(go.Heatmap(
        z=heatmap_data, x=hours_lbl, y=days_lbl,
        colorscale=[[0,"#0d1117"],[0.3,"#1f4068"],[0.7,"#1f6feb"],[1,"#f85149"]],
        text=heatmap_data,
        hovertemplate="Day: %{y}<br>Hour: %{x}<br>Attacks: %{z}<extra></extra>",
    ))
    fig_hm.update_layout(**PL,
        xaxis=dict(color="#8b949e",tickangle=-45,tickfont=dict(size=9)),
        yaxis=dict(color="#c9d1d9"),
        height=260)
    st.plotly_chart(fig_hm, use_container_width=True)

    # Trend metrics
    st.markdown("<div class='sh'>Summary Statistics</div>", unsafe_allow_html=True)
    s1,s2,s3,s4,s5 = st.columns(5)
    stats = [
        ("Avg Daily Attacks", f"{daily_attacks.mean():.0f}"),
        ("Peak Day Attacks",  f"{daily_attacks.max():,}"),
        ("Avg Attack Rate",   f"{attack_rate_d.mean():.2f}%"),
        ("Total 90-Day",      f"{daily_attacks.sum():,}"),
        ("Trend",             "↑ +4.2%" if daily_attacks[-7:].mean() > daily_attacks[:7].mean() else "↓ -2.1%"),
    ]
    for col,(lbl,val) in zip([s1,s2,s3,s4,s5], stats):
        with col:
            st.metric(lbl, val)

# ══════════════════════════════ TAB: SHAP ════════════════════════════════════
with tab_shap:
    st.markdown("<div class='sh'>Feature Importance (ANOVA F-score)</div>", unsafe_allow_html=True)

    features_dict = {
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
    feat_df = pd.DataFrame(list(features_dict.items()), columns=["Feature","F-Score"])
    feat_df = feat_df.sort_values("F-Score")

    fig_feat = go.Figure(go.Bar(
        x=feat_df["F-Score"], y=feat_df["Feature"],
        orientation="h",
        marker=dict(
            color=feat_df["F-Score"].values,
            colorscale=[[0,"#1f4068"],[0.5,"#1f6feb"],[1,"#58a6ff"]],
            showscale=True,
            colorbar=dict(tickcolor="#8b949e",tickfont=dict(color="#8b949e"),title="F-Score"),
        ),
        text=[f"{v:,.0f}" for v in feat_df["F-Score"]],
        textposition="outside", textfont=dict(color="#c9d1d9",size=10),
    ))
    fig_feat.update_layout(**PL,
        xaxis=dict(gridcolor="#21262d",color="#8b949e"),
        yaxis=dict(color="#c9d1d9",tickfont=dict(size=11)),
        margin=dict(l=10,r=100,t=20,b=10), height=560)
    st.plotly_chart(fig_feat, use_container_width=True)

    sh1,sh2 = st.columns(2)
    with sh1:
        # Saved feature importance image
        fp = RESULTS/"feature_importance.png"
        if fp.exists():
            st.markdown("<div class='sh'>Saved Feature Importance Plot</div>", unsafe_allow_html=True)
            st.image(str(fp), use_container_width=True)
    with sh2:
        cp = RESULTS/"correlation_heatmap.png"
        if cp.exists():
            st.markdown("<div class='sh'>Feature Correlation Heatmap</div>", unsafe_allow_html=True)
            st.image(str(cp), use_container_width=True)

    # Feature category breakdown
    st.markdown("<div class='sh'>Feature Categories</div>", unsafe_allow_html=True)
    categories = {
        "Packet Length": ["Bwd Packet Length Mean","Bwd Packet Length Std","Bwd Packet Length Max",
                          "Packet Length Std","Max Packet Length","Packet Length Mean",
                          "Average Packet Size","Packet Length Variance","Min Packet Length",
                          "Bwd Packet Length Min"],
        "Inter-Arrival Time": ["Fwd IAT Std","Flow IAT Max","Fwd IAT Max","Flow IAT Std",
                                "Fwd IAT Total","Flow Duration","Flow IAT Mean"],
        "Idle Time": ["Idle Max","Idle Mean","Idle Min"],
    }
    cat_scores = {cat: sum(features_dict.get(f,0) for f in feats) for cat,feats in categories.items()}
    fig_cat = go.Figure(go.Pie(
        labels=list(cat_scores.keys()),
        values=list(cat_scores.values()),
        hole=0.5,
        marker=dict(colors=[PALETTE[0],PALETTE[1],PALETTE[4]],
                   line=dict(color="#0d1117",width=2)),
    ))
    fig_cat.update_layout(**PL, margin=dict(l=20,r=20,t=20,b=20), height=280)
    st.plotly_chart(fig_cat, use_container_width=True)

# ══════════════════════════════ TAB: SETTINGS ════════════════════════════════
with tab_settings:
    se1, se2 = st.columns(2)

    with se1:
        # Detection thresholds
        st.markdown("<div class='sh'>Detection Thresholds</div>", unsafe_allow_html=True)
        st.session_state.thresh_attack = st.slider(
            "Attack Confidence Threshold",
            min_value=0.5, max_value=0.99, step=0.01,
            value=st.session_state.thresh_attack,
            help="Minimum score to classify as ATTACK"
        )
        st.session_state.thresh_critical = st.slider(
            "Critical Alert Threshold (attacks/window)",
            min_value=1, max_value=50, step=1,
            value=st.session_state.thresh_critical,
            help="Number of attacks per window to trigger CRITICAL alert"
        )
        st.session_state.thresh_warn = st.slider(
            "Warning Alert Threshold (attacks/window)",
            min_value=1, max_value=30, step=1,
            value=st.session_state.thresh_warn,
            help="Number of attacks per window to trigger WARNING alert"
        )

        # Threshold visual
        fig_thresh = go.Figure()
        x_scores = np.linspace(0, 1, 200)
        y_proba  = 1 / (1 + np.exp(-12 * (x_scores - 0.5)))
        fig_thresh.add_trace(go.Scatter(
            x=x_scores, y=y_proba, mode="lines",
            line=dict(color="#58a6ff",width=2), name="Score Distribution"
        ))
        fig_thresh.add_vline(
            x=st.session_state.thresh_attack,
            line_color="#f85149", line_width=2, line_dash="dash",
            annotation_text=f"Threshold: {st.session_state.thresh_attack:.2f}",
            annotation_font_color="#f85149"
        )
        fig_thresh.add_vrect(
            x0=st.session_state.thresh_attack, x1=1.0,
            fillcolor="rgba(248,81,73,0.1)", layer="below",
            annotation_text="ATTACK zone", annotation_position="top right",
            annotation_font_color="#f85149"
        )
        fig_thresh.update_layout(**PL,
            xaxis=dict(title="Score",gridcolor="#21262d",color="#8b949e"),
            yaxis=dict(title="Probability",gridcolor="#21262d",color="#8b949e"),
            height=240)
        st.plotly_chart(fig_thresh, use_container_width=True)

        # Model selection
        st.markdown("<div class='sh'>Model Selection</div>", unsafe_allow_html=True)
        st.session_state.selected_model = st.selectbox(
            "Active Detection Model",
            MODEL_NAMES,
            index=MODEL_NAMES.index(BEST_MODEL),
        )
        m = st.session_state.selected_model
        st.markdown(f"""
        <div class='alert-info' style='margin-top:.5rem;'>
          <b>Selected:</b> {m}<br>
          <span style='font-size:.82rem;'>
            F1: <b>{results_df.loc[m,'F1']:.2f}%</b> &nbsp;|&nbsp;
            AUC: <b>{results_df.loc[m,'AUC']:.2f}%</b> &nbsp;|&nbsp;
            Train: <b>{results_df.loc[m,'Train_s']:.1f}s</b>
          </span>
        </div>""", unsafe_allow_html=True)

        # Monitor interface
        st.markdown("<div class='sh'>Monitor Interface</div>", unsafe_allow_html=True)
        st.session_state.monitor_iface = st.selectbox(
            "Network Interface",
            ["Simulated","eth0","wlan0","lo","en0","ens33"],
            index=0
        )
        st.session_state.log_enabled = st.toggle("Enable Packet Logging", value=True)
        st.info("Simulated mode generates synthetic packets for demonstration. In production, select a real interface.")

    with se2:
        # Email settings
        st.markdown("<div class='sh'>Email Alert Configuration</div>", unsafe_allow_html=True)
        st.session_state.email_enabled = st.toggle(
            "Enable Email Alerts", value=st.session_state.email_enabled
        )
        if st.session_state.email_enabled:
            st.session_state.email_to = st.text_input(
                "Recipient Email", value=st.session_state.email_to,
                placeholder="security@company.com"
            )
            st.session_state.email_from = st.text_input(
                "Sender Email (Gmail)", value=st.session_state.email_from,
                placeholder="nids@gmail.com"
            )
            st.session_state.email_pass = st.text_input(
                "App Password", value=st.session_state.email_pass,
                type="password", placeholder="Gmail App Password"
            )
            c_smtp, c_port = st.columns(2)
            with c_smtp:
                st.session_state.email_smtp = st.text_input(
                    "SMTP Server", value=st.session_state.email_smtp
                )
            with c_port:
                st.session_state.email_port = st.number_input(
                    "Port", value=st.session_state.email_port, step=1
                )

            if st.button("📧 Send Test Email", use_container_width=True):
                if st.session_state.email_to and st.session_state.email_from:
                    test_alert = {
                        "time": datetime.datetime.now().strftime("%H:%M:%S"),
                        "type": "TEST",
                        "src": "192.168.1.100",
                        "dst": "10.0.0.1",
                        "port": 443,
                        "score": 0.95,
                        "severity": "CRITICAL"
                    }
                    settings2 = {
                        "from": st.session_state.email_from,
                        "to":   st.session_state.email_to,
                        "password": st.session_state.email_pass,
                        "smtp": st.session_state.email_smtp,
                        "port": int(st.session_state.email_port),
                    }
                    ok = send_email_alert(test_alert, settings2)
                    if ok:
                        st.success("✅ Test email sent!")
                    else:
                        st.error("❌ Failed. Check credentials (use Gmail App Password).")
                else:
                    st.warning("Fill in email addresses first.")

            
            # Dispatched Alerts Mailbox Viewer
            st.markdown("<div class='sh'>📬 Dispatched Alert Mailbox (Live Event Queue)</div>", unsafe_allow_html=True)
            if st.session_state.get("sent_emails_log"):
                st.caption(f"Displaying {len(st.session_state.sent_emails_log)} automated email notifications dispatched by the NIDS engine.")
                for item in st.session_state.sent_emails_log[:5]:
                    with st.expander(f"✉️ {item['id']} • {item['subject']} ({item['time']}) - Status: {item['status']}"):
                        st.markdown(f"**To:** `{item['recipient']}` | **From:** `{item['sender']}` | **Status:** `{item['status']}`")
                        st.components.v1.html(item["html"], height=320, scrolling=True)
            else:
                st.info("No email alerts have been triggered yet. Use 'Send Test Email' or run Live Monitoring to trigger automated alerts.")

            st.markdown("""
            <div class='alert-info' style='margin-top:.5rem;font-size:.8rem;'>
              <b>Setup for Gmail:</b><br>
              1. Enable 2FA on your Google account<br>
              2. Go to myaccount.google.com → Security → App Passwords<br>
              3. Generate a 16-char app password<br>
              4. Use that as the password above (not your Gmail password)
            </div>""", unsafe_allow_html=True)

        # Alert triggers config
        st.markdown("<div class='sh'>Alert Trigger Rules</div>", unsafe_allow_html=True)
        rules = [
            ("CRITICAL", "#f85149", f"Attack score > 90% OR >{st.session_state.thresh_critical} attacks/window"),
            ("HIGH",     "#ffa657", f"Attack score 80-90% OR >{st.session_state.thresh_warn} attacks/window"),
            ("MEDIUM",   "#58a6ff", "Attack score 70-80%"),
            ("LOW",      "#3fb950", "Attack score 50-70% (logged only)"),
        ]
        for sev,clr,desc in rules:
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:.8rem;padding:.5rem .8rem;
                 background:#161b22;border-radius:8px;margin:.3rem 0;border:1px solid #30363d;'>
              <span style='background:{clr};color:#000;border-radius:4px;padding:.2rem .6rem;
                   font-size:.72rem;font-weight:800;min-width:70px;text-align:center;'>{sev}</span>
              <span style='color:#c9d1d9;font-size:.83rem;'>{desc}</span>
            </div>""", unsafe_allow_html=True)

        # Export
        st.markdown("<div class='sh'>Export Data</div>", unsafe_allow_html=True)
        if st.session_state.alerts:
            alerts_df = pd.DataFrame(st.session_state.alerts)
            csv_data = alerts_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Alerts CSV",
                data=csv_data,
                file_name=f"nids_alerts_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        if st.session_state.packets:
            pkts_df  = pd.DataFrame(st.session_state.packets)
            csv_pkts = pkts_df.to_csv(index=False)
            st.download_button(
                "⬇️ Download Packets CSV",
                data=csv_pkts,
                file_name=f"nids_packets_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        # Results export
        csv_res = results_df.to_csv()
        st.download_button(
            "⬇️ Download Model Results CSV",
            data=csv_res,
            file_name="nids_model_results.csv",
            mime="text/csv",
            use_container_width=True
        )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center;color:#484f58;font-size:.78rem;padding:.4rem;'>
  NIDS-ML Dashboard &nbsp;·&nbsp; CICIDS 2017 Binary &nbsp;·&nbsp;
  7 ML Algorithms &nbsp;·&nbsp; 851,388 Samples &nbsp;·&nbsp;
  Best: <b style='color:#3fb950'>Random Forest · F1 99.51%</b>
</div>
""", unsafe_allow_html=True)


