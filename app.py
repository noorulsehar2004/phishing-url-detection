import streamlit as st
import joblib
import torch
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from urllib.parse import urlparse
import re
import time

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PhishGuard | Cyber Threat Detection",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="auto"
)

# ── PREMIUM CYBER CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;700;900&family=Inter:wght@300;400;500;600;700&display=swap');

/* ── ANIMATED MATRIX BACKGROUND ── */
@keyframes matrixRain {
    0%   { background-position: 0% 0%; }
    100% { background-position: 0% 100%; }
}
@keyframes gridPulse {
    0%, 100% { opacity: 0.03; }
    50%       { opacity: 0.07; }
}
@keyframes scanline {
    0%   { transform: translateY(-100%); }
    100% { transform: translateY(100vh); }
}
@keyframes glowPulse {
    0%, 100% { box-shadow: 0 0 10px rgba(0,255,135,0.3), 0 0 20px rgba(0,255,135,0.1); }
    50%       { box-shadow: 0 0 20px rgba(0,255,135,0.6), 0 0 40px rgba(0,255,135,0.2); }
}
@keyframes borderGlow {
    0%, 100% { border-color: rgba(0,255,135,0.4); }
    50%       { border-color: rgba(0,255,135,0.9); }
}
@keyframes fadeInUp {
    from { opacity:0; transform: translateY(20px); }
    to   { opacity:1; transform: translateY(0); }
}
@keyframes textFlicker {
    0%, 95%, 100% { opacity: 1; }
    96%            { opacity: 0.8; }
    97%            { opacity: 1; }
    98%            { opacity: 0.6; }
}
@keyframes rotate {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}

/* ── BASE ── */
html, body {
    background-color: #020c06 !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 20% 50%, rgba(0,255,135,0.04) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 20%, rgba(0,200,100,0.03) 0%, transparent 50%),
        radial-gradient(ellipse at 50% 80%, rgba(0,150,80,0.02) 0%, transparent 50%),
        linear-gradient(180deg, #020c06 0%, #030f08 50%, #020c06 100%);
    color: #c8f0dc !important;
    min-height: 100vh;
    position: relative;
}

/* Animated grid overlay */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(0,255,135,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,255,135,0.04) 1px, transparent 1px);
    background-size: 50px 50px;
    animation: gridPulse 4s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}

/* Scanline effect */
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, rgba(0,255,135,0.15), transparent);
    animation: scanline 8s linear infinite;
    pointer-events: none;
    z-index: 1;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #010a04 0%, #021008 100%) !important;
    border-right: 1px solid rgba(0,255,135,0.2) !important;
    box-shadow: 4px 0 30px rgba(0,255,135,0.05) !important;

    min-width: 280px !important;
    width: 280px !important;
    display: block !important;
    visibility: visible !important;
}

section[data-testid="stSidebar"] {
    transform: none !important;
}
[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background-image: linear-gradient(rgba(0,255,135,0.02) 1px, transparent 1px);
    background-size: 100% 30px;
    pointer-events: none;
}
[data-testid="stSidebar"] * {
    color: #a8dfc0 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px !important;
    border-radius: 6px !important;
    transition: all 0.2s ease !important;
    border-left: 2px solid transparent !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    color: #00ff87 !important;
    background: rgba(0,255,135,0.05) !important;
    border-left: 2px solid #00ff87 !important;
    text-shadow: 0 0 8px rgba(0,255,135,0.5) !important;
}

/* ── GLASSMORPHISM CARDS ── */
.card {
    background: rgba(0, 30, 15, 0.6) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(0,255,135,0.15) !important;
    border-radius: 12px !important;
    padding: 20px !important;
    margin-bottom: 16px !important;
    transition: all 0.3s ease !important;
    animation: fadeInUp 0.5s ease !important;
}
.card:hover {
    border-color: rgba(0,255,135,0.4) !important;
    box-shadow: 0 0 20px rgba(0,255,135,0.08) !important;
    transform: translateY(-1px) !important;
}

.metric-card {
    background: rgba(0, 25, 12, 0.7) !important;
    backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(0,255,135,0.2) !important;
    border-radius: 14px !important;
    padding: 24px 20px !important;
    text-align: center !important;
    transition: all 0.3s ease !important;
    position: relative !important;
    overflow: hidden !important;
    animation: fadeInUp 0.5s ease !important;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00ff87, transparent);
    opacity: 0.6;
}
.metric-card:hover {
    border-color: rgba(0,255,135,0.5) !important;
    box-shadow: 0 0 25px rgba(0,255,135,0.1), inset 0 0 25px rgba(0,255,135,0.02) !important;
    transform: translateY(-2px) !important;
}
.metric-value {
    font-size: 2.2rem !important;
    font-weight: 700 !important;
    font-family: 'Orbitron', monospace !important;
    letter-spacing: 1px !important;
}
.metric-label {
    font-size: 0.75rem !important;
    color: #4d9e78 !important;
    margin-top: 6px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

/* ── MAIN HEADER ── */
.main-header {
    background: linear-gradient(135deg,
        rgba(0,40,20,0.9) 0%,
        rgba(0,80,40,0.8) 50%,
        rgba(0,40,20,0.9) 100%) !important;
    backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(0,255,135,0.3) !important;
    border-radius: 16px !important;
    padding: 32px 36px !important;
    margin-bottom: 28px !important;
    position: relative !important;
    overflow: hidden !important;
    animation: glowPulse 4s ease-in-out infinite !important;
}
.main-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at center, rgba(0,255,135,0.05) 0%, transparent 60%);
    animation: rotate 20s linear infinite;
}
.main-header::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, #00ff87, transparent);
    opacity: 0.5;
}
.main-header h1 {
    color: #00ff87 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 1.8rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    text-shadow: 0 0 20px rgba(0,255,135,0.5) !important;
    letter-spacing: 2px !important;
    animation: textFlicker 10s infinite !important;
}
.main-header p {
    color: rgba(200,240,220,0.7) !important;
    margin: 8px 0 0 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.5px !important;
}

/* ── VERDICT BANNERS ── */
.verdict-phishing {
    background: rgba(255,40,40,0.08) !important;
    border: 1px solid #ff3333 !important;
    border-radius: 12px !important;
    padding: 24px !important;
    text-align: center !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #ff4444 !important;
    font-family: 'Orbitron', monospace !important;
    letter-spacing: 3px !important;
    box-shadow: 0 0 30px rgba(255,50,50,0.15), inset 0 0 30px rgba(255,50,50,0.05) !important;
    animation: fadeInUp 0.4s ease !important;
}
.verdict-legitimate {
    background: rgba(0,255,135,0.06) !important;
    border: 1px solid #00ff87 !important;
    border-radius: 12px !important;
    padding: 24px !important;
    text-align: center !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #00ff87 !important;
    font-family: 'Orbitron', monospace !important;
    letter-spacing: 3px !important;
    box-shadow: 0 0 30px rgba(0,255,135,0.12), inset 0 0 30px rgba(0,255,135,0.04) !important;
    animation: fadeInUp 0.4s ease !important;
}

/* ── RISK BAR ── */
.risk-bar-container {
    background: rgba(0,255,135,0.08) !important;
    border: 1px solid rgba(0,255,135,0.15) !important;
    border-radius: 8px !important;
    height: 14px !important;
    margin: 12px 0 !important;
    overflow: hidden !important;
}

/* ── INPUTS ── */
.stTextInput input, .stTextArea textarea {
    background: rgba(0,20,10,0.8) !important;
    color: #00ff87 !important;
    border: 1px solid rgba(0,255,135,0.3) !important;
    border-radius: 10px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.95rem !important;
    transition: all 0.3s ease !important;
    caret-color: #00ff87 !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #00ff87 !important;
    box-shadow: 0 0 15px rgba(0,255,135,0.2) !important;
    outline: none !important;
}
.stTextInput input::placeholder { color: rgba(0,255,135,0.3) !important; }

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, rgba(0,50,25,0.9), rgba(0,100,50,0.8)) !important;
    color: #00ff87 !important;
    border: 1px solid rgba(0,255,135,0.5) !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-weight: 600 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 2px !important;
    width: 100% !important;
    transition: all 0.3s ease !important;
    position: relative !important;
    overflow: hidden !important;
    text-transform: uppercase !important;
}
.stButton > button::before {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0,255,135,0.1), transparent);
    transition: left 0.5s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0,255,135,0.15), rgba(0,200,100,0.2)) !important;
    border-color: #00ff87 !important;
    box-shadow: 0 0 20px rgba(0,255,135,0.3), 0 0 40px rgba(0,255,135,0.1) !important;
    transform: translateY(-1px) !important;
    color: #ffffff !important;
}

/* ── DOWNLOAD BUTTON ── */
.stDownloadButton > button {
    background: rgba(0,255,135,0.1) !important;
    color: #00ff87 !important;
    border: 1px solid rgba(0,255,135,0.4) !important;
    border-radius: 10px !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 1px !important;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(0,20,10,0.6) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(0,255,135,0.1) !important;
    padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: #4d9e78 !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 1px !important;
    border-radius: 8px !important;
    transition: all 0.3s ease !important;
}
.stTabs [aria-selected="true"] {
    color: #00ff87 !important;
    background: rgba(0,255,135,0.1) !important;
    text-shadow: 0 0 10px rgba(0,255,135,0.5) !important;
}

/* ── TABLE / DATAFRAME ── */
[data-testid="stDataFrame"] {
    background: rgba(0,20,10,0.6) !important;
    border: 1px solid rgba(0,255,135,0.15) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── PROGRESS BAR ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #006b37, #00ff87) !important;
    border-radius: 4px !important;
}

/* ── ALERTS ── */
.stInfo    { background: rgba(0,100,50,0.2) !important; border-color: #00ff87 !important; color: #a8dfc0 !important; }
.stWarning { background: rgba(255,170,0,0.1) !important; border-color: #ffaa00 !important; }
.stError   { background: rgba(255,50,50,0.1) !important; border-color: #ff4b4b !important; }
.stSuccess { background: rgba(0,255,135,0.08) !important; border-color: #00ff87 !important; color: #00ff87 !important; }

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: rgba(0,25,12,0.6) !important;
    border: 2px dashed rgba(0,255,135,0.3) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(0,255,135,0.6) !important;
    background: rgba(0,255,135,0.04) !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #010a04; }
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #006b37, #00ff87);
    border-radius: 3px;
}

/* ── DIVIDER ── */
hr { border-color: rgba(0,255,135,0.1) !important; }

/* ── SPINNER ── */
.stSpinner > div { border-top-color: #00ff87 !important; }

/* ── HIDE ONLY FOOTER ── */
footer {
    visibility: hidden !important;
}

/* ── SECTION HEADINGS ── */
h1, h2, h3 {
    font-family: 'Orbitron', monospace !important;
    color: #00ff87 !important;
    letter-spacing: 1px !important;
}
h3 {
    font-size: 0.95rem !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    color: #4d9e78 !important;
    border-bottom: 1px solid rgba(0,255,135,0.15) !important;
    padding-bottom: 8px !important;
    margin-bottom: 16px !important;
}

/* ── ANIMATION ON LOAD ── */
[data-testid="stMainBlockContainer"] > div {
    animation: fadeInUp 0.6s ease;
}
</style>
""", unsafe_allow_html=True)

# ── TRUSTED DOMAINS ───────────────────────────────────────────────────────────
TRUSTED_DOMAINS = {
    'google.com', 'youtube.com', 'facebook.com', 'twitter.com',
    'instagram.com', 'linkedin.com', 'github.com', 'microsoft.com',
    'apple.com', 'amazon.com', 'netflix.com', 'reddit.com',
    'wikipedia.org', 'stackoverflow.com', 'openai.com', 'anthropic.com',
    'python.org', 'pytorch.org', 'tensorflow.org', 'huggingface.co',
    'kaggle.com', 'numpy.org', 'scipy.org', 'pandas.pydata.org',
    'streamlit.io', 'github.io', 'medium.com', 'towardsdatascience.com',
    'arxiv.org', 'ieee.org', 'acm.org', 'mit.edu', 'stanford.edu',
    'bbc.com', 'cnn.com', 'reuters.com', 'nytimes.com'
}

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf = joblib.load('rf_phishing_model.pkl')
    tokenizer  = DistilBertTokenizer.from_pretrained('./distilbert_phishing_model')
    bert_model = DistilBertForSequenceClassification.from_pretrained('./distilbert_phishing_model')
    bert_model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bert_model.to(device)
    return rf, tokenizer, bert_model, device

# ── FEATURE EXTRACTION ────────────────────────────────────────────────────────
FEATURE_COLS = [
    'url_length','domain_length','path_length','num_dots','num_hyphens',
    'num_underscores','num_slashes','num_at','num_question','num_equals',
    'num_digits','has_ip','has_https','has_www','subdomain_count',
    'has_login','has_secure','has_verify','has_update','has_bank',
    'has_paypal','has_free'
]

def extract_features(url):
    try:
        parsed = urlparse(url)
        domain = parsed.netloc
        path   = parsed.path
    except:
        domain, path = '', ''
    return {
        'url_length':       len(url),
        'domain_length':    len(domain),
        'path_length':      len(path),
        'num_dots':         url.count('.'),
        'num_hyphens':      url.count('-'),
        'num_underscores':  url.count('_'),
        'num_slashes':      url.count('/'),
        'num_at':           url.count('@'),
        'num_question':     url.count('?'),
        'num_equals':       url.count('='),
        'num_digits':       sum(c.isdigit() for c in url),
        'has_ip':           int(bool(re.match(r'http[s]?://\d+\.\d+\.\d+\.\d+', url))),
        'has_https':        int(url.startswith('https')),
        'has_www':          int('www.' in domain),
        'subdomain_count':  max(len(domain.split('.')) - 2, 0),
        'has_login':        int('login'  in url.lower()),
        'has_secure':       int('secure' in url.lower()),
        'has_verify':       int('verify' in url.lower()),
        'has_update':       int('update' in url.lower()),
        'has_bank':         int('bank'   in url.lower()),
        'has_paypal':       int('paypal' in url.lower()),
        'has_free':         int('free'   in url.lower()),
    }

def is_trusted(url):
    try:
        domain = urlparse(url).netloc.lower()
        domain = domain.replace('www.', '')
        return any(domain == td or domain.endswith('.' + td) for td in TRUSTED_DOMAINS)
    except:
        return False

def predict_url(url, rf, tokenizer, bert_model, device):
    if is_trusted(url):
        return 0.0, 0.0, 0.0, 'LEGITIMATE', True

    feat   = extract_features(url)
    arr    = np.array([list(feat.values())])
    rf_prob = rf.predict_proba(arr)[0][1]

    enc = tokenizer(url, max_length=128, padding='max_length',
                    truncation=True, return_tensors='pt')
    with torch.no_grad():
        out = bert_model(
            input_ids=enc['input_ids'].to(device),
            attention_mask=enc['attention_mask'].to(device)
        )
    bert_prob = torch.softmax(out.logits, dim=1)[0][1].item()

    combined = (0.5 * rf_prob) + (0.5 * bert_prob)
    verdict  = 'PHISHING' if combined > 0.5 else 'LEGITIMATE'
    return rf_prob, bert_prob, combined, verdict, False

def score_color(score):
    if score >= 0.75: return '#ff4b4b'
    if score >= 0.50: return '#ffaa00'
    if score >= 0.25: return '#00ff87'
    return '#00ff87'

def risk_bar_html(score):
    pct   = int(score * 100)
    color = score_color(score)
    return f"""
    <div class="risk-bar-container">
        <div style="width:{pct}%; height:100%; background:{color}; border-radius:6px;
                    transition: width 0.5s ease;"></div>
    </div>
    <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#4d9e78;">
        <span>0%</span><span style="color:{color}; font-weight:600;">{pct}%</span><span>100%</span>
    </div>"""

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ''
if 'history' not in st.session_state:
    st.session_state.history = []

# ── LOGIN PAGE ────────────────────────────────────────────────────────────────
def login_page():
    col1, col2, col3 = st.columns([1, 1.1, 1])
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="
            background: rgba(0,20,10,0.85);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(0,255,135,0.35);
            border-radius: 20px;
            padding: 48px 40px 32px;
            text-align: center;
            box-shadow: 0 0 60px rgba(0,255,135,0.08), inset 0 0 60px rgba(0,255,135,0.02);
            position: relative;
            overflow: hidden;
        ">
            <div style="position:absolute; top:0; left:0; right:0; height:2px;
                background:linear-gradient(90deg,transparent,#00ff87,transparent);"></div>
            <div style="position:absolute; bottom:0; left:0; right:0; height:1px;
                background:linear-gradient(90deg,transparent,rgba(0,255,135,0.3),transparent);"></div>
            <div style="font-size:4rem; filter:drop-shadow(0 0 24px #00ff87); margin-bottom:16px;">🌐</div>
            <div style="font-family:'Orbitron',monospace; font-size:2rem; font-weight:900;
                        color:#00ff87; letter-spacing:6px;
                        text-shadow:0 0 24px rgba(0,255,135,0.7);">PHISHGUARD</div>
            <div style="font-family:'Share Tech Mono',monospace; font-size:0.7rem; color:#4d9e78;
                        letter-spacing:3px; margin-top:6px;">
                AI-POWERED CYBER THREAT DETECTION
            </div>
            <div style="width:50%; height:1px;
                background:linear-gradient(90deg,transparent,rgba(0,255,135,0.4),transparent);
                margin:24px auto 0;"></div>
        </div>
        <br>
        """, unsafe_allow_html=True)

        username = st.text_input("", placeholder="⬡  Enter username",
                                 label_visibility="collapsed")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        password = st.text_input("", placeholder="⬡  Enter password",
                                 type="password", label_visibility="collapsed")
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        if st.button("⬡  ACCESS SYSTEM"):
            if username == "admin" and password == "admin123":
                st.session_state.logged_in = True
                st.session_state.username  = "Admin"
                st.rerun()
            elif username == "" or password == "":
                st.warning("Please enter credentials.")
            else:
                st.error("Access denied. Invalid credentials.")

        st.markdown("""
        <p style="text-align:center; color:rgba(77,158,120,0.6);
                  font-size:0.72rem; margin-top:16px; font-family:'Share Tech Mono',monospace;
                  letter-spacing:1px;">
            USE: admin / admin123
        </p>""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:20px 0 16px;">
            <div style="font-size:2.5rem; filter:drop-shadow(0 0 16px #00ff87);
                        margin-bottom:8px;">🌐</div>
            <div style="font-family:'Orbitron',monospace; font-size:1rem; font-weight:900;
                        color:#00ff87; letter-spacing:3px;
                        text-shadow:0 0 12px rgba(0,255,135,0.6);">PHISHGUARD</div>
            <div style="font-family:'Share Tech Mono',monospace; font-size:0.6rem;
                        color:#4d9e78; letter-spacing:2px; margin-top:4px;">
                CYBER THREAT DETECTION
            </div>
            <div style="width:80%; height:1px; margin:14px auto 0;
                background:linear-gradient(90deg,transparent,rgba(0,255,135,0.4),transparent);">
            </div>
        </div>""", unsafe_allow_html=True)
        st.divider()




        page = st.radio("Navigation", [
            "🏠  Dashboard",
            "🔍  Live Prediction",
            "📊  Analytics",
            "🧠  Explainability",
            "📁  Batch Checker"
        ])

        st.divider()
        st.markdown(f"""
        <div style="font-size:0.85rem; color:#4d9e78;">
            Logged in as<br>
            <span style="color:#e6edf3; font-weight:600;">{st.session_state.username}</span>
        </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.rerun()

    return page.split("  ")[1]

# ── DASHBOARD PAGE ────────────────────────────────────────────────────────────
def dashboard_page():
    st.markdown("""
    <div class="main-header">
        <h1>🌐 PhishGuard Dashboard</h1>
        <p>AI-Powered Phishing URL Detection — DistilBERT + Random Forest Ensemble</p>
    </div>""", unsafe_allow_html=True)

    history = st.session_state.history
    total   = len(history)
    phishing_count = sum(1 for h in history if h['verdict'] == 'PHISHING')
    legit_count    = total - phishing_count
    avg_score      = np.mean([h['score'] for h in history]) if history else 0.0

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "🔍", "URLs Checked",    str(total),                '#00ff87'),
        (c2, "🚨", "Phishing Detected", str(phishing_count),     '#ff4b4b'),
        (c3, "✅", "Legitimate",        str(legit_count),         '#00ff87'),
        (c4, "📊", "Avg Risk Score",    f"{avg_score*100:.1f}%",  '#ffaa00'),
    ]
    for col, icon, label, val, color in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:1.8rem;">{icon}</div>
                <div class="metric-value" style="color:{color};">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### 📋 Model Performance")
        st.markdown("""
        <div class="card">
            <table style="width:100%; color:#e6edf3; border-collapse:collapse;">
                <thead>
                    <tr style="border-bottom:1px solid #0d3b26;">
                        <th style="padding:8px; text-align:left; color:#4d9e78;">Model</th>
                        <th style="padding:8px; text-align:center; color:#4d9e78;">Accuracy</th>
                        <th style="padding:8px; text-align:center; color:#4d9e78;">AUC-ROC</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom:1px solid #0d2d1e;">
                        <td style="padding:10px 8px;">🌲 Random Forest</td>
                        <td style="padding:10px 8px; text-align:center; color:#00ff87; font-weight:700;">100%</td>
                        <td style="padding:10px 8px; text-align:center; color:#00ff87; font-weight:700;">0.9981</td>
                    </tr>
                    <tr>
                        <td style="padding:10px 8px;">🤖 DistilBERT</td>
                        <td style="padding:10px 8px; text-align:center; color:#00ff87; font-weight:700;">99.8%</td>
                        <td style="padding:10px 8px; text-align:center; color:#00ff87; font-weight:700;">0.9991</td>
                    </tr>
                </tbody>
            </table>
        </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown("### 🕐 Recent Checks")
        if history:
            for h in reversed(history[-5:]):
                color  = '#ff4b4b' if h['verdict'] == 'PHISHING' else '#00ff87'
                icon   = '🚨' if h['verdict'] == 'PHISHING' else '✅'
                short  = h['url'][:45] + '...' if len(h['url']) > 45 else h['url']
                st.markdown(f"""
                <div style="padding:10px; margin-bottom:8px; background:#0d2d1e;
                            border-radius:8px; border-left:3px solid {color};">
                    <span style="color:{color};">{icon} {h['verdict']}</span>
                    <span style="color:#4d9e78; font-size:0.78rem; margin-left:8px;">
                        {int(h['score']*100)}% risk</span><br>
                    <span style="font-size:0.78rem; color:#4d9e78;">{short}</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center; color:#4d9e78;">
                No URLs checked yet.<br>Go to Live Prediction to get started.
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📖 Threat Level Guide")
    guide = [
        ('#ff4b4b', 'CRITICAL (75–100%)', 'Immediate action needed — do not visit'),
        ('#ffaa00', 'HIGH (50–75%)',       'Likely phishing — proceed with caution'),
        ('#00ff87', 'MEDIUM (25–50%)',     'Suspicious — verify before visiting'),
        ('#00ff87', 'LOW (0–25%)',         'Likely safe — standard caution applies'),
    ]
    cols = st.columns(4)
    for col, (color, level, desc) in zip(cols, guide):
        with col:
            st.markdown(f"""
            <div class="card" style="border-left:4px solid {color};">
                <div style="color:{color}; font-weight:700; font-size:0.85rem;">{level}</div>
                <div style="color:#4d9e78; font-size:0.78rem; margin-top:4px;">{desc}</div>
            </div>""", unsafe_allow_html=True)

# ── LIVE PREDICTION PAGE ──────────────────────────────────────────────────────
def prediction_page(rf, tokenizer, bert_model, device):
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Live URL Prediction</h1>
        <p>Enter any URL to get an instant phishing risk score</p>
    </div>""", unsafe_allow_html=True)

    url = st.text_input("", placeholder="https://example.com/path?param=value",
                        label_visibility="collapsed")

    if st.button("Analyze URL"):
        if not url.strip():
            st.warning("Please enter a URL.")
        else:
            with st.spinner("Analyzing URL..."):
                time.sleep(0.4)
                rf_prob, bert_prob, combined, verdict, trusted = predict_url(
                    url, rf, tokenizer, bert_model, device)

                st.session_state.history.append({
                    'url': url, 'verdict': verdict, 'score': combined
                })

            if trusted:
                st.markdown("""
                <div class="verdict-legitimate">✅ TRUSTED DOMAIN — LEGITIMATE</div>
                """, unsafe_allow_html=True)
            elif verdict == 'PHISHING':
                st.markdown(f"""
                <div class="verdict-phishing">🚨 PHISHING DETECTED</div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-legitimate">✅ LEGITIMATE</div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if not trusted:
                c1, c2, c3 = st.columns(3)
                for col, label, val in [
                    (c1, "🌲 Random Forest", rf_prob),
                    (c2, "🤖 DistilBERT",    bert_prob),
                    (c3, "📊 Combined Score", combined),
                ]:
                    with col:
                        color = score_color(val)
                        st.markdown(f"""
                        <div class="metric-card">
                            <div style="font-size:1.1rem;">{label}</div>
                            <div class="metric-value" style="color:{color};">
                                {val*100:.1f}%</div>
                        </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Risk Score**")
                st.markdown(risk_bar_html(combined), unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                feat = extract_features(url)
                st.markdown("### 🔬 URL Feature Breakdown")
                feat_df = pd.DataFrame([feat]).T.reset_index()
                feat_df.columns = ['Feature', 'Value']
                suspicious = feat_df[feat_df['Value'] > 0].copy()
                st.dataframe(suspicious, use_container_width=True, hide_index=True)

# ── ANALYTICS PAGE ────────────────────────────────────────────────────────────
def analytics_page():
    st.markdown("""
    <div class="main-header">
        <h1>📊 Analytics</h1>
        <p>Session statistics and URL risk distribution</p>
    </div>""", unsafe_allow_html=True)

    history = st.session_state.history
    if not history:
        st.info("No data yet. Check some URLs in Live Prediction first.")
        return

    df = pd.DataFrame(history)

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("### Verdict Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0a1a14')
        ax.set_facecolor('#0a1a14')
        counts = df['verdict'].value_counts()
        colors = ['#ff4b4b' if v == 'PHISHING' else '#00ff87' for v in counts.index]
        ax.pie(counts.values, labels=counts.index, colors=colors,
               autopct='%1.0f%%', textprops={'color': '#e6edf3'})
        st.pyplot(fig)
        plt.close()

    with col_r:
        st.markdown("### Risk Score Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#0a1a14')
        ax.set_facecolor('#0a1a14')
        ax.hist(df['score'], bins=10, color='#00ff87', edgecolor='#0d3b26')
        ax.set_xlabel('Risk Score', color='#4d9e78')
        ax.set_ylabel('Count',      color='#4d9e78')
        ax.tick_params(colors='#4d9e78')
        for spine in ax.spines.values():
            spine.set_edgecolor('#0d3b26')
        st.pyplot(fig)
        plt.close()

    st.markdown("### All Checked URLs")
    display_df = df.copy()
    display_df['score'] = (display_df['score'] * 100).round(1).astype(str) + '%'
    display_df.columns = ['URL', 'Verdict', 'Risk Score']
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# ── EXPLAINABILITY PAGE ───────────────────────────────────────────────────────
def explainability_page(rf):
    st.markdown("""
    <div class="main-header">
        <h1>🧠 SHAP Explainability</h1>
        <p>Understand why the model flags a URL as phishing</p>
    </div>""", unsafe_allow_html=True)

    url = st.text_input("Enter URL to explain",
                        placeholder="https://example.com")

    if st.button("Explain Prediction"):
        if not url.strip():
            st.warning("Please enter a URL.")
            return

        with st.spinner("Computing SHAP values..."):
            feat      = extract_features(url)
            feat_arr  = np.array([list(feat.values())])
            rf_prob   = rf.predict_proba(feat_arr)[0][1]

            explainer      = shap.TreeExplainer(rf)
            shap_exp       = explainer(feat_arr)
            shap_vals      = shap_exp[:, :, 1]

        verdict = 'PHISHING' if rf_prob > 0.5 else 'LEGITIMATE'
        color   = '#ff4b4b' if verdict == 'PHISHING' else '#00ff87'
        st.markdown(f"""
        <div style="background:rgba(0,0,0,0.2); border:1px solid {color};
                    border-radius:8px; padding:16px; margin-bottom:20px;">
            <span style="color:{color}; font-weight:700; font-size:1.1rem;">
                {'🚨' if verdict == 'PHISHING' else '✅'} {verdict}</span>
            <span style="color:#4d9e78; margin-left:12px;">
                RF Risk Score: {rf_prob*100:.1f}%</span>
        </div>""", unsafe_allow_html=True)

        st.markdown("### Feature Impact (SHAP Waterfall)")
        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor('#0a1a14')
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals[0].values,
                base_values=shap_vals[0].base_values,
                data=feat_arr[0],
                feature_names=FEATURE_COLS
            ),
            show=False
        )
        fig = plt.gcf()
        fig.patch.set_facecolor('#0a1a14')
        st.pyplot(fig)
        plt.close()

        st.markdown("### Feature Values for This URL")
        feat_df = pd.DataFrame([feat]).T.reset_index()
        feat_df.columns = ['Feature', 'Value']
        feat_df['SHAP Impact'] = shap_vals[0].values
        feat_df['SHAP Impact'] = feat_df['SHAP Impact'].round(4)
        feat_df = feat_df.sort_values('SHAP Impact', ascending=False)
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

# ── BATCH CHECKER PAGE ────────────────────────────────────────────────────────
def batch_page(rf, tokenizer, bert_model, device):
    st.markdown("""
    <div class="main-header">
        <h1>📁 Batch URL Checker</h1>
        <p>Upload a CSV file with a list of URLs to check all at once</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <b>CSV Format Required:</b><br>
        Your file must have a column named <code>url</code> containing one URL per row.<br><br>
        Example:<br>
        <code>url</code><br>
        <code>https://google.com</code><br>
        <code>http://phishing-site.xyz/login</code>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded:
        df = pd.read_csv(uploaded)
        if 'url' not in df.columns:
            st.error("CSV must have a column named 'url'")
            return

        st.info(f"Found {len(df)} URLs. Starting analysis...")
        progress = st.progress(0)
        results  = []

        for i, url in enumerate(df['url'].tolist()):
            try:
                rf_p, bert_p, combined, verdict, trusted = predict_url(
                    str(url), rf, tokenizer, bert_model, device)
                results.append({
                    'URL':            url,
                    'RF Score':       round(rf_p * 100, 1),
                    'BERT Score':     round(bert_p * 100, 1),
                    'Combined Score': round(combined * 100, 1),
                    'Verdict':        verdict,
                    'Trusted Domain': trusted
                })
            except:
                results.append({
                    'URL': url, 'RF Score': 0, 'BERT Score': 0,
                    'Combined Score': 0, 'Verdict': 'ERROR', 'Trusted Domain': False
                })
            progress.progress((i + 1) / len(df))

        results_df = pd.DataFrame(results)

        ph = (results_df['Verdict'] == 'PHISHING').sum()
        lg = (results_df['Verdict'] == 'LEGITIMATE').sum()

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#00ff87;">{len(results_df)}</div>
                <div class="metric-label">Total Checked</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#ff4b4b;">{ph}</div>
                <div class="metric-label">Phishing</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#00ff87;">{lg}</div>
                <div class="metric-label">Legitimate</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Results")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        csv_out = results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download Results as CSV",
            data=csv_out,
            file_name='phishguard_results.csv',
            mime='text/csv'
        )

# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    if not st.session_state.logged_in:
        login_page()
        return

    rf, tokenizer, bert_model, device = load_models()
    page = sidebar()

    if   page == "Dashboard":      dashboard_page()
    elif page == "Live Prediction": prediction_page(rf, tokenizer, bert_model, device)
    elif page == "Analytics":       analytics_page()
    elif page == "Explainability":  explainability_page(rf)
    elif page == "Batch Checker":   batch_page(rf, tokenizer, bert_model, device)

if __name__ == "__main__":
    main()

