import streamlit as st
import numpy as np
import pandas as pd
import pickle
import scipy.io
from scipy import signal
import tensorflow as tf

# ─── تحميل الموديلات ───────────────────────────────────────
@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model('cnn_model.keras')
    with open('lr_base.pkl', 'rb') as f:
        lr = pickle.load(f)
    with open('meta_model.pkl', 'rb') as f:
        meta = pickle.load(f)
    with open('scaler_hyp.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('selector.pkl', 'rb') as f:
        selector = pickle.load(f)
    return cnn, lr, meta, scaler, selector

cnn_model, lr_base, meta_model, scaler_hyp, selector = load_models()

# ─── EEG Preprocessing ─────────────────────────────────────
def bandpass(data, lo=1.0, hi=45.0, fs=128, order=4):
    nyq = fs / 2
    b, a = signal.butter(order, [lo/nyq, hi/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=0)

def notch(data, freq=50.0, fs=128, Q=30):
    b, a = signal.iirnotch(freq/(fs/2), Q)
    return signal.filtfilt(b, a, data, axis=0)

def preprocess_eeg(sig, win_len=256, step=128):
    sig = bandpass(sig)
    sig = notch(sig)
    wins = []
    for start in range(0, sig.shape[0] - win_len + 1, step):
        w = sig[start:start+win_len, :]
        if np.max(np.abs(w)) >= 150:
            continue
        w_norm = (w - w.mean(axis=0)) / (w.std(axis=0) + 1e-8)
        wins.append(w_norm)
    return np.array(wins)

# ─── واجهة التطبيق ──────────────────────────────────────────
st.title("🧠 ADHD Diagnosis System")
st.markdown("### نظام تشخيص ADHD متعدد المصادر")
st.markdown("---")

p_eeg, p_hyp, has_eeg, has_hyp = None, None, 0, 0

# ─── EEG ───────────────────────────────────────────────────
st.subheader("📡 بيانات EEG (اختياري)")
eeg_file = st.file_uploader("ارفع ملف .mat", type=['mat'])

if eeg_file:
    with st.spinner("جاري تحليل EEG..."):
        mat = scipy.io.loadmat(eeg_file)
        key = [k for k in mat.keys() if not k.startswith('_')][0]
        sig = mat[key]
        if sig.ndim == 3:
            sig = sig[0][0]
        windows = preprocess_eeg(sig)
        if len(windows) > 0:
            preds = cnn_model.predict(windows, verbose=0).ravel()
            p_eeg = float(preds.mean())
            has_eeg = 1
            st.success(f"✅ EEG processed — {len(windows)} windows | p_eeg = {p_eeg:.3f}")
        else:
            st.error("❌ لم يتم استخراج نوافذ من الملف")

st.markdown("---")

# ─── Hyperaktiv ────────────────────────────────────────────
st.subheader("📋 البيانات السلوكية / الحركية (اختياري)")
hyp_file = st.file_uploader("ارفع ملف features.csv", type=['csv'])

if hyp_file:
    with st.spinner("جاري تحليل البيانات السلوكية..."):
        df = pd.read_csv(hyp_file, sep=';')
        df = df.fillna(0)
        df.columns = df.columns.str.replace(r'[",]', '', regex=True)
        if 'ID' in df.columns:
            df = df.drop(columns=['ID'])
        df_selected = selector.transform(df)
        df_scaled = scaler_hyp.transform(df_selected)
        p_hyp = float(lr_base.predict_proba(df_scaled)[0][1])
        has_hyp = 1
        st.success(f"✅ HYP processed | p_hyp = {p_hyp:.3f}")

st.markdown("---")

# ─── META ──────────────────────────────────────────────────
if has_eeg or has_hyp:
    st.subheader("🎯 نتيجة التشخيص")

    p_eeg_val = p_eeg if p_eeg is not None else 0.5
    p_hyp_val = p_hyp if p_hyp is not None else 0.5

    x_meta = np.array([[p_eeg_val, p_hyp_val, has_eeg, has_hyp]])
    prob = meta_model.predict_proba(x_meta)[0][1]
    pred = "ADHD" if prob >= 0.5 else "Control"

    if pred == "ADHD":
        st.error(f"## 🔴 {pred}")
    else:
        st.success(f"## 🟢 {pred}")

    st.metric("Confidence", f"{prob*100:.1f}%")

    col1, col2 = st.columns(2)
    if has_eeg:
        col1.metric("EEG Score", f"{p_eeg:.3f}")
    if has_hyp:
        col2.metric("HYP Score", f"{p_hyp:.3f}")
else:
    st.info("⬆️ ارفع ملف EEG أو CSV أو كليهما للحصول على التشخيص")