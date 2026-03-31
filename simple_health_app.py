import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# ─── PAGE CONFIG ─────────────────────────────────────
st.set_page_config(
    page_title="Maternal Health App",
    page_icon="❤️",
    layout="wide"
)

# ─── SIMPLE CLEAN CSS ────────────────────────────────
st.markdown("""
<style>
body {
    background-color: #f5f7fb;
}
.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #1f3b73;
}
.sub-title {
    color: #6c757d;
    margin-bottom: 20px;
}
.card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}
.metric {
    font-size: 24px;
    font-weight: bold;
    color: #1f77b4;
}
</style>
""", unsafe_allow_html=True)

# ─── LOAD DATA ──────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("Maternal_Health_Risk_Data_Set.csv")

df = load_data()

# ─── TRAIN MODEL ────────────────────────────────────
@st.cache_resource
def train_model(df):
    X = df[['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']]
    y = df['RiskLevel']

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=42)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, scaler, le, acc

model, scaler, le, acc = train_model(df)

# ─── HEADER ─────────────────────────────────────────
st.markdown('<div class="main-title">Maternal Health Risk Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Simple AI-based health monitoring system</div>', unsafe_allow_html=True)

# ─── METRICS ────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="card">Total Patients<br><div class="metric">{}</div></div>'.format(len(df)), unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">Model Accuracy<br><div class="metric">{:.2f}%</div></div>'.format(acc*100), unsafe_allow_html=True)

with col3:
    high = df['RiskLevel'].value_counts().get('high risk', 0)
    st.markdown('<div class="card">High Risk Cases<br><div class="metric">{}</div></div>'.format(high), unsafe_allow_html=True)

# ─── TABS ───────────────────────────────────────────
tab1, tab2 = st.tabs(["📊 Data", "🔮 Predict"])

# ─── TAB 1 ──────────────────────────────────────────
with tab1:
    st.markdown("### Dataset Overview")

    fig = px.histogram(df, x="RiskLevel", color="RiskLevel",
                       color_discrete_sequence=["#ff4d4d", "#ffa500", "#2ecc71"])
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(df.head(), use_container_width=True)

# ─── TAB 2 ──────────────────────────────────────────
with tab2:
    st.markdown("### Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 10, 70, 25)
        systolic = st.slider("Systolic BP", 70, 180, 120)
        diastolic = st.slider("Diastolic BP", 40, 120, 80)

    with col2:
        bs = st.slider("Blood Sugar", 4.0, 20.0, 7.0)
        temp = st.slider("Body Temp", 96.0, 104.0, 98.0)
        hr = st.slider("Heart Rate", 50, 100, 70)

    if st.button("Predict Risk"):
        data = np.array([[age, systolic, diastolic, bs, temp, hr]])
        data = scaler.transform(data)

        pred = model.predict(data)[0]
        result = le.inverse_transform([pred])[0]

        if result == "high risk":
            st.error("🔴 High Risk - Immediate attention required")
        elif result == "mid risk":
            st.warning("🟡 Medium Risk - Monitor regularly")
        else:
            st.success("🟢 Low Risk - Normal condition")
