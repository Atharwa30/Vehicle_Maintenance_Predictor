import streamlit as st
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

st.set_page_config(
    page_title="Vehicle Maintenance Prediction",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f1f5f9 0%, #e8eef5 100%);
    color: #0f172a;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 980px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    color: #ffffff;
    padding: 2rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
}

.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    color: #dbeafe;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
    border: 1px solid rgba(255, 255, 255, 0.2);
}

.hero-title {
    margin: 0;
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.2;
}

.hero-subtitle {
    margin: 0.55rem 0 0 0;
    font-size: 0.96rem;
    color: #cbd5e1;
    line-height: 1.5;
}

.form-section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #0f172a;
    margin: 0 0 0.2rem 0;
}

.form-section-desc {
    font-size: 0.86rem;
    color: #64748b;
    margin: 0 0 1.2rem 0;
    padding-bottom: 0.9rem;
    border-bottom: 1px solid #e2e8f0;
}

div[data-testid="stForm"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
}

div[data-testid="stForm"] label,
div[data-testid="stForm"] label p {
    color: #334155 !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    margin-bottom: 0.2rem;
}

div[data-baseweb="select"] > div {
    background-color: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    color: #0f172a !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-baseweb="select"] > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
    background-color: #ffffff !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] svg {
    color: #0f172a !important;
    fill: #475569 !important;
}

div[data-baseweb="popover"] ul {
    background-color: #ffffff !important;
    border-radius: 10px !important;
    border: 1px solid #e2e8f0 !important;
}

div[data-baseweb="popover"] li {
    color: #0f172a !important;
}

div[data-baseweb="popover"] li:hover {
    background-color: #eff6ff !important;
}

div[data-testid="stNumberInput"] > div > div {
    background-color: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-testid="stNumberInput"] > div > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
    background-color: #ffffff !important;
}

div[data-testid="stNumberInput"] input {
    color: #0f172a !important;
    background-color: transparent !important;
    font-weight: 500 !important;
}

div[data-testid="stNumberInput"] button {
    background-color: transparent !important;
    color: #475569 !important;
    border: none !important;
}

div[data-testid="stNumberInput"] button:hover {
    color: #2563eb !important;
    background-color: #eff6ff !important;
}

div[data-testid="stFormSubmitButton"] {
    margin-top: 0.9rem;
}

div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 0.7rem 1.4rem;
    font-size: 0.96rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    transition: transform 0.12s ease, box-shadow 0.15s ease, background 0.15s ease;
}

div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    transform: translateY(-1px);
    color: #ffffff !important;
}

div[data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(0px);
}

.result-card {
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    height: 100%;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}

.result-danger {
    background-color: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
}

.result-safe {
    background-color: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-left: 5px solid #059669;
}

.result-tag {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}

.result-danger .result-tag { color: #b91c1c; }
.result-safe .result-tag { color: #047857; }

.result-heading {
    font-size: 1.35rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
}

.result-danger .result-heading { color: #7f1d1d; }
.result-safe .result-heading { color: #064e3b; }

.result-desc {
    font-size: 0.88rem;
    margin: 0;
    line-height: 1.45;
}

.result-danger .result-desc { color: #991b1b; }
.result-safe .result-desc { color: #065f46; }

.metric-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    height: 100%;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}

.metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.15;
    margin-bottom: 0.75rem;
}

.progress-track {
    width: 100%;
    height: 10px;
    background-color: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    border-radius: 999px;
}

.progress-caption {
    font-size: 0.76rem;
    color: #64748b;
    margin-top: 0.45rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_and_train_model():
    data = pd.read_csv("vehicle_maintenance_dataset (1).csv")
    data = data.drop_duplicates()

    X = data.drop(["Vehicle_ID", "Maintenance_Required"], axis=1)
    y = data["Maintenance_Required"]

    cat_cols = ["Vehicle_Type", "Manufacturer_Category", "Fuel_Type"]
    num_cols = [col for col in X.columns if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
        ("num", SimpleImputer(strategy="median"), num_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X, y)
    return X, cat_cols, model


X, cat_cols, model = load_and_train_model()

st.markdown("""
<div class="hero-banner">
<span class="hero-badge">Predictive Diagnostics</span>
<h1 class="hero-title">Vehicle Maintenance Prediction</h1>
<p class="hero-subtitle">Enter vehicle specifications and usage metrics below to estimate whether maintenance is currently required.</p>
</div>
""", unsafe_allow_html=True)

with st.form("vehicle_form"):
    st.markdown(
        '<p class="form-section-title">Vehicle Details</p>'
        '<p class="form-section-desc">Fill in the parameters below, then run the prediction model.</p>',
        unsafe_allow_html=True
    )

    vehicle = {}
    col1, col2 = st.columns(2, gap="large")

    for i, col in enumerate(X.columns):
        area = col1 if i % 2 == 0 else col2

        with area:
            label = col.replace("_", " ")

            if col in cat_cols:
                options = sorted(X[col].dropna().unique().tolist())
                vehicle[col] = st.selectbox(label, options)
            else:
                values = pd.to_numeric(X[col], errors="coerce").dropna()
                vehicle[col] = st.number_input(
                    label,
                    min_value=float(values.min()),
                    max_value=float(values.max()),
                    value=float(values.median())
                )

    submit = st.form_submit_button("Predict Maintenance")

if submit:
    vehicle_data = pd.DataFrame([vehicle])

    result = model.predict(vehicle_data)[0]
    probability = model.predict_proba(vehicle_data)[0]
    maintenance_probability = probability[list(model.classes_).index(1)]
    prob_pct = maintenance_probability * 100

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    res_col1, res_col2 = st.columns([1.35, 1], gap="medium")

    with res_col1:
        if result == 1:
            st.markdown("""
<div class="result-card result-danger">
<div class="result-tag">Action Recommended</div>
<div class="result-heading">Maintenance Required</div>
<p class="result-desc">Based on the entered vehicle profile, scheduling an inspection or service soon is recommended.</p>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="result-card result-safe">
<div class="result-tag">Healthy Status</div>
<div class="result-heading">Maintenance Not Required</div>
<p class="result-desc">This vehicle profile falls within normal operating conditions with no immediate service flagged.</p>
</div>
""", unsafe_allow_html=True)

    with res_col2:
        if prob_pct >= 65:
            bar_color = "#dc2626"
            risk_label = "High risk likelihood"
        elif prob_pct >= 35:
            bar_color = "#d97706"
            risk_label = "Moderate risk likelihood"
        else:
            bar_color = "#059669"
            risk_label = "Low risk likelihood"

        st.markdown(f"""
<div class="metric-card">
<div class="metric-label">Maintenance Probability</div>
<div class="metric-value">{prob_pct:.2f}%</div>
<div class="progress-track">
<div class="progress-fill" style="width: {min(max(prob_pct, 0), 100):.1f}%; background-color: {bar_color};"></div>
</div>
<div class="progress-caption">{risk_label}</div>
</div>
""", unsafe_allow_html=True)