from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL = Path("churn_model.joblib")
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊")
st.title("📊 Customer Churn Predictor")

if not MODEL.exists():
    st.error("Run `python train.py` first.")
    st.stop()

model = joblib.load(MODEL)
tenure = st.slider("Tenure (months)", 1, 72, 12)
spend = st.slider("Monthly spend", 10, 180, 70)
tickets = st.slider("Support tickets", 0, 15, 2)
contract = st.selectbox("Contract", ["monthly", "annual", "two_year"])

if st.button("Predict churn"):
    row = pd.DataFrame([{
        "tenure_months": tenure,
        "monthly_spend": spend,
        "support_tickets": tickets,
        "contract": contract,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    st.metric("Churn probability", f"{probability:.1%}")
    st.progress(probability)
