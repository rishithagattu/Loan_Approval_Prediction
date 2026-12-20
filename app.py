from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan approval predictor")
st.title("Loan approval predictor")
st.caption("Educational estimate based on historical labels. This does not assess repayment risk or constitute a lending decision.")
path = Path(__file__).with_name("loan_model.joblib")
if not path.exists():
    st.info("Run all cells in Loan_Approval.ipynb to train and save the model, then refresh.")
    st.stop()

with st.form("application"):
    st.subheader("Applicant")
    a, b = st.columns(2)
    row = {
        "education": a.selectbox("Education", ["Graduate", "Not Graduate"]),
        "self_employed": b.selectbox("Self-employed", ["No", "Yes"]),
        "no_of_dependents": a.number_input("Dependents", 0, 5, 2),
        "cibil_score": b.number_input("CIBIL score", 300, 900, 720),
    }
    st.subheader("Loan and finances")
    st.caption("Enter amounts in whole rupees.")
    a, b = st.columns(2)
    row.update(
        income_annum=a.number_input("Annual income", 200000, 9900000, 1500000),
        loan_amount=b.number_input("Loan amount", 300000, 39500000, 3000000),
        loan_term=a.number_input("Loan term (years)", 2, 20, 10),
        bank_asset_value=b.number_input("Bank assets", 0, 14700000, 500000),
        residential_assets_value=a.number_input("Residential assets", 0, 29100000, 2500000),
        commercial_assets_value=b.number_input("Commercial assets", 0, 19400000, 0),
        luxury_assets_value=a.number_input("Luxury assets", 300000, 39200000, 400000),
    )
    submit = st.form_submit_button("Predict outcome", type="primary")

if submit:
    model = joblib.load(path)
    applicant = pd.DataFrame([row], columns=model.feature_names_in_)
    approved = model.predict(applicant)[0]
    st.subheader("Likely approved" if approved else "Likely rejected")
