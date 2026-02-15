import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳", layout="wide")

model = joblib.load("credit_risk_random_forest.pkl")
scaler = joblib.load("scaler.pkl")

FEATURE_COLUMNS = [
    "person_age",
    "person_income",  
    "person_emp_length",
    "loan_amnt",     
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
    "loan_grade_B",
    "loan_grade_C",
    "loan_grade_D",
    "loan_grade_E",
    "loan_grade_F",
    "loan_grade_G",
    "cb_person_default_on_file_Y",
]

def make_feature_row(raw: dict) -> pd.DataFrame:
    

    row = {c: 0 for c in FEATURE_COLUMNS}

    income_raw = float(raw["person_income"])
    loan_raw = float(raw["loan_amnt"])
    if income_raw > 0:
        loan_percent_income = loan_raw / income_raw
    else:
        loan_percent_income = 0.0

    row["person_age"] = float(raw["person_age"])

    row["person_income"] = float(np.log1p(income_raw))
    row["loan_amnt"] = float(np.log1p(loan_raw))

    row["person_emp_length"] = float(raw["person_emp_length"])
    row["loan_int_rate"] = float(raw["loan_int_rate"])
    row["loan_percent_income"] = float(loan_percent_income)

    row["cb_person_cred_hist_length"] = float(raw["cb_person_cred_hist_length"])

    home = raw["person_home_ownership"]
    home_key = "person_home_ownership_" + home
    if home_key in row:
        row[home_key] = 1

    intent = raw["loan_intent"]
    intent_key = "loan_intent_" + intent
    if intent_key in row:
        row[intent_key] = 1

    grade = raw["loan_grade"]
    grade_key = "loan_grade_" + grade
    if grade_key in row:
        row[grade_key] = 1

    default_flag = raw["cb_person_default_on_file"]

    if default_flag == "Y":
        row["cb_person_default_on_file_Y"] = 1


    return pd.DataFrame([row], columns=FEATURE_COLUMNS), loan_percent_income


st.title("Credit Risk Predictor")


left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.subheader("Applicant Details")

    c1, c2, c3 = st.columns(3)
    with c1:
        person_age = st.number_input("Age", min_value=18, max_value=100, value=26, step=1)
    with c2:
        person_income = st.number_input("Annual Income", min_value=0.0, value=50000.0, step=1000.0)
    with c3:
        person_emp_length = st.number_input("Employment Length (years)", min_value=0.0, value=4.0, step=0.5)

    c4, c5, c6 = st.columns(3)
    with c4:
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0.0, value=4.0, step=1.0)
    with c5:
        person_home_ownership = st.selectbox("Home Ownership", ["MORTGAGE", "RENT", "OWN", "OTHER"])
    with c6:
        cb_person_default_on_file = st.selectbox("Default on File?", ["N", "Y"])

    st.subheader("Loan Details")

    d1, d2,  = st.columns(2)
    with d1:
        loan_amnt = st.number_input("Loan Amount", min_value=0.0, value=10000.0, step=500.0)
    with d2:
        loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, value=11.0, step=0.1)
    

    e1, e2 = st.columns(2)
    with e1:
        loan_intent = st.selectbox("Loan Intent", ["EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"])
    with e2:
        loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])



    predict_btn = st.button("Predict", use_container_width=True)

with right:
    st.subheader("Result")
    st.caption("We predict the chance of default and classify the applicant based on a threshold.")

    threshold = st.slider("Decision threshold (default = 0.50)", 0.10, 0.90, 0.50, 0.01)

    if not predict_btn:
        st.info("Fill the form and click **Predict**.")
    else:
        raw = dict(
            person_age=person_age,
            person_income=person_income,
            person_emp_length=person_emp_length,
            loan_amnt=loan_amnt,
            loan_int_rate=loan_int_rate,
            cb_person_cred_hist_length=cb_person_cred_hist_length,
            person_home_ownership=person_home_ownership,
            loan_intent=loan_intent,
            loan_grade=loan_grade,
            cb_person_default_on_file=cb_person_default_on_file,
        )

        X, ratio = make_feature_row(raw)
        X_scaled = scaler.transform(X)


        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(X_scaled)[0][1])
        else:

            proba = None

        if proba is not None:
            pred = 1 if proba >= threshold else 0
        else:
            pred = int(model.predict(X_scaled)[0])

        if proba is None:
            risk_bucket = "N/A"
        elif proba < 0.20:
            risk_bucket = "Very Low"
        elif proba < 0.40:
            risk_bucket = "Moderate"
        elif proba < 0.60:
            risk_bucket = "High"
        else:
            risk_bucket = "Very High"

        
        if pred == 0:
            decision_title = "✅ Likely to Repay"
            decision_desc = "Model predicts **loan_status = 0** (not default)."
            st.success(decision_title)
        else:
            decision_title = "⚠️ Higher Default Risk"
            decision_desc = "Model predicts **loan_status = 1** (default risk)."
            st.error(decision_title)

        
        colA, colB, colC = st.columns(3)
        colA.metric("Loan / Income Ratio", f"{ratio:.2f}")
        colB.metric("Risk Level", risk_bucket)

        if proba is not None:
            colC.metric("Default Probability", f"{proba*100:.1f}%")
        else:
            colC.metric("Default Probability", "N/A")

        
        if proba is not None:
            
            st.caption(f"Decision rule: if probability ≥ {threshold:.2f} → predict default risk (loan_status=1)")

        st.write(decision_desc)

        with st.expander("🔍 Show encoded features (what model sees)"):
            st.dataframe(X)

