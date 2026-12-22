"""Streamlit app: churn decision support for one new customer.

Run with:  streamlit run app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/best_churn_model.joblib"
DECISION_INFO_PATH = "models/churn_decision_support_info.json"

LOW_RISK_LIMIT = 0.30
HIGH_RISK_LIMIT = 0.60


@st.cache_resource
def load_model_and_threshold():
    model = joblib.load(MODEL_PATH)
    with open(DECISION_INFO_PATH, "r", encoding="utf-8") as file:
        info = json.load(file)
    threshold = float(info["threshold_selection"]["selected_threshold"])  # 0.13
    return model, threshold


def risk_group(score):
    if score < LOW_RISK_LIMIT:
        return "Low"
    if score < HIGH_RISK_LIMIT:
        return "Medium"
    return "High"


def suggestions(customer):
    tips = []
    if customer["Contract"] == "Month-to-month":
        tips.append("Offer a discount for moving to a one-year or two-year contract.")
    if customer["tenure"] <= 12:
        tips.append("New customer: check satisfaction and offer onboarding help.")
    if customer["TechSupport"] == "No":
        tips.append("Offer technical support.")
    if customer["OnlineSecurity"] == "No":
        tips.append("Offer online security.")
    if customer["MonthlyCharges"] >= 80:
        tips.append("Review the plan: a cheaper package may fit better.")
    if customer["PaymentMethod"] == "Electronic check":
        tips.append("Suggest automatic payment.")
    return tips


model, THRESHOLD = load_model_and_threshold()

st.set_page_config(page_title="Customer Churn Decision Support", page_icon="📉")
st.title("Customer Churn Decision Support")
st.write(
    "Enter the customer's information and press **Predict**. "
    "The system gives a churn score and tells the retention team whether to contact the customer."
)

yes_no = ["No", "Yes"]
internet_options = ["No", "Yes", "No internet service"]

col1, col2 = st.columns(2)
with col1:
    st.subheader("Account")
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=5)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=80.0, step=1.0)
    total = st.number_input("Total charges", min_value=0.0, max_value=10000.0,
                            value=float(round(tenure * monthly, 2)), step=10.0)
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = st.selectbox("Paperless billing", yes_no, index=1)

    st.subheader("Personal")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen (65+)", yes_no)
    partner = st.selectbox("Partner", yes_no)
    dependents = st.selectbox("Dependents", yes_no)

with col2:
    st.subheader("Services")
    phone = st.selectbox("Phone service", yes_no, index=1)
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], index=1)
    security = st.selectbox("Online security", internet_options)
    backup = st.selectbox("Online backup", internet_options)
    protection = st.selectbox("Device protection", internet_options)
    support = st.selectbox("Tech support", internet_options)
    tv = st.selectbox("Streaming TV", internet_options)
    movies = st.selectbox("Streaming movies", internet_options)

customer = {
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": protection,
    "TechSupport": support,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}

if st.button("Predict", type="primary"):
    X_new = pd.DataFrame([customer])
    score = float(model.predict_proba(X_new)[:, 1][0])
    group = risk_group(score)

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn score", f"{score:.2f}")
    c2.metric("Decision threshold", f"{THRESHOLD:.2f}")
    c3.metric("Risk group", group)

    if score >= THRESHOLD:
        st.error(f"**Contact this customer.** The score ({score:.2f}) is at or above the threshold ({THRESHOLD:.2f}).")
    else:
        st.success(f"**No action needed now.** The score ({score:.2f}) is below the threshold ({THRESHOLD:.2f}).")

    tips = suggestions(customer)
    if score >= THRESHOLD and tips:
        st.subheader("Suggested retention actions")
        for tip in tips:
            st.write("- " + tip)

    st.info(
        "**Limitations.** The churn score is a model score, not a calibrated probability. "
        "Use it to rank customers by risk, not as the exact chance that the customer will leave. "
        "The threshold 0.13 favours finding churners (high recall), so many contacted customers "
        "would have stayed anyway. The model is weaker for long-term customers on long contracts."
    )