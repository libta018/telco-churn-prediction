from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
THRESHOLD = 0.40  # chosen by F1 in 02_modeling.ipynb
YES_NO = ["No", "Yes"]
ADDONS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📞", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "churn_pipeline_v1.joblib")


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.dropna(subset=["TotalCharges"])


def tenure_group(t):
    if t <= 12:
        return "0-12"
    if t <= 24:
        return "13-24"
    if t <= 48:
        return "25-48"
    if t <= 60:
        return "49-60"
    return "60+"


def prepare(raw):
    """Turn rows in the original dataset format into the model's input format."""
    df = raw.copy()
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["tenure_group"] = df["tenure"].apply(tenure_group)
    return df


def score(raw):
    return load_model().predict_proba(prepare(raw))[:, 1]


def what_if(customer, base):
    """Re-score the customer with one change at a time."""
    changes = []
    if customer["Contract"] == "Month-to-month":
        changes.append(("Move to a one-year contract", {"Contract": "One year"}))
        changes.append(("Move to a two-year contract", {"Contract": "Two year"}))
    for col in ["TechSupport", "OnlineSecurity"]:
        if customer[col] == "No":
            changes.append((f"Add {ADDONS[col].lower()}", {col: "Yes"}))
    if customer["PaymentMethod"] in ("Electronic check", "Mailed check"):
        changes.append(("Switch to automatic card payment",
                        {"PaymentMethod": "Credit card (automatic)"}))
    rows = []
    for label, change in changes:
        new = score(pd.DataFrame([{**customer, **change}]))[0]
        if new < base:
            rows.append({"Action": label, "New risk score": f"{new:.0%}",
                         "Change": f"{(new - base) * 100:+.0f} points", "_new": new})
    return sorted(rows, key=lambda r: r["_new"])


def predict_tab():
    a, b, c = st.columns(3)
    with a:
        st.subheader("Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", YES_NO)
        partner = st.selectbox("Partner", YES_NO)
        dependents = st.selectbox("Dependents", YES_NO)
    with b:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        monthly = st.number_input("Monthly charges", 15.0, 150.0, 70.0, step=5.0)
    with c:
        st.subheader("Services")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        lines = (st.selectbox("Multiple lines", YES_NO) if phone == "Yes"
                 else "No phone service")
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addons = {}
        for col, label in ADDONS.items():
            addons[col] = (st.selectbox(label, YES_NO) if internet != "No"
                           else "No internet service")

    customer = {
        "gender": gender, "SeniorCitizen": int(senior == "Yes"),
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, **addons, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
    }
    risk = score(pd.DataFrame([customer]))[0]

    st.markdown("---")
    left, right = st.columns([1, 2])
    with left:
        st.metric("Churn risk score", f"{risk:.0%}")
        st.progress(float(risk))
        if risk >= 0.70:
            st.error("High risk: contact this customer first")
        elif risk > THRESHOLD:
            st.warning("At risk: include in the retention campaign")
        else:
            st.success("Low risk")
    with right:
        st.markdown("**What could lower this customer's score?**")
        rows = what_if(customer, risk)
        if rows:
            st.table(pd.DataFrame(rows).drop(columns="_new").set_index("Action"))
        else:
            st.write("None of the tested changes lowers the score.")
        st.caption("Model estimates based on past patterns, not proof that "
                   "an action will keep the customer.")


def batch_tab():
    st.write("Upload a CSV with the same columns as the Telco dataset. "
             "Customers are ranked from highest to lowest risk.")
    sample = load_data().drop(columns="Churn").head(20)
    st.download_button("Download a sample CSV", sample.to_csv(index=False),
                       "sample_customers.csv", "text/csv")
    file = st.file_uploader("Customer CSV", type="csv")
    if file is None:
        return
    try:
        data = pd.read_csv(file)
        data["risk_score"] = score(data).round(3)
    except Exception as err:
        st.error(f"Could not score this file. Check the column names and values. ({err})")
        return
    data["at_risk"] = data["risk_score"] > THRESHOLD
    data = data.sort_values("risk_score", ascending=False)
    x, y = st.columns(2)
    x.metric("Customers", len(data))
    y.metric("At risk", int(data["at_risk"].sum()))
    st.dataframe(data)
    st.download_button("Download ranked list", data.to_csv(index=False),
                       "churn_ranked.csv", "text/csv")


def insights_tab():
    df = load_data()
    churned = df["Churn"].eq("Yes")
    a, b, c = st.columns(3)
    a.metric("Customers analysed", f"{len(df):,}")
    b.metric("Churn rate", f"{churned.mean():.1%}")
    c.metric("Monthly revenue of churned customers",
             f"{df.loc[churned, 'MonthlyCharges'].sum():,.0f}")
    groups = df.assign(churn_pct=churned * 100,
                       Tenure=df["tenure"].apply(tenure_group))
    cols = st.columns(2)
    for i, (title, col) in enumerate([
            ("Contract", "Contract"), ("Tenure (months)", "Tenure"),
            ("Internet service", "InternetService"),
            ("Payment method", "PaymentMethod")]):
        with cols[i % 2]:
            st.markdown(f"**Churn % by {title.lower()}**")
            st.bar_chart(groups.groupby(col)["churn_pct"].mean())


def model_tab():
    st.write("Random Forest with SMOTE, tested on 1,407 customers "
             f"held out from training. Threshold: {THRESHOLD:.2f}.")
    for col, (name, value) in zip(st.columns(5), [
            ("ROC-AUC", "0.828"), ("Recall", "79%"), ("Precision", "52%"),
            ("F1", "0.63"), ("Accuracy", "75%")]):
        col.metric(name, value)
    st.write("It catches 296 of 374 churners, and 274 loyal customers are "
             "flagged by mistake.")
    st.caption("The threshold was picked on this same test set, so recall, "
               "precision and F1 are likely a little optimistic.")


st.title("📞 Telco Customer Churn Predictor")
st.caption("Find customers likely to leave, and test what might keep them.")
tabs = st.tabs(["Single customer", "Bulk scoring", "Insights", "Model performance"])
for tab, render in zip(tabs, [predict_tab, batch_tab, insights_tab, model_tab]):
    with tab:
        render()
