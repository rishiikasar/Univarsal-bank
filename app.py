
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
f1_score, roc_curve, auc, confusion_matrix)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

st.set_page_config(layout="wide")
st.title("🏦 Universal Bank - AI Marketing Intelligence Dashboard")

# Load data
data = pd.read_csv("UniversalBank.csv")

st.sidebar.header("📌 Dashboard Controls")
show_data = st.sidebar.checkbox("Show Raw Data")

if show_data:
    st.subheader("Raw Dataset")
    st.dataframe(data)

# Drop ID
df = data.drop(columns=["ID"])

# ===================== DESCRIPTIVE =====================
st.header("📊 Descriptive Analytics")

col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(df, x="Income", title="Income Distribution")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Higher income groups are more likely to accept loans.")

with col2:
    fig = px.box(df, x="Personal Loan", y="CCAvg", title="CC Spending vs Loan Acceptance")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Customers with higher credit spending show higher acceptance.")

# Correlation heatmap
st.subheader("Correlation Matrix")
fig, ax = plt.subplots()
sns.heatmap(df.corr(), annot=False, ax=ax)
st.pyplot(fig)
st.caption("Helps identify key drivers of loan acceptance.")

# ===================== MODEL =====================
st.header("🤖 Predictive Analytics")

X = df.drop("Personal Loan", axis=1)
y = df["Personal Loan"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = []
roc_fig, roc_ax = plt.subplots()

best_model = None
best_score = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    if acc > best_score:
        best_score = acc
        best_model = model

    results.append([name, acc, prec, rec, f1])

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_ax.plot(fpr, tpr, label=name)

roc_ax.plot([0,1],[0,1],'--')
roc_ax.legend()
roc_ax.set_title("ROC Curve Comparison")
st.pyplot(roc_fig)

results_df = pd.DataFrame(results, columns=["Model","Accuracy","Precision","Recall","F1 Score"])
st.subheader("Model Performance Table")
st.dataframe(results_df)

# ===================== CONFUSION =====================
st.header("📉 Confusion Matrices")

for name, model in models.items():
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    cm_percent = cm / cm.sum()

    st.subheader(name)
    st.write("Counts:")
    st.dataframe(cm)

    st.write("Percentage:")
    st.dataframe(np.round(cm_percent,2))

# ===================== FEATURE IMPORTANCE =====================
st.header("🔥 Feature Importance (Random Forest)")

importances = best_model.feature_importances_
feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
feat_df = feat_df.sort_values(by="Importance", ascending=False)

fig = px.bar(feat_df, x="Importance", y="Feature", orientation="h")
st.plotly_chart(fig, use_container_width=True)
st.caption("Shows which factors drive loan acceptance.")

# ===================== PRESCRIPTIVE =====================
st.header("🎯 Prescriptive Analytics - Upload & Predict")

uploaded = st.file_uploader("Upload New Customer Data", type=["csv"])

if uploaded:
    test = pd.read_csv(uploaded)
    preds = best_model.predict(test.drop(columns=["ID"]))
    probs = best_model.predict_proba(test.drop(columns=["ID"]))[:,1]

    test["Prediction"] = preds
    test["Probability"] = probs

    st.subheader("Predictions")
    st.dataframe(test)

    st.download_button("Download Results", test.to_csv(index=False), "predictions.csv")

st.success("Dashboard Ready for Marketing Decision Making 🚀")
