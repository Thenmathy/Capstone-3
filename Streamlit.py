import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

# ===============================
# 1️⃣ Load Model Assets
# ===============================
@st.cache_resource
def load_assets():
    model = joblib.load("model_artifacts/random_forest_model.pkl")
    scaler = joblib.load("model_artifacts/scaler.pkl")
    train_columns = joblib.load("model_artifacts/train_columns.pkl")
    return model, scaler, train_columns

model, scaler, train_columns = load_assets()

# ===============================
# 2️⃣ Load Dataset
# ===============================
@st.cache_data
def load_data():
    return pd.read_csv("Employee-Attrition - Employee-Attrition.csv")

df = load_data()

# ===============================
# 3️⃣ Sidebar Navigation
# ===============================
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Data Explorer", "Prediction", "About Project", "Creator Info"]
)

# ===============================
# 4️⃣ Dashboard Page
# ===============================
if page == "Dashboard":
    st.title("📊 Employee Attrition Dashboard")

    # --- HR Metrics Cards ---
    st.markdown("### 📌 Key Metrics")

    total_employees = len(df)
    attrition_count = df[df["Attrition"] == "Yes"].shape[0]
    attrition_rate = round((attrition_count / total_employees) * 100, 2)
    avg_age = df["Age"].mean()
    avg_income = df["MonthlyIncome"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("👥 Total Employees", total_employees)
    col2.metric("🔴 Attrition Count", attrition_count)
    col3.metric("📉 Attrition Rate", f"{attrition_rate}%")
    col4.metric("🎂 Avg. Age", f"{avg_age:.1f}")
    col5.metric("💰 Avg. Income", f"${avg_income:,.0f}")

    # --- Filters for Attrition Report ---
    st.markdown("### 🔍 Attrition Reports")
    department_filter = st.selectbox("Select Department", ["All"] + list(df["Department"].unique()))
    gender_filter = st.selectbox("Select Gender", ["All"] + list(df["Gender"].unique()))

    filtered_df = df.copy()
    if department_filter != "All":
        filtered_df = filtered_df[filtered_df["Department"] == department_filter]
    if gender_filter != "All":
        filtered_df = filtered_df[filtered_df["Gender"] == gender_filter]

    st.write(f"Showing {len(filtered_df)} employees after applying filters")
    st.dataframe(filtered_df.head(20))

    # Interactive charts
    st.write("### Attrition Distribution (Filtered)")
    fig = px.histogram(filtered_df, x="Attrition", color="Attrition", title="Attrition Distribution")
    st.plotly_chart(fig, use_container_width=True)

    st.write("### Attrition by Department")
    fig = px.histogram(filtered_df, x="Department", color="Attrition", barmode="group",
                       title="Attrition by Department")
    st.plotly_chart(fig, use_container_width=True)

    st.write("### Attrition by Job Role")
    fig = px.histogram(filtered_df, x="JobRole", color="Attrition", barmode="group",
                       title="Attrition by Job Role")
    st.plotly_chart(fig, use_container_width=True)

    # Download report
    st.download_button(
        label="📥 Download Filtered Report as CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="attrition_report.csv",
        mime="text/csv",
    )

    # --- Model Evaluation Section ---
    st.write("### 🧮 Model Evaluation (Random Forest)")

    try:
        X_test = joblib.load("model_artifacts/X_test.pkl")
        y_test = joblib.load("model_artifacts/y_test.pkl")
        X_test_scaled = scaler.transform(X_test)

        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        st.text(f"Accuracy:  {acc:.4f}")
        st.text(f"Precision: {prec:.4f}")
        st.text(f"Recall:    {rec:.4f}")
        st.text(f"F1-Score:  {f1:.4f}")
        st.text(f"AUC-ROC:   {auc:.4f}")

        st.write("### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.pyplot(fig)

        st.write("### ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="red")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        st.pyplot(fig)

    except:
        st.warning("⚠️ Test data not found. Please save `X_test.pkl` and `y_test.pkl` during training.")

# ===============================
# 5️⃣ Data Explorer Page
# ===============================
elif page == "Data Explorer":
    st.title("🧾 Data Explorer")
    st.write("Browse the Employee Attrition dataset")

    st.dataframe(df)
    st.write("### Column Summary")
    st.write(df.describe(include="all"))

# ===============================
# 6️⃣ Prediction Page
# ===============================
elif page == "Prediction":
    st.title("🤖 Attrition Prediction")

    st.write("Fill in employee details to predict attrition:")

    age = st.number_input("Age", min_value=18, max_value=65, value=30)
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
    years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=5)
    job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
    overtime = st.selectbox("OverTime", ["Yes", "No"])
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])

    input_dict = {
        "Age": [age],
        "MonthlyIncome": [monthly_income],
        "YearsAtCompany": [years_at_company],
        "JobSatisfaction": [job_satisfaction],
        "OverTime": [1 if overtime == "Yes" else 0],
        "Department_Sales": [1 if department == "Sales" else 0],
        "Department_Research & Development": [1 if department == "Research & Development" else 0],
        "BusinessTravel_Travel_Rarely": [1 if business_travel == "Travel_Rarely" else 0],
        "BusinessTravel_Travel_Frequently": [1 if business_travel == "Travel_Frequently" else 0],
    }
    input_df = pd.DataFrame(input_dict)
    input_df = input_df.reindex(columns=train_columns, fill_value=0)
    input_scaled = scaler.transform(input_df)

    threshold = st.slider("Set Classification Threshold", 0.0, 1.0, 0.5, 0.01)

    if st.button("Predict Attrition"):
        y_prob = model.predict_proba(input_scaled)[0]
        st.write("🔎 Prediction Probabilities:", {"No": y_prob[0], "Yes": y_prob[1]})

        prediction = 1 if y_prob[1] >= threshold else 0
        result = "Yes (Likely to Leave)" if prediction == 1 else "No (Likely to Stay)"
        st.subheader(f"🔮 Prediction: **{result}**")
        st.caption(f"(Threshold = {threshold})")

# ===============================
# 7️⃣ About Project Page
# ===============================
elif page == "About Project":
    st.title("ℹ️ About This Project")

    st.markdown("""
    This Employee Attrition project aims to **analyze and predict employee turnover** in organizations.
    
    ---
    ### 🔎 Project Workflow
    1. **Data Cleaning & Preprocessing** – handled missing values, duplicates, encoding, transformations.  
    2. **Exploratory Data Analysis (EDA)** – visualized attrition patterns by department, job role, gender, etc.  
    3. **Feature Engineering** – created useful ratios/features, standardized numeric values.  
    4. **Model Development** – Logistic Regression & Random Forest tested.  
    5. **Imbalance Handling** – SMOTE oversampling for "Attrition = Yes".  
    6. **Evaluation** – Accuracy, Precision, Recall, F1-score, ROC-AUC.  
    7. **Streamlit Dashboard** – interactive app for HR teams.  

    ---
    ### 📊 Workflow Diagram
    **Data → Cleaning → EDA → Feature Engineering → Modeling → Evaluation → Dashboard**
    """)

    st.write("---")
    st.subheader("📂 Sample of Dataset")
    st.dataframe(df.sample(10))

    st.info("""
    **Goal:**  
    Help HR teams **understand attrition trends** and **predict employees at risk of leaving** 
    so they can take preventive actions like better engagement, promotions, or salary revisions.
    """)

# ===============================
# 8️⃣ Creator Info Page
# ===============================
elif page == "Creator Info":
    st.title("👨‍💻 Creator Info")
    st.markdown("""
    **Project By:** S.Thenmathy 
    📧 **Email:** your_email@example.com  
    🔗 **LinkedIn:** [linkedin.com/in/yourprofile](https://linkedin.com)  
    📝 **GitHub:** (https://github.com/Thenmathy/Capstone-3)  

    This dashboard was created as part of a **Capstone Project** on Employee Attrition Analysis & Prediction.
    """)
