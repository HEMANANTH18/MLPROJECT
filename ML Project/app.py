import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard",
    layout="wide",
)

st.title("Credit Card Fraud Detection System – Streamlit Dashboard")

st.markdown(
    """
This dashboard implements a complete **Credit Card Fraud Detection pipeline** with:

- **Multi-model training**
- **Class imbalance handling (SMOTE)**
- **Model evaluation & comparison**
- **Interactive fraud prediction & simulation**
"""
)


@st.cache_data(show_spinner=True)
def load_data(path: str = "fraudTest.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def module_data_loading():
    st.header("Module 1: Data Loading")

    try:
        df = load_data()
    except FileNotFoundError:
        st.error("File `creditcard.csv` not found. Please place it in the same folder as `app.py`.")
        return None

    st.subheader("First 5 Rows")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Column Names")
    st.write(df.columns.tolist())

    st.subheader("Data Types")
    st.write(df.dtypes)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    return df


def module_eda(df: pd.DataFrame):
    st.header("Module 2: Exploratory Data Analysis (EDA)")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Class Distribution (0 = Legit, 1 = Fraud)")
        class_counts = df["is_fraud"].value_counts()
        st.bar_chart(class_counts)

        st.markdown("**Counts:**")
        st.write(class_counts)

        st.markdown("**Severe Class Imbalance:**")
        if 1 in class_counts:
            ratio = class_counts.get(0, 0) / max(class_counts.get(1, 1), 1)
            st.write(f"Legitimate / Fraud ratio ≈ {ratio:.2f}:1")
        else:
            st.write("No fraud cases present in this sample.")

    with col2:
        st.subheader("Transaction Amount Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["amt"], bins=50, kde=True, ax=ax)
        ax.set_title("Transaction Amount Distribution")
        st.pyplot(fig)

    st.subheader("Correlation Heatmap (Subset)")
    corr_cols = ["amt", "unix_time", "lat", "long", "city_pop", "merch_lat", "merch_long", "is_fraud"]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Time vs Fraud Analysis (using unix_time bins)")
    if "unix_time" in df.columns:
        df_time = df.copy()
        df_time["is_fraud_flag"] = df_time["is_fraud"]
        time_fraud = df_time.groupby(pd.cut(df_time["unix_time"], bins=20))["is_fraud_flag"].mean()
        fig, ax = plt.subplots()
        time_fraud.plot(kind="bar", ax=ax)
        ax.set_ylabel("Fraud Rate")
        ax.set_title("Fraud Rate vs unix_time Bins")
        st.pyplot(fig)


def preprocess_data(df: pd.DataFrame):
    st.header("Module 3: Data Preprocessing")

    st.subheader("Duplicate Handling")
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    st.write(f"Removed {before - after} duplicate rows.")

    st.subheader("Missing Values")
    st.write(df.isnull().sum())
    st.write("Dataset has no missing values in this benchmark dataset.")

    st.subheader("Normalize `amt` with StandardScaler")
    df = df.copy()
    scaler_amount = StandardScaler()
    df["amt_scaled"] = scaler_amount.fit_transform(df[["amt"]])

    st.subheader("Time Feature Handling (unix_time)")
    use_time = st.radio("How to treat `unix_time` feature?", ["Drop unix_time", "Scale unix_time"], index=1)

    feature_cols = ["lat", "long", "merch_lat", "merch_long", "city_pop", "amt_scaled"]

    if use_time == "Scale unix_time" and "unix_time" in df.columns:
        scaler_time = StandardScaler()
        df["unix_time_scaled"] = scaler_time.fit_transform(df[["unix_time"]])
        feature_cols = ["unix_time_scaled"] + feature_cols

    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["is_fraud"]

    st.write("Feature columns used:")
    st.write(feature_cols)

    return df, X, y, feature_cols


def handle_imbalance_and_scale(X, y, test_size=0.2, random_state=42):
    st.header("Modules 4 & 5: Class Imbalance Handling and Feature Scaling")

    st.subheader("Train-Test Split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    st.write("Class distribution BEFORE SMOTE (Training set):")
    before_counts = y_train.value_counts()
    st.bar_chart(before_counts)

    method = st.selectbox(
        "Select imbalance handling method",
        ["SMOTE (Recommended)", "None (No Resampling)"],
        index=0,
    )

    if method == "SMOTE (Recommended)":
        st.subheader("Applying SMOTE")
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        st.write("Class distribution AFTER SMOTE (Training set):")
        after_counts = pd.Series(y_train_res).value_counts()
        st.bar_chart(after_counts)
    else:
        X_train_res, y_train_res = X_train, y_train

    st.subheader("Feature Scaling with StandardScaler")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train_res, y_test, scaler


def train_models(X_train, y_train):
    st.header("Module 6: Multi-Model Training")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }

    trained_models = {}
    progress = st.progress(0)
    total = len(models)

    for i, (name, model) in enumerate(models.items(), start=1):
        with st.spinner(f"Training {name}..."):
            model.fit(X_train, y_train)
            trained_models[name] = model
        progress.progress(i / total)

    st.success("All models trained successfully.")
    return trained_models


def evaluate_models(models, X_test, y_test):
    st.header("Module 7: Model Evaluation")

    results = []
    confusion_matrices = {}
    roc_data = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            if hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                y_proba = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            else:
                y_proba = y_pred

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        try:
            roc = roc_auc_score(y_test, y_proba)
        except ValueError:
            roc = np.nan

        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[name] = cm

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, roc)

        results.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1 Score": f1,
                "ROC-AUC": roc,
            }
        )

    model_results = pd.DataFrame(results).sort_values(by="Recall", ascending=False)
    st.subheader("Model Evaluation Results (`model_results`)")
    st.dataframe(
        model_results.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        )
    )

    return model_results, confusion_matrices, roc_data


def compare_and_select_model(model_results, models):
    st.header("Module 8: Model Comparison")

    st.subheader("Bar Chart – Accuracy")
    fig_acc = px.bar(
        model_results,
        x="Model",
        y="Accuracy",
        color="Model",
        text="Accuracy",
        title="Model Accuracy Comparison",
    )
    st.plotly_chart(fig_acc, use_container_width=True)

    st.subheader("Bar Chart – Recall (Important for Fraud Detection)")
    fig_rec = px.bar(
        model_results,
        x="Model",
        y="Recall",
        color="Model",
        text="Recall",
        title="Model Recall Comparison",
    )
    st.plotly_chart(fig_rec, use_container_width=True)

    best_row = model_results.sort_values(by=["Recall", "ROC-AUC"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = models[best_model_name]

    st.subheader("Best Model Selection")
    st.write("Best model is chosen based on **highest Recall** and then **ROC-AUC**.")
    st.success(f"Best Model Selected: {best_model_name}")

    return best_model_name, best_model


def user_input_form(feature_cols):
    st.header("Module 9: Streamlit User Input")

    st.markdown("Provide transaction details to predict whether it's Fraud or Legitimate.")

    input_data = {}
    cols = st.columns(4)
    for idx, col_name in enumerate(feature_cols):
        with cols[idx % 4]:
            input_data[col_name] = st.number_input(
                label=col_name,
                value=0.0,
                format="%.6f",
            )

    input_df = pd.DataFrame([input_data])
    return input_df


def fraud_prediction(best_model, scaler, input_df, feature_cols):
    st.header("Module 10: Fraud Prediction")

    X_user = input_df[feature_cols].values
    X_user_scaled = scaler.transform(X_user)

    pred = best_model.predict(X_user_scaled)[0]

    if hasattr(best_model, "predict_proba"):
        prob = best_model.predict_proba(X_user_scaled)[0][1]
    else:
        if hasattr(best_model, "decision_function"):
            score = best_model.decision_function(X_user_scaled)[0]
            prob = 1 / (1 + np.exp(-score))
        else:
            prob = float(pred)

    st.subheader("Prediction Result")
    if pred == 1:
        st.error("Fraud (High Risk)")
    else:
        st.success("Legitimate (Safe)")

    st.subheader("Fraud Probability Score")
    st.write(f"{prob:.4f}")

    return int(pred), float(prob)


def fraud_risk_analysis(input_df, pred_label, prob):
    st.header("Module 11: Fraud Risk Analysis")

    amount = (
        input_df.get("amt_scaled", input_df.iloc[0]).iloc[0]
        if "amt_scaled" in input_df
        else None
    )

    risk = "Low"
    if prob > 0.8:
        risk = "High"
    elif prob > 0.5:
        risk = "Medium"

    st.subheader("Risk Level")
    st.write(f"Estimated Risk Level: **{risk}**")

    st.subheader("Analysis Notes")
    notes = []
    if prob > 0.8:
        notes.append("Very high model confidence of fraud.")
    elif prob > 0.5:
        notes.append("Moderate model confidence of fraud.")
    else:
        notes.append("Model considers this transaction relatively safe.")

    if amount is not None:
        if amount > 1.0:
            notes.append("High normalized transaction amount.")
        elif amount < -1.0:
            notes.append("Unusually low normalized transaction amount.")

    if pred_label == 1:
        notes.append("Model predicted FRAUD – treat as suspicious.")

    for n in notes:
        st.write(f"- {n}")


def recommendation_engine(pred_label):
    st.header("Module 12: Recommendation Engine")

    if pred_label == 1:
        st.subheader("Recommended Actions for Fraudulent Transaction")
        st.write("- Block transaction immediately")
        st.write("- Notify user and bank")
        st.write("- Enable strong OTP / multi-factor verification")
        st.write("- Flag account for continuous monitoring")
    else:
        st.subheader("Recommended Actions for Legitimate Transaction")
        st.write("- Approve transaction")
        st.write("- Continue normal monitoring")
        st.write("- Optionally log as normal behavior for profiling")


def fraud_simulation(best_model, scaler, input_df, feature_cols):
    st.header("Module 13: Fraud Simulation")

    st.markdown("Simulate how changes in transaction attributes impact fraud probability.")

    base_df = input_df.copy()

    st.subheader("Scenario 1: Increase Transaction Amount (amt_scaled)")
    amount_multiplier = st.slider(
        "Increase `amt_scaled` by factor",
        min_value=1.0,
        max_value=5.0,
        value=2.0,
        step=0.5,
    )
    scen1_df = base_df.copy()
    if "amt_scaled" in scen1_df.columns:
        scen1_df["amt_scaled"] = scen1_df["amt_scaled"] * amount_multiplier

    st.subheader("Scenario 2: Modify Merchant Latitude (merch_lat)")
    scen2_df = base_df.copy()
    if "merch_lat" in scen2_df.columns:
        v_shift = st.slider(
            "Adjust merch_lat by",
            min_value=-5.0,
            max_value=5.0,
            value=2.0,
            step=0.5,
        )
        scen2_df["merch_lat"] = scen2_df["merch_lat"] + v_shift

    def _predict_proba(df_):
        X_ = df_[feature_cols].values
        X_scaled_ = scaler.transform(X_)
        if hasattr(best_model, "predict_proba"):
            return best_model.predict_proba(X_scaled_)[0][1]
        if hasattr(best_model, "decision_function"):
            score_ = best_model.decision_function(X_scaled_)[0]
            return 1 / (1 + np.exp(-score_))
        return float(best_model.predict(X_scaled_)[0])

    base_prob = _predict_proba(base_df)
    scen1_prob = _predict_proba(scen1_df)
    scen2_prob = _predict_proba(scen2_df)

    comparison_df = pd.DataFrame(
        {
            "Scenario": ["Base", "Increased Amount", "Modified V14"],
            "Fraud Probability": [base_prob, scen1_prob, scen2_prob],
        }
    )

    st.subheader("Scenario Comparison")
    st.dataframe(comparison_df.style.format({"Fraud Probability": "{:.4f}"}))

    fig = px.bar(
        comparison_df,
        x="Scenario",
        y="Fraud Probability",
        color="Scenario",
        text="Fraud Probability",
        title="Fraud Probability Across Scenarios",
    )
    st.plotly_chart(fig, use_container_width=True)


def additional_visualizations(df, model_results, confusion_matrices, roc_data):
    st.header("Module 14: Visualization")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Class Distribution",
            "Model Comparison",
            "Confusion Matrix",
            "Correlation Heatmap",
            "ROC Curves",
            "Amount vs Fraud",
        ]
    )

    with tab1:
        st.subheader("Class Distribution")
        class_counts = df["is_fraud"].value_counts().rename({0: "Legit", 1: "Fraud"})
        fig1 = px.bar(
            class_counts,
            x=class_counts.index,
            y=class_counts.values,
            labels={"x": "Class", "y": "Count"},
            title="Class Distribution",
        )
        st.plotly_chart(fig1, use_container_width=True)

    with tab2:
        st.subheader("Model Comparison (Accuracy & Recall)")
        fig_acc = px.bar(
            model_results,
            x="Model",
            y=["Accuracy", "Recall"],
            barmode="group",
            title="Accuracy vs Recall per Model",
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    with tab3:
        st.subheader("Confusion Matrix")
        selected_model = st.selectbox(
            "Select model for confusion matrix", list(confusion_matrices.keys())
        )
        cm = confusion_matrices[selected_model]
        fig, ax = plt.subplots()
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["True Legit", "True Fraud"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix – {selected_model}")
        st.pyplot(fig)

    with tab4:
        st.subheader("Correlation Heatmap (Subset)")
        corr_cols = ["amt", "unix_time", "lat", "long", "city_pop", "merch_lat", "merch_long", "is_fraud"]
        corr_cols = [c for c in corr_cols if c in df.columns]
        corr = df[corr_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    with tab5:
        st.subheader("ROC Curves")
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, (fpr, tpr, roc_auc) in roc_data.items():
            ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves")
        ax.legend()
        st.pyplot(fig)

    with tab6:
        st.subheader("Transaction Amount vs Fraud")
        sample_df = df.sample(min(10000, len(df)), random_state=42)
        fig = px.box(
            sample_df,
            x="is_fraud",
            y="amt",
            points="outliers",
            labels={"is_fraud": "Class (0=Legit, 1=Fraud)", "amt": "Amount"},
            title="Transaction Amount vs Class",
        )
        st.plotly_chart(fig, use_container_width=True)


def main():
    st.sidebar.title("Navigation")
    st.sidebar.markdown("Use the controls below to run the full pipeline.")

    df = module_data_loading()
    if df is None:
        return

    with st.expander("Show EDA (Module 2)", expanded=False):
        module_eda(df)

    st.sidebar.subheader("Training Configuration")
    test_size = (
        st.sidebar.slider(
            "Test Size (%)", min_value=10, max_value=40, value=20, step=5
        )
        / 100.0
    )

    st.markdown("---")
    st.subheader("Model Training Pipeline")

    if st.button("Run Full Training Pipeline"):
        df_proc, X, y, feature_cols = preprocess_data(df)
        X_train_scaled, X_test_scaled, y_train_res, y_test, scaler = (
            handle_imbalance_and_scale(X, y, test_size=test_size)
        )

        models = train_models(X_train_scaled, y_train_res)

        model_results, confusion_matrices, roc_data = evaluate_models(
            models, X_test_scaled, y_test
        )

        best_model_name, best_model = compare_and_select_model(
            model_results, models
        )

        st.session_state["trained"] = True
        st.session_state["df_proc"] = df_proc
        st.session_state["feature_cols"] = feature_cols
        st.session_state["scaler"] = scaler
        st.session_state["best_model"] = best_model
        st.session_state["best_model_name"] = best_model_name
        st.session_state["model_results"] = model_results
        st.session_state["confusion_matrices"] = confusion_matrices
        st.session_state["roc_data"] = roc_data

    if st.session_state.get("trained", False):
        st.success(
            f"Pipeline already trained. Best model: {st.session_state['best_model_name']}"
        )

        feature_cols = st.session_state["feature_cols"]
        scaler = st.session_state["scaler"]
        best_model = st.session_state["best_model"]
        df_proc = st.session_state["df_proc"]
        model_results = st.session_state["model_results"]
        confusion_matrices = st.session_state["confusion_matrices"]
        roc_data = st.session_state["roc_data"]

        input_df = user_input_form(feature_cols)
        if st.button("Predict Fraud for Input"):
            pred_label, prob = fraud_prediction(
                best_model, scaler, input_df, feature_cols
            )
            fraud_risk_analysis(input_df, pred_label, prob)
            recommendation_engine(pred_label)
            fraud_simulation(best_model, scaler, input_df, feature_cols)

        additional_visualizations(df_proc, model_results, confusion_matrices, roc_data)
    else:
        st.info(
            "Run the full training pipeline first to enable prediction and advanced visualizations."
        )


if __name__ == "__main__":
    main()

