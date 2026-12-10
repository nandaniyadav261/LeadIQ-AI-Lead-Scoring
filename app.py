from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.exceptions import NotFittedError
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="LeadIQ | AI Lead Intelligence", page_icon="📊", layout="wide"
)


# =====================================
# CACHED LOADERS & COMPUTATIONS
# =====================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_DIR / "bank_marketing.csv")
    df["converted"] = (df["y"].astype(str).str.lower() == "yes").astype(int)
    df["Age Group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"],
    )
    return df


@st.cache_data
def load_comparison():
    return pd.read_csv(MODEL_DIR / "model_comparison.csv")


@st.cache_resource
def load_prediction_assets():
    model = joblib.load(MODEL_DIR / "logistic_regression_optimized.joblib")
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    threshold_file = MODEL_DIR / "decision_threshold.txt"
    threshold = (
        float(threshold_file.read_text().strip())
        if threshold_file.exists()
        else 0.5
    )
    return model, preprocessor, threshold


@st.cache_data
def get_segment_analyses(df):
    job_df = (
        df.groupby("job")["converted"]
        .mean()
        .mul(100)
        .reset_index(name="Conversion Rate")
        .sort_values("Conversion Rate", ascending=False)
    )
    edu_df = (
        df.groupby("education")["converted"]
        .mean()
        .mul(100)
        .reset_index(name="Conversion Rate")
        .sort_values("Conversion Rate", ascending=False)
    )
    age_df = (
        df.groupby("Age Group", observed=False)["converted"]
        .mean()
        .mul(100)
        .reset_index(name="Conversion Rate")
    )
    options = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in [
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "poutcome",
        ]
    }
    return job_df, edu_df, age_df, options


def get_feature_contributions(model, preprocessor, processed_row):
    """Calculates feature-level contributions for a single Logistic Regression prediction."""
    if not hasattr(model, "coef_"):
        return None

    # Convert sparse matrix to dense 1D array if needed
    row_values = (
        processed_row.toarray().ravel()
        if hasattr(processed_row, "toarray")
        else np.asarray(processed_row).ravel()
    )
    weights = model.coef_.ravel()

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"Feature {i}" for i in range(len(weights))]

    # Clean transformer prefixes like 'num__' or 'cat__' for readability
    clean_names = [name.split("__")[-1] for name in feature_names]
    contributions = row_values * weights

    contrib_df = pd.DataFrame(
        {"Feature": clean_names, "Impact": contributions}
    )
    # Keep active/non-zero features and sort by strongest absolute effect
    contrib_df = contrib_df[contrib_df["Impact"].abs() > 1e-4].copy()
    contrib_df["AbsImpact"] = contrib_df["Impact"].abs()
    contrib_df = contrib_df.sort_values("AbsImpact", ascending=False).head(8)
    contrib_df["Direction"] = np.where(
        contrib_df["Impact"] >= 0,
        "Increases Conversion Odds",
        "Decreases Conversion Odds",
    )
    return contrib_df.sort_values("Impact", ascending=True)


df = load_data()
comparison = load_comparison()
model, preprocessor, threshold = load_prediction_assets()
job_analysis, education_analysis, age_analysis, dropdown_options = (
    get_segment_analyses(df)
)

# =====================================
# HEADER & TABS
# =====================================
st.title("📊 LeadIQ")
st.subheader("AI-Powered Lead Scoring & Customer Intelligence")
st.caption("Prototype built using the UCI Bank Marketing dataset.")

tab_overview, tab_scoring, tab_intel = st.tabs(
    ["📈 Overview & Models", "🎯 AI Lead Scoring", "👥 Customer Intelligence"]
)

# -------------------------------------
# TAB 1: OVERVIEW & MODELS
# -------------------------------------
with tab_overview:
    total_leads = len(df)
    converted_leads = int(df["converted"].sum())
    non_converted = total_leads - converted_leads
    conversion_rate = (converted_leads / total_leads) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Leads", f"{total_leads:,}")
    col2.metric("Converted Leads", f"{converted_leads:,}")
    col3.metric("Not Converted", f"{non_converted:,}")
    col4.metric("Conversion Rate", f"{conversion_rate:.2f}%")

    st.divider()
    c_left, c_right = st.columns([1, 1.4])

    with c_left:
        st.subheader("Lead Conversion Overview")
        conversion_data = pd.DataFrame({
            "Category": ["Converted", "Not Converted"],
            "Count": [converted_leads, non_converted],
        })
        fig = px.pie(
            conversion_data,
            names="Category",
            values="Count",
            hole=0.5,
            title="Conversion Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c_right:
        st.subheader("Machine Learning Model Performance")
        st.dataframe(
            comparison.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "ROC-AUC": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            f"Current candidate model: Optimized Logistic Regression | "
            f"Decision Threshold: {threshold:.4f}"
        )

# -------------------------------------
# TAB 2: AI LEAD SCORING (SINGLE & BATCH)
# -------------------------------------
with tab_scoring:
    scoring_mode = st.radio(
        "Select Scoring Mode",
        ["Single Lead Prediction", "Batch CSV Scoring"],
        horizontal=True,
    )

    if scoring_mode == "Single Lead Prediction":
        st.write(
            "Enter customer information to estimate the probability of conversion."
        )

        with st.form("lead_scoring_form"):
            col1, col2 = st.columns(2)
            with col1:
                age = st.number_input(
                    "Customer Age", min_value=18, max_value=100, value=35
                )
                balance = st.number_input("Account Balance", value=1000)
                previous = st.number_input(
                    "Previous Contacts", min_value=0, value=0
                )
                job = st.selectbox("Job", dropdown_options["job"])
                marital = st.selectbox(
                    "Marital Status", dropdown_options["marital"]
                )
                education = st.selectbox(
                    "Education", dropdown_options["education"]
                )

            with col2:
                default = st.selectbox(
                    "Credit Default", dropdown_options["default"]
                )
                housing = st.selectbox(
                    "Housing Loan", dropdown_options["housing"]
                )
                loan = st.selectbox("Personal Loan", dropdown_options["loan"])
                poutcome = st.selectbox(
                    "Previous Campaign Outcome", dropdown_options["poutcome"]
                )

            submitted = st.form_submit_button(
                "Predict Lead Score", use_container_width=True
            )

        if submitted:
            input_data = pd.DataFrame([{
                "age": age,
                "balance": balance,
                "previous": previous,
                "job": job,
                "marital": marital,
                "education": education,
                "default": default,
                "housing": housing,
                "loan": loan,
                "poutcome": poutcome,
            }])

            try:
                processed_input = preprocessor.transform(input_data)
                probability = float(model.predict_proba(processed_input)[0][1])
                lead_score = probability * 100

                st.divider()
                st.subheader("Prediction Results")

                m1, m2 = st.columns(2)
                m1.metric("Lead Score", f"{lead_score:.2f}/100")
                m2.metric("Conversion Probability", f"{probability * 100:.2f}%")
                st.progress(probability)

                if probability >= threshold:
                    st.success(
                        "**Predicted Category: Likely Conversion** — Prioritize this customer for follow-up."
                    )
                else:
                    st.warning(
                        "**Predicted Category: Lower Conversion Likelihood** — Consider further engagement before prioritizing."
                    )

                # Per-lead Explainability Chart
                contrib_df = get_feature_contributions(
                    model, preprocessor, processed_input
                )
                if contrib_df is not None and not contrib_df.empty:
                    st.subheader("Why did this lead get this score?")
                    fig_explain = px.bar(
                        contrib_df,
                        x="Impact",
                        y="Feature",
                        color="Direction",
                        orientation="h",
                        color_discrete_map={
                            "Increases Conversion Odds": "#2ecc71",
                            "Decreases Conversion Odds": "#e74c3c",
                        },
                        title="Top Feature Contributions (Log-Odds Impact)",
                    )
                    st.plotly_chart(fig_explain, use_container_width=True)

            except (NotFittedError, ValueError, Exception) as error:
                st.error(f"Prediction failed: {error}")

    else:
        st.write(
            "Upload a CSV containing customer records to score leads in bulk."
        )
        required_cols = [
            "age",
            "balance",
            "previous",
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "poutcome",
        ]

        # Sample template download so users can test immediately
        sample_csv = df[required_cols].head(20).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample Leads CSV (20 rows)",
            data=sample_csv,
            file_name="sample_leads.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload Leads CSV", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing = [
                    c for c in required_cols if c not in batch_df.columns
                ]

                if missing:
                    st.error(f"Uploaded CSV is missing required columns: {missing}")
                else:
                    processed_batch = preprocessor.transform(
                        batch_df[required_cols]
                    )
                    probs = model.predict_proba(processed_batch)[:, 1]

                    results_df = batch_df.copy()
                    results_df["Lead Score"] = (probs * 100).round(2)
                    results_df["Conversion Probability (%)"] = (
                        probs * 100
                    ).round(2)
                    results_df["Priority"] = np.where(
                        probs >= threshold, "High Priority", "Standard"
                    )
                    results_df = results_df.sort_values(
                        "Lead Score", ascending=False
                    )

                    high_priority_count = int(
                        (results_df["Priority"] == "High Priority").sum()
                    )
                    b1, b2 = st.columns(2)
                    b1.metric("Total Leads Scored", f"{len(results_df):,}")
                    b2.metric(
                        "High Priority Leads", f"{high_priority_count:,}"
                    )

                    st.dataframe(
                        results_df.head(50),
                        use_container_width=True,
                        hide_index=True,
                    )

                    scored_csv = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Scored Leads CSV",
                        data=scored_csv,
                        file_name="scored_leads.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as error:
                st.error(f"Batch scoring failed: {error}")

# -------------------------------------
# TAB 3: CUSTOMER INTELLIGENCE
# -------------------------------------
with tab_intel:
    col1, col2 = st.columns(2)
    with col1:
        fig_job = px.bar(
            job_analysis,
            x="job",
            y="Conversion Rate",
            text_auto=".1f",
            title="Conversion Rate by Job (%)",
            labels={"job": "Job Category"},
        )
        fig_job.update_traces(textposition="outside", cliponaxis=False)
        fig_job.update_yaxes(
            range=[0, job_analysis["Conversion Rate"].max() * 1.18]
        )
        st.plotly_chart(fig_job, use_container_width=True)

    with col2:
        fig_education = px.bar(
            education_analysis,
            x="education",
            y="Conversion Rate",
            text_auto=".1f",
            title="Conversion Rate by Education (%)",
            labels={"education": "Education"},
        )
        fig_education.update_traces(textposition="outside", cliponaxis=False)
        fig_education.update_yaxes(
            range=[0, education_analysis["Conversion Rate"].max() * 1.18]
        )
        st.plotly_chart(fig_education, use_container_width=True)

    fig_age = px.bar(
        age_analysis,
        x="Age Group",
        y="Conversion Rate",
        text_auto=".1f",
        title="Age Group Conversion Analysis (%)",
        labels={"Age Group": "Customer Age Group"},
    )
    fig_age.update_traces(textposition="outside", cliponaxis=False)
    fig_age.update_yaxes(range=[0, age_analysis["Conversion Rate"].max() * 1.18])
    st.plotly_chart(fig_age, use_container_width=True)

    st.divider()
    st.subheader("Customer Data Explorer")
    selected_job = st.selectbox(
        "Filter by Job",
        ["All"] + dropdown_options["job"],
        key="customer_job_filter",
    )

    filtered_df = df if selected_job == "All" else df[df["job"] == selected_job]
    display_cols = [
        "age",
        "job",
        "education",
        "marital",
        "balance",
        "housing",
        "loan",
        "y",
    ]

    st.dataframe(
        filtered_df[display_cols].head(100),
        use_container_width=True,
        hide_index=True,
    )