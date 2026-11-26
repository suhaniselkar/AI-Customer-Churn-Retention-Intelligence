from pathlib import Path
import hashlib
import io
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 1500px;}
    [data-testid="stSidebar"] {border-right: 1px solid #344054;}
    </style>
    """,
    unsafe_allow_html=True,
)

# Local development default. On Streamlit Community Cloud, configure
# CHURN_API_URL in App settings -> Secrets.
try:
    API_BASE_URL = st.secrets.get(
        "CHURN_API_URL",
        os.getenv("CHURN_API_URL", "http://127.0.0.1:8000"),
    ).rstrip("/")
except Exception:
    API_BASE_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000").rstrip("/")


def api_get(path: str):
    response = requests.get(f"{API_BASE_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def score_via_api(frame: pd.DataFrame) -> pd.DataFrame:
    """Send customer rows to the FastAPI batch endpoint in manageable chunks."""
    prediction_columns = {
        "churn_probability",
        "predicted_churn",
        "decision_threshold",
        "risk_band",
        "risk_reasons",
        "recommended_action",
        "monthly_revenue_at_risk",
        "explanation_type",
        "explanation_note",
    }

    # Accept an original CSV or a previously scored CSV without sending
    # existing prediction columns back to the model or duplicating them.
    output_frame = frame.drop(columns=list(prediction_columns), errors="ignore").copy()
    clean = output_frame.drop(columns=["churn"], errors="ignore").copy()

    if clean.empty:
        raise ValueError("The uploaded CSV has no customer rows.")

    # Convert pandas NaN/NaT values to JSON null.
    clean = clean.astype(object).where(pd.notna(clean), None)
    records = clean.to_dict(orient="records")

    all_predictions = []
    chunk_size = 100

    progress = st.progress(0, text="Scoring customers through FastAPI...")
    total_chunks = (len(records) + chunk_size - 1) // chunk_size

    for chunk_number, start in enumerate(range(0, len(records), chunk_size), start=1):
        chunk = records[start : start + chunk_size]
        response = requests.post(
            f"{API_BASE_URL}/predict/batch",
            json={"customers": chunk},
            timeout=120,
        )
        if not response.ok:
            try:
                detail = response.json()
            except ValueError:
                detail = response.text
            raise RuntimeError(
                f"FastAPI returned HTTP {response.status_code}: {detail}"
            )

        payload = response.json()
        if payload.get("count") != len(chunk):
            raise RuntimeError("API returned an unexpected prediction count.")

        all_predictions.extend(payload.get("predictions", []))
        progress.progress(
            chunk_number / total_chunks,
            text=f"Scored {min(start + len(chunk), len(records)):,} / {len(records):,} customers",
        )

    progress.empty()

    predictions = pd.DataFrame(all_predictions)
    if len(predictions) != len(clean):
        raise RuntimeError("Prediction rows do not match uploaded customer rows.")

    # Keep the original customer_id column once, and append API-generated fields.
    predictions = predictions.drop(columns=["customer_id"], errors="ignore")
    return pd.concat(
        [output_frame.reset_index(drop=True), predictions.reset_index(drop=True)],
        axis=1,
    )


@st.cache_data
def load_demo_data():
    return pd.read_csv(ROOT / "data" / "customers.csv")


def get_active_data():
    uploaded = st.session_state.get("scored_data")
    if uploaded is not None:
        return uploaded, "Uploaded customer dataset", True

    demo = load_demo_data()
    try:
        scored_demo = score_via_api(demo)
        return scored_demo, "Bundled synthetic demo dataset", False
    except Exception as error:
        return demo, f"Bundled synthetic demo dataset (not scored: {error})", False


# -------------------- Sidebar / navigation --------------------

st.sidebar.title("Customer Intelligence")
page = st.sidebar.radio(
    "Workspace",
    [
        "Score Customers",
        "Overview",
        "Customer Explorer",
        "Model Performance",
        "About",
    ],
)
st.sidebar.caption("Churn risk / Retention decisions")

try:
    health = api_get("/health")
    st.sidebar.success("Prediction API connected")
except Exception:
    st.sidebar.error("Prediction API unavailable")
    st.sidebar.caption(f"API URL: {API_BASE_URL}")
    st.sidebar.caption("Start FastAPI locally or configure CHURN_API_URL.")

if st.session_state.get("scored_data") is not None:
    st.sidebar.info(
        f"Active dataset: {len(st.session_state.scored_data):,} uploaded customers"
    )
    if st.sidebar.button("Clear uploaded dataset", use_container_width=True):
        st.session_state.pop("scored_data", None)
        st.session_state.pop("upload_digest", None)
        st.rerun()


# -------------------- Score Customers --------------------

if page == "Score Customers":
    st.title("Score Your Customer Data")
    st.caption(
        "Upload a customer CSV. Predictions are generated by the connected FastAPI service."
    )

    st.info(
        "Start here: upload your original customer CSV. After successful scoring, "
        "the same uploaded results will appear in Overview and Customer Explorer."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"],
        help="Upload original customer records. Previously scored CSV files are also accepted.",
        key="customer_csv_upload",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(file_bytes).hexdigest()

        if st.session_state.get("upload_digest") != digest:
            try:
                incoming = pd.read_csv(io.BytesIO(file_bytes))
                st.write(f"Uploaded rows: **{len(incoming):,}**")

                if st.button("Score uploaded customers", type="primary"):
                    try:
                        with st.spinner("Connecting to FastAPI and scoring customers..."):
                            scored = score_via_api(incoming)
                        st.session_state["scored_data"] = scored
                        st.session_state["upload_digest"] = digest
                        st.success(
                            f"Successfully scored {len(scored):,} customers using the connected API."
                        )
                        st.rerun()
                    except Exception as error:
                        st.error(f"Unable to score file: {error}")
            except Exception as error:
                st.error(f"Unable to read CSV: {error}")
        else:
            st.success("This CSV has already been scored in the current session.")

    active = st.session_state.get("scored_data")
    if active is not None:
        st.divider()
        st.subheader("Latest scoring results")
        st.metric("Customers scored", f"{len(active):,}")
        st.dataframe(active, use_container_width=True, hide_index=True)
        st.download_button(
            "Download scored CSV",
            active.to_csv(index=False).encode("utf-8"),
            "scored_customers.csv",
            "text/csv",
            use_container_width=True,
        )
        st.success("Open Overview or Customer Explorer to analyse this uploaded dataset.")
    else:
        st.caption(
            "No uploaded dataset has been scored in this session. "
            "The Overview page will use bundled synthetic demo data."
        )


# -------------------- Overview --------------------

elif page == "Overview":
    st.title("Customer Churn Intelligence")
    st.caption("Understand customer risk, revenue exposure and retention priorities.")

    try:
        result, dataset_label, is_uploaded = get_active_data()
    except Exception as error:
        st.error(f"Unable to load dashboard data: {error}")
        st.stop()

    st.caption(f"Active data: {dataset_label}")
    if not is_uploaded:
        st.info(
            "You are viewing bundled synthetic demo data. Upload your own CSV in "
            "Score Customers to replace these results."
        )

    required_result_columns = {
        "risk_band",
        "churn_probability",
        "monthly_revenue_at_risk",
    }
    if not required_result_columns.issubset(result.columns):
        st.warning(
            "Predictions are not available. Check that FastAPI is running and the "
            "customer CSV contains the required input fields."
        )
        st.stop()

    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(result):,}")

    if "churn" in result.columns:
        b.metric("Historical churn", f"{pd.to_numeric(result['churn'], errors='coerce').mean() * 100:.1f}%")
    else:
        b.metric("Historical churn", "Not provided")

    c.metric(
        "High / critical risk",
        f"{result['risk_band'].isin(['High', 'Critical']).sum():,}",
    )
    d.metric(
        "Expected monthly revenue exposure",
        f"₹{pd.to_numeric(result['monthly_revenue_at_risk'], errors='coerce').sum():,.0f}",
    )

    st.caption(
        "Revenue exposure is a probability-weighted estimate, not realised savings."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Risk distribution")
        counts = (
            result["risk_band"]
            .value_counts()
            .reindex(["Low", "Medium", "High", "Critical"], fill_value=0)
            .rename_axis("Risk")
            .reset_index(name="Customers")
        )
        st.plotly_chart(
            px.bar(counts, x="Risk", y="Customers", color="Risk"),
            use_container_width=True,
        )

    with right:
        st.subheader("Historical churn by contract")
        if "churn" in result.columns and "contract_type" in result.columns:
            churn_values = pd.to_numeric(result["churn"], errors="coerce")
            chart_data = result.assign(_churn=churn_values).groupby(
                "contract_type", as_index=False
            )["_churn"].mean()
            chart_data["Churn rate (%)"] = chart_data["_churn"] * 100
            st.plotly_chart(
                px.bar(chart_data, x="contract_type", y="Churn rate (%)"),
                use_container_width=True,
            )
        else:
            st.info("Historical churn labels are not present in this uploaded CSV.")

    st.subheader("Customers to review first")
    columns_to_show = [
        column
        for column in [
            "customer_id",
            "tenure_months",
            "contract_type",
            "monthly_charges",
            "churn_probability",
            "risk_band",
            "recommended_action",
        ]
        if column in result.columns
    ]
    st.dataframe(
        result.sort_values("churn_probability", ascending=False)[columns_to_show].head(12),
        use_container_width=True,
        hide_index=True,
    )


# -------------------- Customer Explorer --------------------

elif page == "Customer Explorer":
    st.title("Customer Explorer")
    result, dataset_label, is_uploaded = get_active_data()
    st.caption(f"Active data: {dataset_label}")

    if not {"risk_band", "churn_probability"}.issubset(result.columns):
        st.warning("Customer predictions are unavailable. Check the FastAPI connection.")
        st.stop()

    x, y, z = st.columns(3)
    risks = x.multiselect(
        "Risk band",
        ["Low", "Medium", "High", "Critical"],
        ["High", "Critical"],
    )

    if "contract_type" in result.columns:
        contracts = y.multiselect(
            "Contract",
            sorted(result["contract_type"].dropna().astype(str).unique()),
            sorted(result["contract_type"].dropna().astype(str).unique()),
        )
        contract_mask = result["contract_type"].astype(str).isin(contracts)
    else:
        y.caption("No contract_type column")
        contract_mask = pd.Series(True, index=result.index)

    if "tenure_months" in result.columns:
        max_tenure = int(pd.to_numeric(result["tenure_months"], errors="coerce").max())
        tenure = z.slider("Minimum tenure", 0, max(max_tenure, 0), 0)
        tenure_mask = pd.to_numeric(result["tenure_months"], errors="coerce").fillna(0) >= tenure
    else:
        z.caption("No tenure_months column")
        tenure_mask = pd.Series(True, index=result.index)

    view = result[
        result["risk_band"].isin(risks) & contract_mask & tenure_mask
    ]
    st.write(f"**{len(view):,} customers**")
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered CSV",
        view.to_csv(index=False).encode("utf-8"),
        "customer_risk_review.csv",
        "text/csv",
        use_container_width=True,
    )


# -------------------- Model Performance --------------------

elif page == "Model Performance":
    st.title("Model Performance")
    try:
        metrics = api_get("/model/info")
        if "metrics" not in metrics:
            st.warning("Model evaluation metrics are not available.")
        else:
            st.caption(
                f"Selected model: {metrics.get('model_name', 'Unknown')} | "
                f"Holdout rows: {metrics.get('holdout_rows', 'N/A')}"
            )
            cols = st.columns(5)
            for col, key in zip(
                cols,
                ["roc_auc", "accuracy", "precision", "recall", "f1"],
            ):
                col.metric(
                    key.replace("_", " ").title(),
                    f"{metrics['metrics'][key]:.3f}",
                )

            st.subheader("Confusion matrix")
            st.dataframe(
                pd.DataFrame(
                    metrics["metrics"]["confusion_matrix"],
                    index=["Actual no churn", "Actual churn"],
                    columns=["Predicted no churn", "Predicted churn"],
                ),
                use_container_width=True,
            )

            if "all_candidates" in metrics:
                st.subheader("Candidate comparison")
                st.dataframe(
                    pd.DataFrame(metrics["all_candidates"]).T.reset_index(names="model"),
                    use_container_width=True,
                )

            st.caption(
                "Metrics use a stratified holdout from synthetic data. "
                "Validate on real time-based data before operational use."
            )
    except Exception as error:
        st.error(f"Unable to load model information from FastAPI: {error}")


# -------------------- About --------------------

elif page == "About":
    st.title("About this project")
    st.markdown(
        """
        **Purpose:** Prioritise customers who may be at risk and help teams plan
        useful retention conversations.

        A score is a probability estimate, not certainty. Reasons shown are
        rule-based indicators, not causal explanations or SHAP values.
        Bundled customer records are synthetic.

        **Production considerations:** Connect governed CRM data, add
        authentication, persist campaign outcomes, assess calibration and
        fairness, monitor drift, and test retention actions with controlled
        experiments.
        """
    )
