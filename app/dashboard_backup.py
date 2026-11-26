from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.express as px
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.service import load_model,score_records,load_metrics

st.set_page_config(page_title="Customer Churn Intelligence",page_icon="📊",layout="wide")
st.markdown("<style>.block-container{padding-top:1.5rem;max-width:1500px} [data-testid='stSidebar']{border-right:1px solid #344054}</style>",unsafe_allow_html=True)
@st.cache_data
def sample(): return pd.read_csv(ROOT/"data"/"customers.csv")
@st.cache_resource
def model(): return load_model()
try:
    data=sample(); pipe=model()
except Exception as e:
    st.error(f"{e} — first run: python ml/train.py"); st.stop()

def score(df):

    rows = df.drop(
        columns=["churn"],
        errors="ignore"
    ).to_dict(orient="records")

    predictions = pd.DataFrame(
        score_records(rows, pipe)
    )

    # Remove duplicate customer_id from predictions
    predictions = predictions.drop(
        columns=["customer_id"],
        errors="ignore"
    )

    result = pd.concat(
        [
            df.reset_index(drop=True),
            predictions.reset_index(drop=True)
        ],
        axis=1
    )

    return result

st.sidebar.title("Customer Intelligence")
page=st.sidebar.radio("Workspace",["Overview","Customer Explorer","Score Customers","Model Performance","About"])
st.sidebar.caption("Churn risk / Retention decisions")
if page=="Overview":
    st.title("Customer Churn Intelligence")
    st.caption("Understand customer risk, revenue exposure and retention priorities.")
    result=score(data)
    a,b,c,d=st.columns(4)
    a.metric("Customers",f"{len(data):,}")
    b.metric("Historical churn",f"{data.churn.mean()*100:.1f}%")
    c.metric("High / critical risk",f"{result.risk_band.isin(['High','Critical']).sum():,}")
    d.metric("Expected monthly revenue exposure",f"₹{result.monthly_revenue_at_risk.sum():,.0f}")
    st.caption("Probability-weighted estimate on synthetic sample data; not realised savings.")
    l,r=st.columns(2)
    with l:
        st.subheader("Risk distribution")
        counts=result.risk_band.value_counts().reindex(["Low","Medium","High","Critical"],fill_value=0).rename_axis("Risk").reset_index(name="Customers")
        st.plotly_chart(px.bar(counts,x="Risk",y="Customers",color="Risk"),use_container_width=True)
    with r:
        st.subheader("Historical churn by contract")
        agg=data.groupby("contract_type",as_index=False).churn.mean()
        agg["Churn rate (%)"]=agg.churn*100
        st.plotly_chart(px.bar(agg,x="contract_type",y="Churn rate (%)"),use_container_width=True)
    st.subheader("Customers to review first")
    st.dataframe(result.sort_values("churn_probability",ascending=False)[["customer_id","tenure_months","contract_type","monthly_charges","churn_probability","risk_band","recommended_action"]].head(12),use_container_width=True,hide_index=True)
elif page=="Customer Explorer":
    st.title("Customer Explorer")
    result=score(data)
    x,y,z=st.columns(3)
    risks=x.multiselect("Risk band",["Low","Medium","High","Critical"],["High","Critical"])
    contracts=y.multiselect("Contract",sorted(data.contract_type.unique()),list(data.contract_type.unique()))
    tenure=z.slider("Minimum tenure",0,int(data.tenure_months.max()),0)
    view=result[result.risk_band.isin(risks)&result.contract_type.isin(contracts)&(result.tenure_months>=tenure)]
    st.write(f"{len(view):,} customers")
    st.dataframe(view[["customer_id","tenure_months","contract_type","monthly_charges","support_tickets","churn_probability","risk_band","risk_reasons","recommended_action"]],use_container_width=True,hide_index=True)
    st.download_button("Download filtered CSV",view.to_csv(index=False).encode(),"customer_risk_review.csv","text/csv")
elif page=="Score Customers":
    st.title("Score Your Customer Data")
    st.write("Upload a CSV with the documented input fields. The churn label is optional.")
    upload=st.file_uploader("Customer CSV",type=["csv"])
    if upload:
        try:
            incoming=pd.read_csv(upload)
            records=incoming.drop(columns=["churn"],errors="ignore").to_dict("records")
            predictions=pd.DataFrame(score_records(records,pipe))
            combined=pd.concat([incoming.reset_index(drop=True),predictions.drop(columns=["customer_id"])],axis=1)
            st.success(f"Scored {len(combined):,} customers")
            st.dataframe(combined,use_container_width=True,hide_index=True)
            st.download_button("Download scored CSV",combined.to_csv(index=False).encode(),"scored_customers.csv","text/csv")
        except Exception as e: st.error(f"Unable to score file: {e}")
else:
    st.title("Model Performance" if page=="Model Performance" else "About this project")
    if page=="Model Performance":
        m=load_metrics()
        if "metrics" not in m: st.warning("Train model first.")
        else:
            st.caption(f"Selected: {m['model_name']} | Holdout rows: {m['holdout_rows']}")
            cols=st.columns(5)
            for col,key in zip(cols,["roc_auc","accuracy","precision","recall","f1"]): col.metric(key.replace("_"," ").title(),f"{m['metrics'][key]:.3f}")
            st.subheader("Confusion matrix")
            st.dataframe(pd.DataFrame(m["metrics"]["confusion_matrix"],index=["Actual no churn","Actual churn"],columns=["Predicted no churn","Predicted churn"]),use_container_width=True)
            st.subheader("Candidate comparison")
            st.dataframe(pd.DataFrame(m["all_candidates"]).T.reset_index(names="model"),use_container_width=True)
            st.caption("Metrics use a stratified holdout from synthetic data. Validate on real time-based data before operational use.")
    else:
        st.markdown("**Purpose:** prioritise customers who may be at risk and help teams plan useful retention conversations. A score is a probability estimate, not certainty. Reasons shown are rule-based indicators, not causal explanations or SHAP values. Bundled customer records are synthetic.")
        st.markdown("**Next production steps:** connect governed CRM data, add authentication, persist campaign outcomes, assess calibration and fairness, monitor drift, and test retention actions with controlled experiments.")
