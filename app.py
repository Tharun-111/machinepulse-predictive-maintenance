"""Streamlit interface for the AI4I maintenance benchmark."""
import io

import pandas as pd
import streamlit as st

from src.model import DATA, FEATURES, TARGET, load_data, predict, train

st.set_page_config(page_title="MachinePulse | Maintenance Analytics", page_icon="⚙️", layout="wide")
st.title("⚙️ MachinePulse")
st.subheader("Failure risk screening for industrial sensor records")
st.info("Educational benchmark using synthetic data. Scores are not calibrated probabilities, "
        "should not be used for automated maintenance decisions, and do not forecast future downtime.")


@st.cache_resource
def model_bundle():
    return train()


@st.cache_data
def dataset():
    return load_data()


model, threshold, bounds, report = model_bundle()
df = dataset()
tab1, tab2, tab3 = st.tabs(["Risk screening", "Benchmark analytics", "Model evaluation"])

with tab1:
    st.markdown("#### Single-record screening")
    st.caption(f"Flag threshold {threshold:.3f}, selected to favor recall on validation data.")
    a, b, c = st.columns(3)
    kind = a.selectbox("Product type", ["L", "M", "H"], index=1)
    air = b.number_input("Air temperature (K)", min_value=0.1, max_value=1000., value=300., step=0.1)
    process = c.number_input("Process temperature (K)", min_value=0.1, max_value=1000., value=310., step=0.1)
    speed = a.number_input("Rotational speed (rpm)", min_value=1., max_value=20000., value=1500., step=10.)
    torque = b.number_input("Torque (Nm)", min_value=0., max_value=1000., value=40., step=0.5)
    wear = c.number_input("Tool wear (min)", min_value=0., max_value=10000., value=100., step=1.)
    result = predict(model, threshold, bounds, pd.DataFrame(
        [[kind, air, process, speed, torque, wear]], columns=FEATURES)).iloc[0]
    l, r = st.columns(2)
    l.metric("Failure score (0–1)", f"{result['Failure score']:.3f}")
    if result["Outside training range"]:
        r.warning("Outside the training range; treat this score as unreliable.")
    elif result["Review"] == "Review recommended":
        r.warning("Review recommended — model alert, not a maintenance instruction.")
    else:
        r.success("No model alert. This does not establish that a machine is safe.")

    st.divider()
    st.markdown("#### Batch screening")
    sample = df.loc[:, list(FEATURES)].iloc[[3, 12, 50, 102, 150, 200]].reset_index(drop=True)
    st.download_button("Download sample sensor CSV", sample.to_csv(index=False),
                       "sample_sensor_records.csv", "text/csv")
    upload = st.file_uploader("Upload a CSV with the six sensor fields (max 2 MB, 5,000 records)", type=["csv"])
    if upload is not None or st.checkbox("Preview sample batch", value=True):
        try:
            if upload is not None:
                if upload.size > 2_000_000:
                    raise ValueError("CSV exceeds the 2 MB limit.")
                frame = pd.read_csv(io.BytesIO(upload.getvalue()), nrows=5001)
                if len(frame) > 5000:
                    raise ValueError("Maximum 5,000 records per batch.")
            else:
                frame = sample
            result_batch = predict(model, threshold, bounds, frame)
            st.metric("Rows flagged for manual review", int((result_batch["Review"] == "Review recommended").sum()))
            st.dataframe(result_batch, hide_index=True, width='stretch')
            st.download_button("Download screening results", result_batch.to_csv(index=False),
                               "screening_results.csv", "text/csv")
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(str(exc))

with tab2:
    st.markdown("#### Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Records", f"{len(df):,}")
    b.metric("Observed failure labels", report["failure_count"])
    c.metric("Failure prevalence", f"{df[TARGET].mean():.2%}")
    st.caption("Full synthetic benchmark: descriptive charts, not held-out evaluation.")
    sensor = st.selectbox("Explore sensor distribution", list(FEATURES[1:]))
    bins = pd.cut(df[sensor], bins=12, duplicates="drop")
    hist = df.assign(bin=bins).groupby("bin", observed=True)[TARGET].agg(["count", "sum", "mean"])
    hist.index = hist.index.map(str); hist.columns = ["Records", "Failures", "Failure rate"]
    st.bar_chart(hist[["Records", "Failures"]])
    st.dataframe(hist, width='stretch')
    by_type = df.groupby("Type")[TARGET].agg(["count", "sum", "mean"])
    st.markdown("Product type and observed failure proportions")
    st.bar_chart(by_type["mean"])

with tab3:
    st.markdown("#### Evaluation on untouched final 15% of ordered records")
    selected = report["selected_model"]
    t = report["test"][selected]
    st.write(f"Selected model: **{selected}**. Model selection by validation average precision, "
             "then its alert threshold by validation F2. Neither choice uses the test block.")
    a, b, c, d = st.columns(4)
    a.metric("Average precision", f"{t['average_precision']:.3f}")
    b.metric("Recall", f"{t['recall']:.1%}")
    c.metric("Precision", f"{t['precision']:.1%}")
    d.metric("False negatives", t["fn"])
    st.dataframe(pd.DataFrame(report["test"]).T, width='stretch')
    st.markdown("**Confusion matrix**")
    st.dataframe(pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]],
                 index=["Actual no failure", "Actual failure"],
                 columns=["No alert", "Alert"]), width='stretch')
    st.markdown("**Validation comparison**")
    st.dataframe(pd.DataFrame(report["validation"]).T, width='stretch')
    st.markdown("**Ordered split**")
    st.dataframe(pd.DataFrame(report["splits"]).T, width='stretch')
    st.caption("Because the synthetic records are generated partly as random walks, a chronological-like "
               "row-order split is more cautious than a random split. No timestamps or machine histories "
               "are provided, so it is not a true prospective validation.")
st.divider()
st.caption("Data: UCI AI4I 2020 Predictive Maintenance Dataset • DOI 10.24432/C5HS5C • CC BY 4.0 • "
           "Synthetic benchmark, not production telemetry.")
