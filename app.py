import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


REQUIRED_COLUMNS = [
    "audit_id",
    "audit_date",
    "auditor",
    "operator",
    "route",
    "scenario_type",
    "clip_id",
    "session_id",
    "video_quality",
    "metadata_complete",
    "scenario_useful",
    "duplicate_clip",
    "audit_status",
    "recollection_required",
    "failure_reason",
    "review_notes",
]

VALID_VIDEO_QUALITY = {"Good", "Fair", "Poor"}
VALID_AUDIT_STATUS = {"Pass", "Needs Review", "Fail"}
DEFAULT_DATA_PATH = "data/clip_audits.csv"


@st.cache_data
def generate_sample_data(rows: int = 220, seed: int = 42) -> pd.DataFrame:
    """Create a realistic sample dataset for clip-audit workflows."""
    rng = np.random.default_rng(seed)

    auditors = ["A. Green", "B. Rivera", "C. Patel", "D. Kim"]
    operators = ["O. Jackson", "M. Chen", "R. Diaz", "S. Brown", "K. Singh"]
    routes = [
        "Harlem Uptown Loop",
        "Midtown Dense Traffic",
        "Queens Night Route",
        "Brooklyn Construction Route",
        "Airport Pickup Loop",
    ]
    scenarios = [
        "Pedestrian crossing",
        "Unprotected left turn",
        "Construction detour",
        "Lane ambiguity",
        "Cyclist interaction",
        "Double-parked obstruction",
        "Night glare",
    ]
    failure_reasons = [
        "None",
        "Missing metadata",
        "Poor visibility",
        "Duplicate capture",
        "Insufficient scenario value",
        "Truncated clip",
        "Bad timestamp",
    ]

    start_date = datetime.now() - timedelta(days=45)
    records = []

    for i in range(rows):
        audit_date = start_date + timedelta(days=int(rng.integers(0, 46)))
        video_quality = rng.choice(["Good", "Fair", "Poor"], p=[0.66, 0.24, 0.10])
        metadata_complete = bool(rng.choice([True, False], p=[0.84, 0.16]))
        scenario_useful = bool(rng.choice([True, False], p=[0.80, 0.20]))
        duplicate_clip = bool(rng.choice([True, False], p=[0.11, 0.89]))

        if video_quality == "Poor" or not metadata_complete or duplicate_clip:
            audit_status = rng.choice(["Fail", "Needs Review"], p=[0.62, 0.38])
        elif not scenario_useful:
            audit_status = rng.choice(["Needs Review", "Fail"], p=[0.72, 0.28])
        else:
            audit_status = rng.choice(["Pass", "Needs Review"], p=[0.86, 0.14])

        recollection_required = int(audit_status == "Fail" or (audit_status == "Needs Review" and not scenario_useful))
        failure_reason = "None"
        if audit_status != "Pass":
            options = [r for r in failure_reasons if r != "None"]
            failure_reason = rng.choice(options)

        records.append(
            {
                "audit_id": f"AUD-{3000 + i}",
                "audit_date": audit_date.date().isoformat(),
                "auditor": rng.choice(auditors),
                "operator": rng.choice(operators),
                "route": rng.choice(routes),
                "scenario_type": rng.choice(scenarios),
                "clip_id": f"CLIP-{70000 + i}",
                "session_id": f"SES-{5000 + int(rng.integers(0, 100))}",
                "video_quality": video_quality,
                "metadata_complete": metadata_complete,
                "scenario_useful": scenario_useful,
                "duplicate_clip": duplicate_clip,
                "audit_status": audit_status,
                "recollection_required": recollection_required,
                "failure_reason": failure_reason,
                "review_notes": f"Audit completed for {audit_status.lower()} decision.",
            }
        )

    return pd.DataFrame(records)


def validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def coerce_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)
    cleaned = df.copy()

    cleaned["audit_date"] = pd.to_datetime(cleaned["audit_date"], errors="coerce")
    if cleaned["audit_date"].isna().any():
        raise ValueError("Invalid audit_date values found.")

    for boolean_column in ["metadata_complete", "scenario_useful", "duplicate_clip"]:
        cleaned[boolean_column] = cleaned[boolean_column].astype(str).str.lower().map(
            {"true": True, "false": False}
        )
        if cleaned[boolean_column].isna().any():
            raise ValueError(f"Invalid boolean values found in {boolean_column}.")

    cleaned["recollection_required"] = pd.to_numeric(cleaned["recollection_required"], errors="coerce")
    if cleaned["recollection_required"].isna().any():
        raise ValueError("Invalid recollection_required values found.")
    cleaned["recollection_required"] = cleaned["recollection_required"].astype(int)

    invalid_quality = set(cleaned["video_quality"].astype(str)) - VALID_VIDEO_QUALITY
    if invalid_quality:
        raise ValueError("Invalid video_quality values found: " + ", ".join(sorted(invalid_quality)))

    invalid_status = set(cleaned["audit_status"].astype(str)) - VALID_AUDIT_STATUS
    if invalid_status:
        raise ValueError("Invalid audit_status values found: " + ", ".join(sorted(invalid_status)))

    return cleaned


@st.cache_data
def load_data_from_path(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_sample_data()
    return coerce_and_validate(df)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    return coerce_and_validate(df)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def filter_data(
    df: pd.DataFrame,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    auditors: Optional[List[str]] = None,
    operators: Optional[List[str]] = None,
    routes: Optional[List[str]] = None,
    scenarios: Optional[List[str]] = None,
    statuses: Optional[List[str]] = None,
) -> pd.DataFrame:
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered[filtered["audit_date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["audit_date"] <= pd.to_datetime(end_date)]
    if auditors:
        filtered = filtered[filtered["auditor"].isin(auditors)]
    if operators:
        filtered = filtered[filtered["operator"].isin(operators)]
    if routes:
        filtered = filtered[filtered["route"].isin(routes)]
    if scenarios:
        filtered = filtered[filtered["scenario_type"].isin(scenarios)]
    if statuses:
        filtered = filtered[filtered["audit_status"].isin(statuses)]
    return filtered.copy()


def build_summary(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty:
        return {
            "audits": 0,
            "pass_rate": 0.0,
            "review_rate": 0.0,
            "fail_rate": 0.0,
            "recollection_rate": 0.0,
            "metadata_issue_rate": 0.0,
        }

    return {
        "audits": int(len(df)),
        "pass_rate": float((df["audit_status"] == "Pass").mean() * 100),
        "review_rate": float((df["audit_status"] == "Needs Review").mean() * 100),
        "fail_rate": float((df["audit_status"] == "Fail").mean() * 100),
        "recollection_rate": float(df["recollection_required"].mean() * 100),
        "metadata_issue_rate": float((~df["metadata_complete"]).mean() * 100),
    }


def build_failure_summary(df: pd.DataFrame) -> pd.DataFrame:
    failed = df[df["failure_reason"] != "None"]
    if failed.empty:
        return pd.DataFrame(columns=["failure_reason", "count"])

    return (
        failed.groupby("failure_reason")
        .agg(count=("audit_id", "count"))
        .reset_index()
        .sort_values("count", ascending=False)
    )


def build_operator_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["operator", "audits", "pass_rate", "fails", "recollections"])

    return (
        df.groupby("operator")
        .agg(
            audits=("audit_id", "count"),
            pass_rate=("audit_status", lambda x: (x == "Pass").mean() * 100),
            fails=("audit_status", lambda x: (x == "Fail").sum()),
            recollections=("recollection_required", "sum"),
        )
        .reset_index()
        .sort_values(["pass_rate", "audits"], ascending=[False, False])
    )


def build_recommended_actions(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["No audit records match the current filters."]

    summary = build_summary(df)
    actions: List[str] = []
    if summary["fail_rate"] > 18:
        actions.append("Fail rate is elevated. Audit recent failure reasons and repeat operator coaching on collection standards.")
    if summary["metadata_issue_rate"] > 15:
        actions.append("Metadata issues are high. Review tagging, timestamps, and session-completion steps with operators.")
    if summary["recollection_rate"] > 20:
        actions.append("Recollection demand is elevated. Prioritize repeat runs for failed or low-value clips.")

    top_reason = build_failure_summary(df)
    if not top_reason.empty:
        actions.append(f"Most common failure reason: {top_reason.iloc[0]['failure_reason']}.")
    if not actions:
        actions.append("Audit performance is stable. Continue monitoring clip quality, metadata completeness, and scenario usefulness.")
    return actions


def run_tests() -> None:
    sample = generate_sample_data(rows=12, seed=1)
    assert len(sample) == 12
    assert list(sample.columns) == REQUIRED_COLUMNS

    cleaned = coerce_and_validate(sample)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["audit_date"])

    filtered = filter_data(cleaned, auditors=[cleaned["auditor"].iloc[0]])
    assert not filtered.empty

    bad = sample.copy()
    bad.loc[0, "audit_status"] = "Broken"
    try:
        coerce_and_validate(bad)
        raise AssertionError("Expected invalid audit_status to raise ValueError")
    except ValueError:
        pass


def main() -> None:
    run_tests()

    st.set_page_config(page_title="Clip Audit Workflow Simulator", layout="wide")
    st.title("Clip Audit Workflow Simulator")
    st.caption(
        "Supervisor workflow for reviewing self-driving clips, assigning audit outcomes, and exporting quality findings."
    )

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload clip audit CSV", type=["csv"])
        use_sample = st.checkbox("Use generated sample data", value=uploaded_file is None)

    try:
        if uploaded_file is not None and not use_sample:
            df = load_uploaded_data(uploaded_file)
            source_label = f"Uploaded file: {uploaded_file.name}"
        elif os.path.exists(DEFAULT_DATA_PATH) and not use_sample:
            df = load_data_from_path(DEFAULT_DATA_PATH)
            source_label = f"Local file: {DEFAULT_DATA_PATH}"
        else:
            df = coerce_and_validate(generate_sample_data())
            source_label = "Generated sample data"
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    st.info(f"Current data source: {source_label}")

    st.subheader("Audit a new clip")
    with st.form("clip_audit_form"):
        form_col1, form_col2, form_col3 = st.columns(3)
        with form_col1:
            auditor = st.selectbox("Auditor", sorted(df["auditor"].unique()))
            operator = st.selectbox("Operator", sorted(df["operator"].unique()))
            route = st.selectbox("Route", sorted(df["route"].unique()))
            scenario_type = st.selectbox("Scenario Type", sorted(df["scenario_type"].unique()))
        with form_col2:
            audit_date = st.date_input("Audit Date", value=df["audit_date"].max().date())
            clip_id = st.text_input("Clip ID", value=f"CLIP-{90000 + len(df)}")
            session_id = st.text_input("Session ID", value=f"SES-{7000 + len(df)}")
            video_quality = st.selectbox("Video Quality", ["Good", "Fair", "Poor"])
        with form_col3:
            metadata_complete = st.selectbox("Metadata Complete", [True, False])
            scenario_useful = st.selectbox("Scenario Useful", [True, False])
            duplicate_clip = st.selectbox("Duplicate Clip", [False, True])
            audit_status = st.selectbox("Audit Status", ["Pass", "Needs Review", "Fail"])

        failure_reason = st.selectbox(
            "Failure Reason",
            ["None", "Missing metadata", "Poor visibility", "Duplicate capture", "Insufficient scenario value", "Truncated clip", "Bad timestamp"],
        )
        review_notes = st.text_area("Review Notes", value="Describe why the clip passed, failed, or needs further review.")
        submitted = st.form_submit_button("Add audit record")

    if submitted:
        recollection_required = int(audit_status == "Fail" or (audit_status == "Needs Review" and not scenario_useful))
        new_row = pd.DataFrame(
            [
                {
                    "audit_id": f"AUD-{3000 + len(df)}",
                    "audit_date": pd.to_datetime(audit_date),
                    "auditor": auditor,
                    "operator": operator,
                    "route": route,
                    "scenario_type": scenario_type,
                    "clip_id": clip_id,
                    "session_id": session_id,
                    "video_quality": video_quality,
                    "metadata_complete": metadata_complete,
                    "scenario_useful": scenario_useful,
                    "duplicate_clip": duplicate_clip,
                    "audit_status": audit_status,
                    "recollection_required": recollection_required,
                    "failure_reason": failure_reason,
                    "review_notes": review_notes,
                }
            ]
        )
        df = pd.concat([df, new_row], ignore_index=True)
        st.success("Audit record added to the current session.")

    min_date = df["audit_date"].min().date()
    max_date = df["audit_date"].max().date()

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        auditor_filter = st.multiselect("Auditor", sorted(df["auditor"].unique()), default=list(sorted(df["auditor"].unique())))
        operator_filter = st.multiselect("Operator", sorted(df["operator"].unique()), default=list(sorted(df["operator"].unique())))
        route_filter = st.multiselect("Route", sorted(df["route"].unique()), default=list(sorted(df["route"].unique())))
        scenario_filter = st.multiselect("Scenario", sorted(df["scenario_type"].unique()), default=list(sorted(df["scenario_type"].unique())))
        status_filter = st.multiselect("Audit Status", sorted(df["audit_status"].unique()), default=list(sorted(df["audit_status"].unique())))

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    filtered = filter_data(
        df,
        start_date=start_date,
        end_date=end_date,
        auditors=auditor_filter,
        operators=operator_filter,
        routes=route_filter,
        scenarios=scenario_filter,
        statuses=status_filter,
    )

    if filtered.empty:
        st.warning("No clip audits match the current filters.")
        st.stop()

    summary = build_summary(filtered)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Audits", f"{summary['audits']}")
    m2.metric("Pass Rate", f"{summary['pass_rate']:.1f}%")
    m3.metric("Needs Review", f"{summary['review_rate']:.1f}%")
    m4.metric("Fail Rate", f"{summary['fail_rate']:.1f}%")
    m5.metric("Recollection Rate", f"{summary['recollection_rate']:.1f}%")
    m6.metric("Metadata Issues", f"{summary['metadata_issue_rate']:.1f}%")

    st.divider()

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            label="Download filtered audits CSV",
            data=to_csv_bytes(filtered.sort_values("audit_date", ascending=False)),
            file_name="filtered_clip_audits.csv",
            mime="text/csv",
        )
    with download_col2:
        st.download_button(
            label="Download sample clip_audits.csv",
            data=to_csv_bytes(generate_sample_data(rows=80, seed=99)),
            file_name="clip_audits.csv",
            mime="text/csv",
        )

    left, right = st.columns((1.15, 1))

    with left:
        daily = (
            filtered.assign(audit_date=filtered["audit_date"].dt.date)
            .groupby("audit_date")
            .agg(audits=("audit_id", "count"))
            .reset_index()
        )
        daily["audit_date"] = pd.to_datetime(daily["audit_date"])
        daily_chart = (
            alt.Chart(daily)
            .mark_line(point=True)
            .encode(
                x=alt.X("audit_date:T", title="Date"),
                y=alt.Y("audits:Q", title="Audits Completed"),
                tooltip=["audit_date:T", "audits:Q"],
            )
            .properties(title="Daily Audit Volume", height=320)
        )
        st.altair_chart(daily_chart, use_container_width=True)

    with right:
        status_counts = filtered["audit_status"].value_counts().reset_index()
        status_counts.columns = ["audit_status", "count"]
        status_chart = (
            alt.Chart(status_counts)
            .mark_arc(innerRadius=60)
            .encode(
                theta="count:Q",
                color="audit_status:N",
                tooltip=["audit_status:N", "count:Q"],
            )
            .properties(title="Audit Outcome Breakdown", height=320)
        )
        st.altair_chart(status_chart, use_container_width=True)

    left2, right2 = st.columns(2)

    with left2:
        failure_summary = build_failure_summary(filtered)
        failure_chart = (
            alt.Chart(failure_summary)
            .mark_bar()
            .encode(
                x=alt.X("count:Q", title="Count"),
                y=alt.Y("failure_reason:N", sort="-x", title="Failure Reason"),
                tooltip=["failure_reason:N", "count:Q"],
            )
            .properties(title="Top Failure Reasons", height=320)
        )
        st.altair_chart(failure_chart, use_container_width=True)

    with right2:
        operator_scorecard = build_operator_scorecard(filtered)
        operator_chart = (
            alt.Chart(operator_scorecard)
            .mark_bar()
            .encode(
                x=alt.X("operator:N", sort="-y", title="Operator"),
                y=alt.Y("pass_rate:Q", title="Pass Rate %"),
                tooltip=["operator", "audits", alt.Tooltip("pass_rate", format=".1f"), "fails", "recollections"],
            )
            .properties(title="Operator Clip Quality", height=320)
        )
        st.altair_chart(operator_chart, use_container_width=True)

    st.subheader("Audit Queue")
    priority_only = st.toggle("Show only failed or recollection-needed clips", value=True)
    review_df = filtered.copy()
    if priority_only:
        review_df = review_df[
            (review_df["audit_status"] == "Fail") | (review_df["recollection_required"] == 1)
        ]

    st.dataframe(
        review_df.sort_values("audit_date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Recommended actions")
    for action in build_recommended_actions(filtered):
        st.write(f"- {action}")

    st.caption("Tip: save your real dataset as data/clip_audits.csv or upload it from the sidebar.")


if __name__ == "__main__":
    main()
