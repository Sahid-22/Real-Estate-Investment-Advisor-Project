from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.append(str(SRC_DIR))

from predict import MODEL_BUNDLE_PATH, load_bundle, predict_investment  # noqa: E402
from preprocess import clean_data, feature_engineering, fit_market_profile, load_data, DATA_PATH  # noqa: E402


st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="RE",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

        :root {
            --bg-soft: #0a1012;
            --surface: rgba(18, 28, 31, 0.88);
            --surface-strong: rgba(23, 35, 39, 0.96);
            --stroke: rgba(170, 204, 198, 0.16);
            --ink: #eef6f3;
            --muted: #9fb3af;
            --accent: #22b89d;
            --accent-deep: #0e6f66;
            --gold: #d0a14a;
            --terracotta: #d27a56;
        }

        html, body, [class*="css"]  {
            font-family: 'Manrope', sans-serif;
            color: var(--ink);
        }

        [data-testid="stAppViewContainer"] {
            background:
                linear-gradient(90deg, rgba(165, 206, 196, 0.045) 1px, transparent 1px),
                linear-gradient(180deg, rgba(165, 206, 196, 0.035) 1px, transparent 1px),
                radial-gradient(circle at top left, rgba(34, 184, 157, 0.18), transparent 30%),
                radial-gradient(circle at top right, rgba(208, 161, 74, 0.11), transparent 24%),
                linear-gradient(180deg, #071012 0%, #0b1518 48%, #101719 100%);
            background-size: 28px 28px, 28px 28px, auto, auto, auto;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(13, 21, 24, 0.98), rgba(17, 28, 31, 0.98));
            border-right: 1px solid var(--stroke);
        }

        [data-testid="stHeader"] {
            background: rgba(7, 16, 18, 0.72);
            backdrop-filter: blur(10px);
        }

        .hero-card {
            background:
                linear-gradient(135deg, rgba(18, 60, 70, 0.98), rgba(11, 124, 105, 0.94)),
                url("https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=1600&q=80");
            background-blend-mode: multiply;
            background-size: cover;
            background-position: center;
            border-radius: 8px;
            padding: 1.45rem 1.55rem 1.25rem 1.55rem;
            color: white;
            box-shadow: 0 18px 40px rgba(16, 59, 71, 0.18);
            margin-bottom: 1rem;
            border: 1px solid rgba(255,255,255,0.16);
        }

        .hero-card h1 {
            font-family: 'DM Serif Display', serif;
            font-size: 2.15rem;
            line-height: 1.1;
            margin: 0 0 0.4rem 0;
            letter-spacing: 0;
        }

        .hero-card p {
            margin: 0;
            max-width: 62rem;
            color: rgba(255, 255, 255, 0.86);
            font-size: 0.98rem;
        }

        .mini-card {
            background: var(--surface);
            border: 1px solid var(--stroke);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            backdrop-filter: blur(10px);
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.28);
            min-height: 8rem;
        }

        .mini-card .label {
            font-size: 0.82rem;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .mini-card .value {
            font-size: 1.5rem;
            font-weight: 800;
            color: var(--ink);
            margin-top: 0.25rem;
        }

        .mini-card .sub {
            font-size: 0.88rem;
            color: var(--muted);
            margin-top: 0.28rem;
        }

        .result-banner {
            background: linear-gradient(135deg, rgba(23,35,39,0.96), rgba(14,33,35,0.96));
            border: 1px solid var(--stroke);
            border-radius: 8px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.32);
            margin-bottom: 0.8rem;
        }

        .result-banner .eyebrow {
            color: var(--muted);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .result-banner .title {
            font-family: 'DM Serif Display', serif;
            color: var(--accent);
            font-size: 2rem;
            margin: 0.18rem 0 0.35rem 0;
            letter-spacing: 0;
        }

        .result-banner .summary {
            color: var(--ink);
            font-size: 0.97rem;
        }

        div[data-testid="metric-container"] {
            background: var(--surface-strong);
            border: 1px solid var(--stroke);
            border-radius: 8px;
            padding: 1rem 1rem 0.9rem 1rem;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.24);
        }

        div[data-testid="metric-container"] label {
            color: var(--muted);
        }

        .stButton > button {
            border-radius: 8px;
            border: none;
            background: linear-gradient(135deg, var(--accent), var(--accent-deep));
            color: white;
            font-weight: 700;
            min-height: 2.9rem;
            box-shadow: 0 10px 22px rgba(16, 59, 71, 0.18);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: transparent;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            background: rgba(23,35,39,0.82);
            border: 1px solid var(--stroke);
            padding: 0.5rem 1rem;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(34, 184, 157, 0.18) !important;
            color: white !important;
            border-color: rgba(34, 184, 157, 0.55) !important;
        }

        .section-note {
            color: var(--muted);
            font-size: 0.92rem;
            margin-top: -0.25rem;
            margin-bottom: 0.9rem;
        }

        .signal-row {
            background: var(--surface-strong);
            border: 1px solid var(--stroke);
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.55rem;
        }

        .signal-title {
            font-weight: 700;
            color: var(--ink);
            font-size: 0.95rem;
        }

        .signal-sub {
            color: var(--muted);
            font-size: 0.86rem;
        }

        .status-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.85rem 0 1rem 0;
        }

        .status-chip {
            background: rgba(18,28,31,0.88);
            border: 1px solid var(--stroke);
            border-left: 4px solid var(--accent);
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            min-height: 4.35rem;
        }

        .status-chip b {
            display: block;
            font-size: 0.86rem;
            color: var(--ink);
            margin-bottom: 0.15rem;
        }

        .status-chip span {
            color: var(--muted);
            font-size: 0.82rem;
        }

        .stale-warning {
            border: 1px solid rgba(208, 161, 74, 0.36);
            border-left: 4px solid var(--gold);
            border-radius: 8px;
            background: rgba(42, 32, 16, 0.92);
            padding: 0.8rem 0.9rem;
            color: #f3deaf;
            margin-bottom: 0.75rem;
        }

        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            background-color: rgba(20, 31, 35, 0.96);
            border-color: var(--stroke);
            color: var(--ink);
        }

        [data-baseweb="select"] span,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {
            color: var(--ink) !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--stroke);
            border-radius: 8px;
            overflow: hidden;
        }

        @media (max-width: 900px) {
            .status-strip {
                grid-template-columns: 1fr;
            }

            .hero-card h1 {
                font-size: 1.75rem;
            }

            .mini-card {
                min-height: auto;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def bundle_version() -> float:
    return MODEL_BUNDLE_PATH.stat().st_mtime if MODEL_BUNDLE_PATH.exists() else 0.0


@st.cache_resource(show_spinner=False)
def load_bundle_cached(version: float) -> dict | None:
    if not MODEL_BUNDLE_PATH.exists():
        return None
    return load_bundle(MODEL_BUNDLE_PATH)


@st.cache_data(show_spinner=False)
def load_market_data(profile_data: dict | None, version: float) -> pd.DataFrame:
    raw = load_data(DATA_PATH)
    cleaned = clean_data(raw)
    seeded = feature_engineering(cleaned, create_targets=False)
    profile = profile_data or fit_market_profile(seeded).to_dict()
    return feature_engineering(cleaned, market_profile=profile, create_targets=True)


def input_signature(input_data: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in input_data.items()))


def format_lakhs(value: float) -> str:
    return f"Rs. {value:,.2f} L"


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>Real Estate Investment Advisor</h1>
            <p>
                Evaluate Indian housing listings with aligned model predictions, rule-based investment gating,
                five-year price forecasting, and market benchmark context in one analyst-friendly view.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_market_pulse(data: pd.DataFrame) -> None:
    median_price = data["price_in_lakhs"].median()
    median_roi = data["expected_roi_5y_pct"].median()
    good_rate = data["good_investment"].mean() * 100
    best_state = (
        data.groupby("state")["good_investment"].mean().sort_values(ascending=False).index[0]
    )

    values = [
        ("Median Ticket Size", format_lakhs(median_price), "Across the full market sample"),
        ("Median 5Y ROI", f"{median_roi:.1f}%", "Derived from the engineered growth model"),
        ("Pass Rate", f"{good_rate:.1f}%", "Listings that clear the investment rules"),
        ("Top State", best_state, "Highest rule-based investment share"),
    ]

    cols = st.columns(4)
    for col, (label, value, sub) in zip(cols, values):
        col.markdown(
            f"""
            <div class="mini-card">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
                <div class="sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_pipeline_status(bundle: dict | None) -> None:
    if not bundle:
        return

    summary = bundle.get("training_summary", {})
    policy = bundle.get("feature_policy", {})
    dropped = policy.get("dropped_high_cardinality_columns", [])
    redundant = policy.get("dropped_redundant_columns", [])
    fit_scope = summary.get("profile_fit_scope", "training_split_only")

    st.markdown(
        f"""
        <div class="status-strip">
            <div class="status-chip">
                <b>Profile Fit</b>
                <span>{fit_scope.replace("_", " ").title()}</span>
            </div>
            <div class="status-chip">
                <b>Feature Contract</b>
                <span>{len(bundle.get("feature_columns", []))} features, aligned at train and inference time</span>
            </div>
            <div class="status-chip">
                <b>Dropped Columns</b>
                <span>{", ".join(dropped + redundant)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def property_input_panel(data: pd.DataFrame) -> dict:
    st.sidebar.title("Property Inputs")
    st.sidebar.caption("Adjust the property profile and run the advisor.")

    state_options = sorted(data["state"].dropna().unique().tolist())
    default_state = "Maharashtra" if "Maharashtra" in state_options else state_options[0]
    state = st.sidebar.selectbox("State", state_options, index=state_options.index(default_state))

    city_options = sorted(data.loc[data["state"] == state, "city"].dropna().unique().tolist())
    default_city = city_options[0]
    city = st.sidebar.selectbox("City", city_options, index=city_options.index(default_city))

    st.sidebar.markdown("### Asset Profile")
    property_type = st.sidebar.selectbox("Property type", sorted(data["property_type"].dropna().unique().tolist()))
    bhk = st.sidebar.select_slider("BHK", options=sorted(data["bhk"].dropna().unique().astype(int).tolist()), value=3)
    furnished = st.sidebar.selectbox("Furnishing", sorted(data["furnished_status"].dropna().unique().tolist()))
    facing = st.sidebar.selectbox("Facing", sorted(data["facing"].dropna().unique().tolist()))

    st.sidebar.markdown("### Pricing and Building")
    size = st.sidebar.number_input("Size in SqFt", min_value=300, max_value=8000, value=1500, step=50)
    city_price_default = float(data.loc[data["city"] == city, "price_in_lakhs"].median())
    price = st.sidebar.number_input(
        "Current price in lakhs",
        min_value=5.0,
        max_value=1500.0,
        value=round(city_price_default, 2),
        step=5.0,
    )

    reference_year = int((data["age_of_property"] + data["year_built"]).median())
    year_built = st.sidebar.number_input(
        "Year built",
        min_value=1980,
        max_value=reference_year,
        value=min(reference_year - 8, reference_year),
        step=1,
    )
    total_floors = st.sidebar.number_input("Total floors", min_value=1, max_value=60, value=18, step=1)
    floor_no = st.sidebar.number_input("Floor number", min_value=0, max_value=int(total_floors), value=min(8, int(total_floors)), step=1)

    st.sidebar.markdown("### Access and Quality")
    school_col, hospital_col = st.sidebar.columns(2)
    nearby_schools = school_col.slider("Schools", 1, 10, 7)
    nearby_hospitals = hospital_col.slider("Hospitals", 1, 10, 6)

    transport = st.sidebar.segmented_control("Transport access", ["Low", "Medium", "High"], default="High")
    parking = st.sidebar.segmented_control("Parking", ["Yes", "No"], default="Yes")
    security = st.sidebar.segmented_control("Security", ["Yes", "No"], default="Yes")
    owner_type = st.sidebar.selectbox("Owner type", sorted(data["owner_type"].dropna().unique().tolist()))
    availability = st.sidebar.selectbox("Availability", sorted(data["availability_status"].dropna().unique().tolist()))
    amenities = st.sidebar.multiselect(
        "Amenities",
        ["Gym", "Pool", "Clubhouse", "Garden", "Playground"],
        default=["Gym", "Clubhouse", "Garden"],
    )

    return {
        "state": state,
        "city": city,
        "property_type": property_type,
        "bhk": bhk,
        "size_in_sqft": size,
        "price_in_lakhs": price,
        "price_per_sqft": price / max(size, 1),
        "year_built": year_built,
        "furnished_status": furnished,
        "floor_no": floor_no,
        "total_floors": total_floors,
        "age_of_property": reference_year - year_built,
        "nearby_schools": nearby_schools,
        "nearby_hospitals": nearby_hospitals,
        "public_transport_accessibility": transport,
        "parking_space": parking,
        "security": security,
        "amenities": ", ".join(amenities),
        "facing": facing,
        "owner_type": owner_type,
        "availability_status": availability,
    }


def render_result_summary(result: dict) -> None:
    st.markdown(
        f"""
        <div class="result-banner">
            <div class="eyebrow">Investment Verdict</div>
            <div class="title">{result['signal_tier']}</div>
            <div class="summary">{result['recommendation']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Signal", result["label"], f"{result['confidence_pct']:.1f}% confidence")
    metric_cols[1].metric("5-Year Value", format_lakhs(result["estimated_5yr_price_lakhs"]))
    metric_cols[2].metric("Expected Profit", format_lakhs(result["estimated_profit_lakhs"]))
    metric_cols[3].metric("Projected ROI", f"{result['estimated_roi_5y_pct']:.1f}%")

    secondary_cols = st.columns(4)
    secondary_cols[0].metric("Investment Score", f"{result['investment_score']:.1f}/100")
    secondary_cols[1].metric("Appreciation", f"{result['expected_appreciation_rate_pct']:.1f}% p.a.")
    secondary_cols[2].metric("Model / Rules", "Aligned" if result["agreement"] else "Mixed", result["business_rule_label"])
    secondary_cols[3].metric("Risk Score", f"{result['risk_score']:.2f}", "Lower is better")


def render_signal_block(title: str, score: float, helper: str, inverse: bool = False) -> None:
    display = max(0.0, min(score, 1.0))
    if inverse:
        display = 1 - display
    st.markdown(
        f"""
        <div class="signal-row">
            <div class="signal-title">{title}</div>
            <div class="signal-sub">{helper}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(display)


def render_advisor_tab(data: pd.DataFrame, bundle: dict | None) -> None:
    if not bundle:
        st.warning("Model artifacts are missing. Run `python src/train.py` from the project root, then refresh this page.")

    user_input = property_input_panel(data)
    current_signature = input_signature(user_input)
    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.subheader("Deal Review")
        st.markdown(
            '<div class="section-note">The advisor combines model probability with a stricter investment rule engine.</div>',
            unsafe_allow_html=True,
        )
        if st.button("Run Investment Analysis", type="primary", use_container_width=True, disabled=not bundle):
            st.session_state["last_prediction"] = predict_investment(user_input, bundle=bundle)
            st.session_state["last_input"] = user_input
            st.session_state["last_input_signature"] = current_signature

        result = st.session_state.get("last_prediction")
        result_is_current = st.session_state.get("last_input_signature") == current_signature
        if result:
            if not result_is_current:
                st.markdown(
                    """
                    <div class="stale-warning">
                        Inputs have changed since the last analysis. Run the advisor again to refresh the verdict.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            render_result_summary(result)

            signal_left, signal_right = st.columns(2)
            with signal_left:
                st.subheader("Business Signals")
                render_signal_block("Livability", result["livability_score"], "Transport, schools, hospitals, amenities, and security.")
                render_signal_block("Liquidity", result["liquidity_score"], "Ease of resale based on availability, owner profile, and furnishing.")
                render_signal_block(
                    "Pricing Edge",
                    (result["market_position_score"] + 1.25) / 2.5,
                    "Positive values mean the listing is cheaper than its city and state benchmarks.",
                )
            with signal_right:
                st.subheader("Risk View")
                render_signal_block("Risk Control", result["risk_score"], "Age, safety, parking, and market overpricing drag this score.", inverse=True)
                render_signal_block(
                    "City Discount",
                    min(max((result["city_price_discount_pct"] + 25) / 50, 0), 1),
                    "Measures price advantage versus the selected city.",
                )
                render_signal_block(
                    "State Discount",
                    min(max((result["state_price_discount_pct"] + 25) / 50, 0), 1),
                    "Measures price advantage versus the broader state market.",
                )

            st.subheader("Top Model Drivers")
            driver_df = pd.DataFrame(result["top_drivers"])
            if not driver_df.empty:
                st.bar_chart(driver_df.set_index("feature")[["importance_mean"]].sort_values("importance_mean"))

        else:
            st.info("Set the property details in the sidebar and run the advisor to generate a decision summary.")

    with right:
        st.subheader("Selected Listing")
        st.dataframe(
            pd.DataFrame([user_input]).T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

        result = st.session_state.get("last_prediction")
        if result:
            st.subheader("Benchmark Comparison")
            comparison = pd.DataFrame(
                [
                    {"Metric": "Current price per SqFt", "Value": f"{result['current_price_per_sqft']:.3f}"},
                    {"Metric": "City benchmark per SqFt", "Value": f"{result['city_benchmark_price_per_sqft']:.3f}"},
                    {"Metric": "State benchmark per SqFt", "Value": f"{result['state_benchmark_price_per_sqft']:.3f}"},
                    {"Metric": "City discount", "Value": f"{result['city_price_discount_pct']:.1f}%"},
                    {"Metric": "State discount", "Value": f"{result['state_price_discount_pct']:.1f}%"},
                ]
            )
            st.dataframe(comparison, use_container_width=True, hide_index=True)

            st.subheader("Decision Notes")
            st.write(result["signal_reason"])
            st.caption(
                "The model probability estimates how likely the property is to be a good investment. "
                "The rule engine applies pricing, livability, liquidity, and risk thresholds."
            )


def render_market_tab(data: pd.DataFrame) -> None:
    st.subheader("Market Benchmarks")
    st.markdown(
        '<div class="section-note">These views help position a listing against broader pricing and investment patterns.</div>',
        unsafe_allow_html=True,
    )

    filter_left, filter_right = st.columns([1, 1])
    state_filter = filter_left.selectbox("Focus state", ["All States"] + sorted(data["state"].dropna().unique().tolist()))
    property_filter = filter_right.selectbox(
        "Property type",
        ["All Types"] + sorted(data["property_type"].dropna().unique().tolist()),
    )
    filtered = data.copy()
    if state_filter != "All States":
        filtered = filtered.loc[filtered["state"] == state_filter]
    if property_filter != "All Types":
        filtered = filtered.loc[filtered["property_type"] == property_filter]

    city_price = (
        filtered.groupby("city")["price_in_lakhs"].mean().sort_values(ascending=False).head(12).rename("Average price in lakhs")
    )
    state_investment = (
        filtered.groupby("state")["good_investment"].mean().sort_values(ascending=False).head(12).mul(100).rename("Good investment rate (%)")
    )
    roi_by_type = (
        filtered.groupby("property_type")["expected_roi_5y_pct"].median().sort_values(ascending=False).rename("Median 5Y ROI (%)")
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("#### Top City Price Bands")
        st.bar_chart(city_price)
        st.markdown("#### ROI by Property Type")
        st.bar_chart(roi_by_type)

    with chart_right:
        st.markdown("#### State Investment Pass Rate")
        st.bar_chart(state_investment)
        property_summary = (
            filtered.groupby("property_type")
            .agg(
                listings=("property_type", "count"),
                median_price_lakhs=("price_in_lakhs", "median"),
                median_roi_5y_pct=("expected_roi_5y_pct", "median"),
                good_investment_rate=("good_investment", "mean"),
            )
            .sort_values("median_roi_5y_pct", ascending=False)
        )
        property_summary["good_investment_rate"] = property_summary["good_investment_rate"] * 100
        st.markdown("#### Property Type Table")
        st.dataframe(property_summary, use_container_width=True)


def render_model_tab(bundle: dict | None, result: dict | None) -> None:
    st.subheader("Model Monitor")
    if not bundle:
        st.info("Train the models to populate the monitor.")
        return

    metrics = bundle.get("metrics", {})
    if metrics:
        cols = st.columns(4)
        cols[0].metric("Classifier F1", f"{metrics.get('classification_f1', 0):.3f}")
        cols[1].metric("ROC AUC", f"{metrics.get('classification_roc_auc', 0):.3f}")
        cols[2].metric("MAE", f"{metrics.get('regression_mae_lakhs', 0):.2f} L")
        cols[3].metric("R2", f"{metrics.get('regression_r2', 0):.3f}")

    st.markdown("#### Feature Policy")
    feature_policy = bundle.get("feature_policy", {})
    policy_table = pd.DataFrame(
        {
            "Dropped high-cardinality": [", ".join(feature_policy.get("dropped_high_cardinality_columns", []))],
            "Dropped redundant": [", ".join(feature_policy.get("dropped_redundant_columns", []))],
            "Model feature count": [len(bundle.get("feature_columns", []))],
        }
    )
    st.dataframe(policy_table, use_container_width=True, hide_index=True)

    st.markdown("#### Training Summary")
    summary_payload = {
        key: value
        for key, value in bundle.get("training_summary", {}).items()
        if key not in {"features"}
    }
    training_summary = pd.DataFrame([summary_payload]).T.rename(columns={0: "Value"})
    st.dataframe(training_summary, use_container_width=True)

    importance = bundle.get("feature_importance", {}).get("classifier", [])
    if importance:
        st.markdown("#### Classifier Drivers")
        importance_df = pd.DataFrame(importance).set_index("feature")[["importance_mean"]].sort_values("importance_mean")
        st.bar_chart(importance_df)

    if result:
        st.markdown("#### Latest Prediction Snapshot")
        st.dataframe(pd.DataFrame([result["engineered_signals"]]), use_container_width=True)


def main() -> None:
    inject_styles()
    version = bundle_version()
    bundle = load_bundle_cached(version)
    profile_data = bundle.get("market_profile") if bundle else None
    data = load_market_data(profile_data, version)

    render_hero()
    render_market_pulse(data)
    render_pipeline_status(bundle)
    st.write("")

    tab_advisor, tab_market, tab_model = st.tabs(["Advisor", "Market Benchmarks", "Model Monitor"])

    with tab_advisor:
        render_advisor_tab(data, bundle)

    with tab_market:
        render_market_tab(data)

    with tab_model:
        render_model_tab(bundle, st.session_state.get("last_prediction"))


if __name__ == "__main__":
    main()
