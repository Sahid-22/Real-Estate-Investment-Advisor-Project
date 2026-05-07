"""Data preparation and business logic for the Real Estate Investment Advisor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "india_housing_prices.csv"

RAW_NUMERIC_COLUMNS = [
    "bhk",
    "size_in_sqft",
    "price_in_lakhs",
    "price_per_sqft",
    "year_built",
    "floor_no",
    "total_floors",
    "age_of_property",
    "nearby_schools",
    "nearby_hospitals",
]

RAW_CATEGORICAL_COLUMNS = [
    "state",
    "city",
    "property_type",
    "furnished_status",
    "public_transport_accessibility",
    "parking_space",
    "security",
    "facing",
    "owner_type",
    "availability_status",
]

HIGH_CARDINALITY_DROP_COLUMNS = ["id", "locality", "amenities"]
REDUNDANT_MODEL_COLUMNS = ["price_per_sqft", "year_built", "floor_no"]

MODEL_FEATURE_COLUMNS = [
    "state",
    "city",
    "property_type",
    "furnished_status",
    "public_transport_accessibility",
    "parking_space",
    "security",
    "facing",
    "owner_type",
    "availability_status",
    "bhk",
    "size_in_sqft",
    "price_in_lakhs",
    "age_of_property",
    "total_floors",
    "nearby_schools",
    "nearby_hospitals",
    "price_per_sqft_calc",
    "amenity_count",
    "has_gym",
    "has_pool",
    "has_clubhouse",
    "has_garden",
    "has_playground",
    "transport_score",
    "parking_score",
    "security_score",
    "furnishing_score",
    "availability_score",
    "owner_reliability_score",
    "floor_ratio",
    "livability_score",
    "newness_score",
    "liquidity_score",
    "market_position_score",
    "city_price_discount",
    "state_price_discount",
    "risk_score",
]

BUSINESS_SIGNAL_COLUMNS = [
    "price_per_sqft_calc",
    "expected_appreciation_rate",
    "expected_roi_5y_pct",
    "projected_5yr_price_lakhs",
    "investment_score",
    "livability_score",
    "liquidity_score",
    "market_position_score",
    "city_price_discount",
    "state_price_discount",
    "risk_score",
]

TARGET_COLUMNS = [
    "good_investment",
    "projected_5yr_price_lakhs",
    "expected_appreciation_rate",
    "expected_roi_5y_pct",
    "investment_score",
]


@dataclass(frozen=True)
class MarketProfile:
    """Training-time benchmarks reused during inference."""

    global_price_per_sqft: float
    city_price_per_sqft: dict[str, float]
    state_price_per_sqft: dict[str, float]
    investment_threshold: float
    roi_threshold_pct: float
    livability_threshold: float
    liquidity_threshold: float
    market_position_threshold: float
    risk_threshold: float
    reference_year: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_price_per_sqft": self.global_price_per_sqft,
            "city_price_per_sqft": self.city_price_per_sqft,
            "state_price_per_sqft": self.state_price_per_sqft,
            "investment_threshold": self.investment_threshold,
            "roi_threshold_pct": self.roi_threshold_pct,
            "livability_threshold": self.livability_threshold,
            "liquidity_threshold": self.liquidity_threshold,
            "market_position_threshold": self.market_position_threshold,
            "risk_threshold": self.risk_threshold,
            "reference_year": self.reference_year,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "MarketProfile | None":
        if not data:
            return None
        return cls(
            global_price_per_sqft=float(data["global_price_per_sqft"]),
            city_price_per_sqft={str(k): float(v) for k, v in data["city_price_per_sqft"].items()},
            state_price_per_sqft={str(k): float(v) for k, v in data["state_price_per_sqft"].items()},
            investment_threshold=float(data["investment_threshold"]),
            roi_threshold_pct=float(data["roi_threshold_pct"]),
            livability_threshold=float(data["livability_threshold"]),
            liquidity_threshold=float(data["liquidity_threshold"]),
            market_position_threshold=float(data["market_position_threshold"]),
            risk_threshold=float(data["risk_threshold"]),
            reference_year=int(data["reference_year"]),
        )


def snake_case(value: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    value = re.sub(r"[^0-9a-zA-Z]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_").lower()
    return value.replace("sq_ft", "sqft")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [snake_case(column) for column in result.columns]
    return result


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return normalize_columns(pd.read_csv(path))


def infer_reference_year(df: pd.DataFrame) -> int:
    if {"year_built", "age_of_property"}.issubset(df.columns):
        values = (
            pd.to_numeric(df["year_built"], errors="coerce")
            + pd.to_numeric(df["age_of_property"], errors="coerce")
        ).dropna()
        if not values.empty:
            return int(round(values.median()))
    return int(pd.Timestamp.today().year)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw columns, repair types, and preserve useful source fields."""

    result = normalize_columns(df).drop_duplicates().copy()

    for column in RAW_NUMERIC_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    for column in RAW_CATEGORICAL_COLUMNS + ["locality", "amenities"]:
        if column in result.columns:
            result[column] = (
                result[column]
                .astype("string")
                .fillna("Unknown")
                .str.strip()
                .replace("", "Unknown")
            )

    for column in RAW_NUMERIC_COLUMNS:
        if column in result.columns:
            median = result[column].median() if result[column].notna().any() else np.nan
            result[column] = result[column].fillna(0 if pd.isna(median) else median)

    if "size_in_sqft" in result.columns:
        result["size_in_sqft"] = result["size_in_sqft"].clip(lower=1)
    if "price_in_lakhs" in result.columns:
        result["price_in_lakhs"] = result["price_in_lakhs"].clip(lower=0.1)
    if "total_floors" in result.columns:
        result["total_floors"] = result["total_floors"].clip(lower=1)
    if "floor_no" in result.columns and "total_floors" in result.columns:
        result["floor_no"] = result["floor_no"].clip(lower=0, upper=result["total_floors"])

    return result


def _score_from_mapping(series: pd.Series, mapping: dict[str, float], default: float = 0.0) -> pd.Series:
    return series.astype(str).str.lower().map(mapping).fillna(default).astype(float)


def _amenity_features(df: pd.DataFrame) -> pd.DataFrame:
    amenities = df.get("amenities", pd.Series("Unknown", index=df.index)).astype(str).str.lower()
    features = pd.DataFrame(index=df.index)
    keywords = {
        "has_gym": "gym",
        "has_pool": "pool",
        "has_clubhouse": "clubhouse",
        "has_garden": "garden",
        "has_playground": "playground",
    }
    for column, keyword in keywords.items():
        features[column] = amenities.str.contains(keyword, regex=False).astype(int)
    features["amenity_count"] = features[list(keywords)].sum(axis=1)
    return features


def fit_market_profile(df: pd.DataFrame) -> MarketProfile:
    """Compute market benchmarks and label thresholds from engineered training data."""

    frame = df.copy()
    if "price_per_sqft_calc" not in frame.columns:
        frame["price_per_sqft_calc"] = frame["price_in_lakhs"] / frame["size_in_sqft"]

    global_median = float(frame["price_per_sqft_calc"].median())
    city_medians = frame.groupby("city")["price_per_sqft_calc"].median().to_dict()
    state_medians = frame.groupby("state")["price_per_sqft_calc"].median().to_dict()

    investment_threshold = float(frame["investment_score"].quantile(0.58))
    roi_threshold_pct = float(frame["expected_roi_5y_pct"].quantile(0.55))
    livability_threshold = float(frame["livability_score"].quantile(0.45))
    liquidity_threshold = float(frame["liquidity_score"].quantile(0.45))
    market_position_threshold = float(max(frame["market_position_score"].quantile(0.50), -0.02))
    risk_threshold = float(frame["risk_score"].quantile(0.55))

    return MarketProfile(
        global_price_per_sqft=global_median,
        city_price_per_sqft={str(k): float(v) for k, v in city_medians.items()},
        state_price_per_sqft={str(k): float(v) for k, v in state_medians.items()},
        investment_threshold=investment_threshold,
        roi_threshold_pct=roi_threshold_pct,
        livability_threshold=livability_threshold,
        liquidity_threshold=liquidity_threshold,
        market_position_threshold=market_position_threshold,
        risk_threshold=risk_threshold,
        reference_year=infer_reference_year(frame),
    )


def _benchmark_only_profile(df: pd.DataFrame) -> MarketProfile:
    frame = df.copy()
    if "price_per_sqft_calc" not in frame.columns:
        frame["price_per_sqft_calc"] = frame["price_in_lakhs"] / frame["size_in_sqft"]

    defaults = _default_market_profile(infer_reference_year(frame))
    global_median = float(frame["price_per_sqft_calc"].median())
    city_medians = frame.groupby("city")["price_per_sqft_calc"].median().to_dict()
    state_medians = frame.groupby("state")["price_per_sqft_calc"].median().to_dict()

    return MarketProfile(
        global_price_per_sqft=global_median,
        city_price_per_sqft={str(k): float(v) for k, v in city_medians.items()},
        state_price_per_sqft={str(k): float(v) for k, v in state_medians.items()},
        investment_threshold=defaults.investment_threshold,
        roi_threshold_pct=defaults.roi_threshold_pct,
        livability_threshold=defaults.livability_threshold,
        liquidity_threshold=defaults.liquidity_threshold,
        market_position_threshold=defaults.market_position_threshold,
        risk_threshold=defaults.risk_threshold,
        reference_year=defaults.reference_year,
    )


def apply_market_profile(df: pd.DataFrame, market_profile: MarketProfile | None = None) -> pd.DataFrame:
    result = df.copy()
    profile = market_profile or _benchmark_only_profile(result)
    global_median = max(profile.global_price_per_sqft, 1e-9)

    city_reference = result["city"].map(profile.city_price_per_sqft).fillna(global_median)
    state_reference = result["state"].map(profile.state_price_per_sqft).fillna(global_median)

    own_price = result["price_per_sqft_calc"].replace(0, np.nan).fillna(global_median)
    result["city_price_discount"] = ((city_reference - own_price) / city_reference).clip(-1.25, 1.25)
    result["state_price_discount"] = ((state_reference - own_price) / state_reference).clip(-1.25, 1.25)
    result["market_position_score"] = (
        0.70 * result["city_price_discount"] + 0.30 * result["state_price_discount"]
    ).clip(-1.25, 1.25)
    result["city_benchmark_price_per_sqft"] = city_reference
    result["state_benchmark_price_per_sqft"] = state_reference
    return result


def _default_market_profile(reference_year: int) -> MarketProfile:
    return MarketProfile(
        global_price_per_sqft=0.1,
        city_price_per_sqft={},
        state_price_per_sqft={},
        investment_threshold=60.0,
        roi_threshold_pct=28.0,
        livability_threshold=0.55,
        liquidity_threshold=0.52,
        market_position_threshold=0.0,
        risk_threshold=0.42,
        reference_year=reference_year,
    )


def apply_investment_rules(df: pd.DataFrame, market_profile: MarketProfile | None) -> pd.Series:
    profile = market_profile or _default_market_profile(infer_reference_year(df))
    return (
        (df["investment_score"] >= profile.investment_threshold)
        & (df["expected_roi_5y_pct"] >= profile.roi_threshold_pct)
        & (df["livability_score"] >= profile.livability_threshold)
        & (df["liquidity_score"] >= profile.liquidity_threshold)
        & (df["market_position_score"] >= profile.market_position_threshold)
        & (df["risk_score"] <= profile.risk_threshold)
    ).astype(int)


def feature_engineering(
    df: pd.DataFrame,
    market_profile: MarketProfile | dict[str, Any] | None = None,
    create_targets: bool = True,
) -> pd.DataFrame:
    """Create modeling features and business diagnostics from cleaned listings."""

    raw = normalize_columns(df)
    profile = (
        MarketProfile.from_dict(market_profile) if isinstance(market_profile, dict) else market_profile
    )
    reference_year = profile.reference_year if profile else infer_reference_year(raw)

    result = clean_data(raw)
    result = pd.concat([result, _amenity_features(result)], axis=1)

    calculated_age = reference_year - result["year_built"]
    result["age_of_property"] = result["age_of_property"].where(result["age_of_property"] > 0, calculated_age)
    result["age_of_property"] = result["age_of_property"].clip(lower=0)

    result["price_per_sqft_calc"] = (result["price_in_lakhs"] / result["size_in_sqft"]).replace(
        [np.inf, -np.inf],
        np.nan,
    )
    result["price_per_sqft_calc"] = result["price_per_sqft_calc"].fillna(result["price_per_sqft_calc"].median())

    if "price_per_sqft" not in result.columns:
        result["price_per_sqft"] = result["price_per_sqft_calc"]
    else:
        result["price_per_sqft"] = result["price_per_sqft"].fillna(result["price_per_sqft_calc"])
        result["price_per_sqft"] = result["price_per_sqft"].where(
            result["price_per_sqft"] > 0,
            result["price_per_sqft_calc"],
        )

    result["transport_score"] = _score_from_mapping(
        result["public_transport_accessibility"],
        {"low": 1.0, "medium": 2.0, "high": 3.0},
        default=1.5,
    )
    result["parking_score"] = _score_from_mapping(result["parking_space"], {"yes": 1.0, "no": 0.0})
    result["security_score"] = _score_from_mapping(result["security"], {"yes": 1.0, "no": 0.0})
    result["furnishing_score"] = _score_from_mapping(
        result["furnished_status"],
        {"unfurnished": 0.0, "semi-furnished": 0.55, "furnished": 1.0, "fully furnished": 1.0},
        default=0.35,
    )
    result["availability_score"] = _score_from_mapping(
        result["availability_status"],
        {"ready_to_move": 1.0, "under_construction": 0.55},
        default=0.75,
    )
    result["owner_reliability_score"] = _score_from_mapping(
        result["owner_type"],
        {"owner": 1.0, "builder": 0.82, "broker": 0.58},
        default=0.72,
    )
    result["floor_ratio"] = ((result["floor_no"] + 1) / (result["total_floors"] + 1)).clip(0, 1)

    school_score = (result["nearby_schools"] / 10).clip(0, 1)
    hospital_score = (result["nearby_hospitals"] / 10).clip(0, 1)
    amenity_score = (result["amenity_count"] / 5).clip(0, 1)
    transport_norm = (result["transport_score"] / 3).clip(0, 1)

    result["livability_score"] = (
        0.26 * transport_norm
        + 0.20 * school_score
        + 0.18 * hospital_score
        + 0.16 * amenity_score
        + 0.10 * result["security_score"]
        + 0.10 * result["parking_score"]
    ).clip(0, 1)
    result["newness_score"] = (1 - (result["age_of_property"] / 40)).clip(0, 1)
    result["liquidity_score"] = (
        0.40 * result["availability_score"]
        + 0.25 * result["owner_reliability_score"]
        + 0.20 * result["furnishing_score"]
        + 0.15 * transport_norm
    ).clip(0, 1)

    result = apply_market_profile(result, profile)

    affordability_score = ((result["city_price_discount"] + 0.30) / 0.60).clip(0, 1)
    state_affordability_score = ((result["state_price_discount"] + 0.25) / 0.50).clip(0, 1)
    market_position_norm = ((result["market_position_score"] + 0.25) / 0.50).clip(0, 1)

    property_type_bonus = _score_from_mapping(
        result["property_type"],
        {"villa": 0.006, "apartment": 0.004, "independent house": 0.005},
        default=0.004,
    )
    appreciation_rate = (
        0.030
        + 0.016 * result["livability_score"]
        + 0.015 * result["liquidity_score"]
        + 0.013 * market_position_norm
        + 0.010 * result["newness_score"]
        + 0.007 * amenity_score
        + property_type_bonus
    ).clip(0.025, 0.115)

    result["expected_appreciation_rate"] = appreciation_rate
    result["projected_5yr_price_lakhs"] = result["price_in_lakhs"] * np.power(1 + appreciation_rate, 5)
    result["expected_roi_5y_pct"] = (
        (result["projected_5yr_price_lakhs"] / result["price_in_lakhs"]) - 1
    ) * 100

    result["risk_score"] = (
        0.34 * (1 - result["newness_score"])
        + 0.22 * (1 - result["security_score"])
        + 0.16 * (1 - result["parking_score"])
        + 0.16 * (1 - result["availability_score"])
        + 0.12 * (1 - market_position_norm)
    ).clip(0, 1)

    result["investment_score"] = (
        100
        * (
            0.24 * affordability_score
            + 0.16 * state_affordability_score
            + 0.20 * result["livability_score"]
            + 0.15 * result["liquidity_score"]
            + 0.15 * result["newness_score"]
            + 0.10 * (1 - result["risk_score"])
        )
    ).clip(0, 100)

    if create_targets:
        result["good_investment"] = apply_investment_rules(result, profile)

    return result


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the explicit model feature list after dropping noisy columns."""

    return [column for column in MODEL_FEATURE_COLUMNS if column in df.columns]


def get_feature_policy() -> dict[str, list[str]]:
    return {
        "dropped_high_cardinality_columns": HIGH_CARDINALITY_DROP_COLUMNS,
        "dropped_redundant_columns": REDUNDANT_MODEL_COLUMNS,
        "kept_model_features": MODEL_FEATURE_COLUMNS,
    }


def align_feature_frame(engineered: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    aligned = engineered.copy()
    for column in feature_columns:
        if column not in aligned.columns:
            aligned[column] = 0
    return aligned[feature_columns]


def build_training_frame(
    path: str | Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], MarketProfile]:
    raw = load_data(path)
    cleaned = clean_data(raw)
    seeded = feature_engineering(cleaned, create_targets=False)
    profile = fit_market_profile(seeded)
    engineered = feature_engineering(cleaned, market_profile=profile, create_targets=True)

    feature_columns = get_feature_columns(engineered)
    X = engineered[feature_columns].copy()
    y_class = engineered["good_investment"].astype(int)
    y_reg = engineered["projected_5yr_price_lakhs"].astype(float)
    return X, y_class, y_reg, feature_columns, profile


def fit_market_profile_from_raw(df: pd.DataFrame) -> MarketProfile:
    cleaned = clean_data(df)
    seeded = feature_engineering(cleaned, create_targets=False)
    return fit_market_profile(seeded)


def build_model_frame(
    df: pd.DataFrame,
    market_profile: MarketProfile | dict[str, Any],
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, list[str]]:
    """Build an aligned supervised frame from raw rows using a fitted profile."""

    engineered = feature_engineering(df, market_profile=market_profile, create_targets=True)
    resolved_features = feature_columns or get_feature_columns(engineered)
    X = align_feature_frame(engineered, resolved_features)
    y_class = engineered["good_investment"].astype(int)
    y_reg = engineered["projected_5yr_price_lakhs"].astype(float)
    return X, y_class, y_reg, engineered, resolved_features


def prepare_inference_context(
    input_data: dict[str, Any] | pd.DataFrame,
    feature_columns: list[str],
    market_profile: dict[str, Any] | MarketProfile | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(input_data, pd.DataFrame):
        raw = input_data.copy()
    else:
        raw = pd.DataFrame([input_data])

    raw = normalize_columns(raw)
    profile = MarketProfile.from_dict(market_profile) if isinstance(market_profile, dict) else market_profile
    reference_year = profile.reference_year if profile else infer_reference_year(raw)

    defaults: dict[str, Any] = {
        "state": "Unknown",
        "city": "Unknown",
        "property_type": "Apartment",
        "bhk": 2,
        "size_in_sqft": 1000,
        "price_in_lakhs": 75.0,
        "price_per_sqft": np.nan,
        "year_built": max(reference_year - 5, 1990),
        "furnished_status": "Semi-furnished",
        "floor_no": 1,
        "total_floors": 1,
        "age_of_property": np.nan,
        "nearby_schools": 5,
        "nearby_hospitals": 5,
        "public_transport_accessibility": "Medium",
        "parking_space": "Yes",
        "security": "Yes",
        "amenities": "",
        "facing": "East",
        "owner_type": "Owner",
        "availability_status": "Ready_to_Move",
    }
    for column, value in defaults.items():
        if column not in raw.columns:
            raw[column] = value

    engineered = feature_engineering(raw, market_profile=profile, create_targets=False)
    engineered["rule_based_good_investment"] = apply_investment_rules(engineered, profile)
    aligned = align_feature_frame(engineered, feature_columns)
    return aligned, engineered


def prepare_inference_frame(
    input_data: dict[str, Any] | pd.DataFrame,
    feature_columns: list[str],
    market_profile: dict[str, Any] | MarketProfile | None,
) -> pd.DataFrame:
    aligned, _ = prepare_inference_context(input_data, feature_columns, market_profile)
    return aligned
