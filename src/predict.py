"""Inference helpers for the Real Estate Investment Advisor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from preprocess import PROJECT_ROOT, prepare_inference_context


MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "model_bundle.pkl"


def load_bundle(path: str | Path = MODEL_BUNDLE_PATH) -> dict[str, Any]:
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. Run `python src/train.py` before launching predictions."
        )
    return joblib.load(bundle_path)


def _signal_tier(model_positive: bool, rules_positive: bool, confidence: float, roi_pct: float) -> tuple[str, str]:
    if model_positive and rules_positive and confidence >= 0.78 and roi_pct >= 32:
        return "Strong Buy", "Pricing advantage, exit quality, and growth outlook all line up."
    if model_positive and rules_positive:
        return "Buy", "The asset clears both the model and rule-based investment gates."
    if model_positive or rules_positive:
        return "Review", "Some signals are attractive, but the full picture still needs diligence."
    return "Caution", "The current pricing and quality profile do not clear the investment gates."


def _recommendation(
    signal_tier: str,
    confidence: float,
    market_discount_pct: float,
    roi_pct: float,
    risk_score: float,
) -> str:
    if signal_tier == "Strong Buy":
        return (
            f"High-confidence upside with {roi_pct:.1f}% expected 5-year ROI and "
            f"{market_discount_pct:.1f}% city-level pricing advantage."
        )
    if signal_tier == "Buy":
        return (
            f"Healthy return profile with manageable risk. Confidence is {confidence * 100:.1f}% and "
            f"the property remains competitively priced versus the local market."
        )
    if signal_tier == "Review":
        return (
            f"The opportunity is mixed. Verify construction quality, micro-market demand, and pricing discipline "
            f"before committing. Risk score is {risk_score:.2f}."
        )
    return (
        f"Current upside is not compelling enough for the risk level. Consider renegotiating price or comparing "
        f"nearby alternatives with stronger transport and affordability signals."
    )


def _extract_top_drivers(result: dict[str, Any]) -> list[dict[str, float]]:
    importance = result.get("feature_importance", {}).get("classifier", [])
    return importance[:8]


def predict_investment(
    input_data: dict[str, Any] | pd.DataFrame,
    bundle_path: str | Path = MODEL_BUNDLE_PATH,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bundle = bundle or load_bundle(bundle_path)
    feature_columns = bundle["feature_columns"]
    aligned_frame, engineered = prepare_inference_context(
        input_data,
        feature_columns,
        bundle.get("market_profile"),
    )

    classifier = bundle["classifier"]
    regressor = bundle["regressor"]
    classifier_probability = float(classifier.predict_proba(aligned_frame)[0][1])
    classifier_class = int(classifier.predict(aligned_frame)[0])
    estimated_price = float(regressor.predict(aligned_frame)[0])

    row = engineered.iloc[0]
    current_price = float(row["price_in_lakhs"])
    roi_pct = float(((estimated_price / max(current_price, 1e-9)) - 1) * 100)
    business_rule_class = int(row["rule_based_good_investment"])
    confidence = classifier_probability if classifier_class == 1 else 1 - classifier_probability
    signal_tier, signal_reason = _signal_tier(
        model_positive=classifier_class == 1,
        rules_positive=business_rule_class == 1,
        confidence=confidence,
        roi_pct=roi_pct,
    )

    city_discount_pct = float(row["city_price_discount"] * 100)
    state_discount_pct = float(row["state_price_discount"] * 100)
    risk_score = float(row["risk_score"])

    result = {
        "class": classifier_class,
        "label": "Good Investment" if classifier_class == 1 else "Watchlist / Needs Review",
        "signal_tier": signal_tier,
        "signal_reason": signal_reason,
        "model_probability": classifier_probability,
        "good_investment_probability": classifier_probability,
        "confidence_pct": confidence * 100,
        "business_rule_class": business_rule_class,
        "business_rule_label": "Passes Rule Engine" if business_rule_class == 1 else "Fails Rule Engine",
        "agreement": classifier_class == business_rule_class,
        "estimated_5yr_price_lakhs": estimated_price,
        "current_price_lakhs": current_price,
        "estimated_profit_lakhs": estimated_price - current_price,
        "estimated_roi_5y_pct": roi_pct,
        "expected_appreciation_rate_pct": float(row["expected_appreciation_rate"] * 100),
        "investment_score": float(row["investment_score"]),
        "livability_score": float(row["livability_score"]),
        "liquidity_score": float(row["liquidity_score"]),
        "risk_score": risk_score,
        "market_position_score": float(row["market_position_score"]),
        "city_price_discount_pct": city_discount_pct,
        "state_price_discount_pct": state_discount_pct,
        "current_price_per_sqft": float(row["price_per_sqft_calc"]),
        "city_benchmark_price_per_sqft": float(row["city_benchmark_price_per_sqft"]),
        "state_benchmark_price_per_sqft": float(row["state_benchmark_price_per_sqft"]),
        "recommendation": _recommendation(
            signal_tier=signal_tier,
            confidence=confidence,
            market_discount_pct=city_discount_pct,
            roi_pct=roi_pct,
            risk_score=risk_score,
        ),
        "metrics": bundle.get("metrics", {}),
        "feature_importance": bundle.get("feature_importance", {}),
        "feature_policy": bundle.get("feature_policy", {}),
        "top_drivers": _extract_top_drivers(bundle),
        "model_features_used": feature_columns,
        "engineered_signals": {
            "investment_score": float(row["investment_score"]),
            "livability_score": float(row["livability_score"]),
            "liquidity_score": float(row["liquidity_score"]),
            "risk_score": risk_score,
            "market_position_score": float(row["market_position_score"]),
            "city_price_discount_pct": city_discount_pct,
            "state_price_discount_pct": state_discount_pct,
        },
    }
    return result


def predict(input_data: dict[str, Any]) -> tuple[int, float]:
    output = predict_investment(input_data)
    return output["class"], output["estimated_5yr_price_lakhs"]


if __name__ == "__main__":
    sample = {
        "state": "Maharashtra",
        "city": "Pune",
        "property_type": "Apartment",
        "bhk": 3,
        "size_in_sqft": 1500,
        "price_in_lakhs": 120,
        "year_built": 2018,
        "furnished_status": "Semi-furnished",
        "floor_no": 8,
        "total_floors": 18,
        "nearby_schools": 7,
        "nearby_hospitals": 6,
        "public_transport_accessibility": "High",
        "parking_space": "Yes",
        "security": "Yes",
        "amenities": "Gym, Pool, Clubhouse",
        "facing": "East",
        "owner_type": "Builder",
        "availability_status": "Ready_to_Move",
    }
    print(predict_investment(sample))
