from __future__ import annotations

import json
from math import exp, sqrt
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
FULL_MODEL_PATH = APP_DIR / "full_phenotype_model.json"
TREE_PATH = APP_DIR / "bedside_tree_aptt.json"
RISK_MODELS_PATH = APP_DIR / "risk_models_by_score.json"
VALIDATION_PATH = APP_DIR / "validation_outcomes.csv"
BENCHMARK_PATH = APP_DIR / "benchmark_models.csv"
DEMO_FULL_PATH = APP_DIR / "demo_cases_full16.csv"
DEMO_BEDSIDE_PATH = APP_DIR / "demo_cases_bedside.csv"
APP_META_PATH = APP_DIR / "app_metadata.json"


st.set_page_config(
    page_title="NTMB Phenotype Prototype",
    page_icon=":material/biotech:",
    layout="wide",
)


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


FULL_MODEL = load_json(FULL_MODEL_PATH)
TREE = load_json(TREE_PATH)
RISK_MODELS = load_json(RISK_MODELS_PATH)
VALIDATION = load_csv(VALIDATION_PATH)
BENCHMARK = load_csv(BENCHMARK_PATH)
DEMO_FULL = load_csv(DEMO_FULL_PATH)
DEMO_BEDSIDE = load_csv(DEMO_BEDSIDE_PATH)
APP_META = load_json(APP_META_PATH)


PHENOTYPE_COLORS = {
    "P1_high_risk": "#B5483A",
    "P2_lower_risk": "#2F6C93",
    1: "#B5483A",
    0: "#2F6C93",
}

SIMPLIFIED_LABELS = {
    1: "Simplified high risk",
    0: "Simplified low risk",
}

LEAF_PATTERN = {
    3: ("Preserved pattern", 0),
    4: ("Intrinsic pathway coagulopathy pattern", 1),
    5: ("Kidney dysfunction pattern", 1),
    7: ("Compensated coagulopathy pattern", 1),
    8: ("Hypoperfusion coagulopathy pattern", 1),
}

PATTERN_EXPLANATIONS = {
    "Preserved pattern": "INR, APTT, creatinine and lactate are all within the decision-tree thresholds.",
    "Intrinsic pathway coagulopathy pattern": "APTT exceeds the decision-tree threshold while INR and creatinine remain below their split thresholds.",
    "Kidney dysfunction pattern": "Creatinine exceeds the decision-tree threshold despite INR remaining below its split threshold.",
    "Compensated coagulopathy pattern": "INR exceeds the decision-tree threshold, but lactate remains below the hypoperfusion split.",
    "Hypoperfusion coagulopathy pattern": "INR and lactate both exceed their decision-tree thresholds, indicating combined coagulopathy and hypoperfusion stress.",
}

FEATURE_RANGES = {
    "age": (18.0, 100.0, 1.0),
    "hr_max": (20.0, 260.0, 1.0),
    "rr_max": (5.0, 80.0, 1.0),
    "sbp_min": (20.0, 260.0, 1.0),
    "urine": (0.0, 10000.0, 10.0),
    "hb": (10.0, 220.0, 1.0),
    "plt": (1.0, 1000.0, 1.0),
    "cr": (10.0, 3000.0, 1.0),
    "inr": (0.5, 20.0, 0.01),
    "aptt": (5.0, 300.0, 0.1),
    "fib": (0.1, 10.0, 0.01),
    "ddimer": (0.0, 1000.0, 0.1),
    "tt": (5.0, 300.0, 0.1),
    "ast": (1.0, 10000.0, 1.0),
    "lac": (0.0, 30.0, 0.1),
}


def slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text)).strip("_")


def feature_display(feature: str) -> str:
    label = FULL_MODEL["feature_labels"][feature]
    unit = FULL_MODEL["feature_units"].get(feature, "")
    return f"{label} ({unit})" if unit else label


def number_input_for_feature(feature: str, default: float, key_prefix: str) -> float:
    min_value, max_value, step = FEATURE_RANGES.get(feature, (0.0, 10000.0, 1.0))
    value = float(default)
    value = max(min_value, min(max_value, value))
    return float(
        st.number_input(
            feature_display(feature),
            min_value=float(min_value),
            max_value=float(max_value),
            value=value,
            step=float(step),
            key=f"{key_prefix}_{feature}",
        )
    )


def classify_full_phenotype(values: dict[str, float]) -> dict[str, object]:
    feature_order = FULL_MODEL["feature_order"]
    z_values = {}
    for feature in feature_order:
        raw = float(values.get(feature, FULL_MODEL["imputation_median"][feature]))
        mean = float(FULL_MODEL["scaler_mean"][feature])
        scale = float(FULL_MODEL["scaler_scale"][feature])
        z_values[feature] = (raw - mean) / scale if scale else 0.0

    distances: dict[str, float] = {}
    for label, centroid in FULL_MODEL["centroids_standardized"].items():
        squared = [(z_values[feature] - float(centroid[feature])) ** 2 for feature in feature_order]
        distances[label] = sqrt(sum(squared))

    assigned = min(distances, key=distances.get)
    opposite = "P2_lower_risk" if assigned == "P1_high_risk" else "P1_high_risk"
    phenotype_binary = 1 if assigned == "P1_high_risk" else 0
    drivers = sorted(
        [
            {
                "feature": feature,
                "label": FULL_MODEL["feature_labels"][feature],
                "z_value": z_values[feature],
                "distance_from_opposite": abs(
                    z_values[feature] - float(FULL_MODEL["centroids_standardized"][opposite][feature])
                ),
            }
            for feature in feature_order
        ],
        key=lambda item: item["distance_from_opposite"],
        reverse=True,
    )[:5]
    return {
        "assigned": assigned,
        "phenotype_binary": phenotype_binary,
        "distances": distances,
        "drivers": drivers,
        "z_values": z_values,
    }


def classify_with_tree(node: dict, values: dict[str, float]) -> tuple[int, str, list[dict[str, object]]]:
    path: list[dict[str, object]] = []
    current = node
    while not current["is_leaf"]:
        feature = current["feature"]
        threshold = float(current["threshold"])
        value = float(values[feature])
        go_left = value <= threshold
        path.append(
            {
                "feature": feature,
                "feature_label": current["feature_label"],
                "value": value,
                "threshold": threshold,
                "direction": "<=" if go_left else ">",
                "unit": current.get("unit", ""),
            }
        )
        current = current["left"] if go_left else current["right"]

    pattern, simplified_binary = LEAF_PATTERN[int(current["node_id"])]
    return simplified_binary, pattern, path


def predict_score_risk(phenotype_binary: int, score_key: str, score_value: float) -> float:
    model = RISK_MODELS[score_key]
    score_scaled = (float(score_value) - float(model["score_mean"])) / float(model["score_scale"])
    linear_predictor = (
        float(model["intercept"])
        + float(model["coef_phenotype_binary"]) * int(phenotype_binary)
        + float(model["coef_score_scaled"]) * score_scaled
    )
    if linear_predictor >= 0:
        z = exp(-linear_predictor)
        return float(1 / (1 + z))
    z = exp(linear_predictor)
    return float(z / (1 + z))


def risk_band(score_key: str, probability: float) -> str:
    q33, q66 = RISK_MODELS[score_key]["risk_quantiles"]
    if probability < q33:
        return "Lower relative risk"
    if probability < q66:
        return "Intermediate relative risk"
    return "Higher relative risk"


def badge_html(title: str, label: str, color: str, detail: str = "") -> str:
    return f"""
    <div style="padding:1rem 1.1rem;border-radius:16px;background:{color};color:white;">
      <div style="font-size:0.82rem;opacity:0.88;">{title}</div>
      <div style="font-size:1.35rem;font-weight:700;line-height:1.25;">{label}</div>
      <div style="margin-top:0.35rem;font-size:0.95rem;opacity:0.92;">{detail}</div>
    </div>
    """


def risk_card(title: str, row: pd.Series, group: str, large: bool = False) -> str:
    event_col = f"{group}_events"
    n_col = f"{group}_n"
    rate_col = f"{group}_rate"
    other = "low" if group == "high" else "high"
    size = "2.4rem" if large else "1.65rem"
    pad = "1.25rem 1.35rem" if large else "0.95rem 1.05rem"
    return f"""
    <div style="height:100%;padding:{pad};border-radius:18px;border:1px solid #D9DEE3;background:#FFFFFF;">
      <div style="font-size:0.92rem;color:#53616D;font-weight:700;">{title}</div>
      <div style="font-size:{size};font-weight:800;margin-top:0.35rem;color:#1D2B34;">{row[rate_col]:.1%}</div>
      <div style="font-size:0.88rem;color:#53616D;margin-top:0.25rem;">
        {int(row[event_col])}/{int(row[n_col])} in the selected phenotype group
      </div>
      <div style="font-size:0.78rem;color:#7A858F;margin-top:0.35rem;">
        Comparator: {row[f'{other}_events']:.0f}/{row[f'{other}_n']:.0f} ({row[f'{other}_rate']:.1%})
      </div>
    </div>
    """


st.title("NTMB phenotype visualization prototype")
st.caption(
    "Research-facing Streamlit prototype for full 16-variable phenotype assignment, "
    "score-combined 28-day ICU death prediction, and simplified bedside decision-tree visualization."
)

st.warning(
    "Research-only prototype. This app is not intended for stand-alone clinical decision-making or treatment selection.",
    icon=":material/warning:",
)

tab_full, tab_bedside, tab_notes = st.tabs(
    [
        "1. Full 16-variable phenotype + score risk",
        "2. Simplified bedside decision tree",
        "3. Model notes",
    ]
)

with tab_full:
    st.subheader("Full 16-variable phenotype assignment")
    st.write(
        "Enter the 16 D0 variables used in the k-means phenotype model. The app applies "
        "derivation-set preprocessing and nearest-centroid assignment, then allows a manually "
        "entered APACHE II, SOFA, or SOFA-2 score to estimate 28-day ICU death risk."
    )

    full_options = ["Manual input"] + DEMO_FULL["demo_label"].tolist()
    full_choice = st.selectbox(
        "Choose a real-data demo or enter values manually",
        full_options,
        key="full_demo_choice",
    )
    if full_choice == "Manual input":
        full_defaults = FULL_MODEL["imputation_median"].copy()
        score_defaults = {
            "apache_total": RISK_MODELS["apache_total"]["score_mean"],
            "sofa_total": RISK_MODELS["sofa_total"]["score_mean"],
            "sofa2_total_imputed": RISK_MODELS["sofa2_total_imputed"]["score_mean"],
        }
    else:
        row = DEMO_FULL.loc[DEMO_FULL["demo_label"].eq(full_choice)].iloc[0]
        full_defaults = {feature: float(row[feature]) for feature in FULL_MODEL["feature_order"]}
        score_defaults = {
            "apache_total": float(row["apache_total"]),
            "sofa_total": float(row["sofa_total"]),
            "sofa2_total_imputed": float(row["sofa2_total_imputed"]),
        }

    full_key = f"full_{slug(full_choice)}"
    input_values: dict[str, float] = {}

    cols = st.columns(4)
    with cols[0]:
        st.markdown("**Demographics and haemodynamics**")
        input_values["age"] = number_input_for_feature("age", full_defaults["age"], full_key)
        sex_default = int(round(float(full_defaults["sex_male"])))
        sex_text = st.selectbox(
            "Sex",
            options=["Female", "Male"],
            index=1 if sex_default == 1 else 0,
            key=f"{full_key}_sex",
        )
        input_values["sex_male"] = 1.0 if sex_text == "Male" else 0.0
        input_values["hr_max"] = number_input_for_feature("hr_max", full_defaults["hr_max"], full_key)
        input_values["rr_max"] = number_input_for_feature("rr_max", full_defaults["rr_max"], full_key)

    with cols[1]:
        st.markdown("**Circulation and kidney**")
        input_values["sbp_min"] = number_input_for_feature("sbp_min", full_defaults["sbp_min"], full_key)
        input_values["urine"] = number_input_for_feature("urine", full_defaults["urine"], full_key)
        input_values["cr"] = number_input_for_feature("cr", full_defaults["cr"], full_key)
        input_values["lac"] = number_input_for_feature("lac", full_defaults["lac"], full_key)

    with cols[2]:
        st.markdown("**Blood and coagulation**")
        input_values["hb"] = number_input_for_feature("hb", full_defaults["hb"], full_key)
        input_values["plt"] = number_input_for_feature("plt", full_defaults["plt"], full_key)
        input_values["inr"] = number_input_for_feature("inr", full_defaults["inr"], full_key)
        input_values["aptt"] = number_input_for_feature("aptt", full_defaults["aptt"], full_key)

    with cols[3]:
        st.markdown("**Additional D0 markers**")
        input_values["fib"] = number_input_for_feature("fib", full_defaults["fib"], full_key)
        input_values["ddimer"] = number_input_for_feature("ddimer", full_defaults["ddimer"], full_key)
        input_values["tt"] = number_input_for_feature("tt", full_defaults["tt"], full_key)
        input_values["ast"] = number_input_for_feature("ast", full_defaults["ast"], full_key)

    full_result = classify_full_phenotype(input_values)
    assigned = str(full_result["assigned"])
    phenotype_binary = int(full_result["phenotype_binary"])
    assigned_label = FULL_MODEL["phenotype_labels"][assigned]

    st.markdown("---")
    result_col, distance_col, driver_col = st.columns([1.1, 0.9, 1.2], gap="large")
    with result_col:
        st.markdown(
            badge_html(
                "Full phenotype output",
                assigned_label,
                PHENOTYPE_COLORS[assigned],
                "Nearest-centroid assignment from the 16-variable k-means phenotype model.",
            ),
            unsafe_allow_html=True,
        )
    with distance_col:
        st.metric("Distance to P1 centroid", f"{full_result['distances']['P1_high_risk']:.2f}")
        st.metric("Distance to P2 centroid", f"{full_result['distances']['P2_lower_risk']:.2f}")
    with driver_col:
        st.markdown("**Largest standardized drivers**")
        for item in full_result["drivers"]:
            st.write(f"- {item['label']}: z = {item['z_value']:.2f}")

    st.markdown("### 28-day ICU death prediction with a selected severity score")
    score_keys = list(RISK_MODELS.keys())
    score_key = st.selectbox(
        "Choose one score to combine with phenotype assignment",
        options=score_keys,
        format_func=lambda key: RISK_MODELS[key]["score_label"],
        key=f"{full_key}_score_choice",
    )
    score_model = RISK_MODELS[score_key]
    score_value = st.number_input(
        f"{score_model['score_label']} score",
        min_value=float(score_model["input_min"]),
        max_value=float(score_model["input_max"]),
        value=float(score_defaults[score_key]),
        step=float(score_model["input_step"]),
        key=f"{full_key}_{score_key}_risk_score",
    )
    risk = predict_score_risk(phenotype_binary, score_key, score_value)
    risk_cols = st.columns([1.0, 1.0, 1.35])
    with risk_cols[0]:
        st.metric("Predicted 28-day ICU death risk", f"{risk:.1%}")
    with risk_cols[1]:
        st.metric("Relative risk band", risk_band(score_key, risk))
    with risk_cols[2]:
        st.info(
            f"Patient-specific estimate: {assigned_label} combined with "
            f"{score_model['score_label']} = {score_value:.0f} gives an estimated "
            f"28-day ICU death risk of {risk:.1%} ({risk_band(score_key, risk)}). "
            f"Model context: {score_model['model_name']} achieved cross-validated AUC "
            f"{score_model['cv_auc']:.3f} "
            f"(95% CI {score_model['cv_auc_ci_low']:.3f}-{score_model['cv_auc_ci_high']:.3f}) "
            f"in the complete-case benchmark subset.",
            icon=":material/monitoring:",
        )

with tab_bedside:
    st.subheader("Simplified bedside decision-tree model")
    st.write(
        "Enter INR, APTT/PTT, creatinine and lactate. The decision tree returns a simplified "
        "phenotype label, a bedside pattern, validation outcome risks and an interpretable decision path."
    )

    bedside_options = ["Manual input"] + DEMO_BEDSIDE["demo_label"].tolist()
    bedside_choice = st.selectbox(
        "Choose a real-data demo or enter values manually",
        bedside_options,
        key="bedside_demo_choice",
    )
    if bedside_choice == "Manual input":
        bedside_defaults = {"inr": 1.45, "aptt": 42.6, "cr": 77.1, "lac": 2.9}
    else:
        row = DEMO_BEDSIDE.loc[DEMO_BEDSIDE["demo_label"].eq(bedside_choice)].iloc[0]
        bedside_defaults = {feature: float(row[feature]) for feature in ["inr", "aptt", "cr", "lac"]}

    bedside_key = f"bedside_{slug(bedside_choice)}"
    bcols = st.columns(4)
    with bcols[0]:
        bedside_values = {"inr": number_input_for_feature("inr", bedside_defaults["inr"], bedside_key)}
    with bcols[1]:
        bedside_values["aptt"] = number_input_for_feature("aptt", bedside_defaults["aptt"], bedside_key)
    with bcols[2]:
        bedside_values["cr"] = number_input_for_feature("cr", bedside_defaults["cr"], bedside_key)
    with bcols[3]:
        bedside_values["lac"] = number_input_for_feature("lac", bedside_defaults["lac"], bedside_key)

    simplified_binary, pattern, decision_path = classify_with_tree(TREE, bedside_values)
    group = "high" if simplified_binary == 1 else "low"
    phenotype_color = PHENOTYPE_COLORS[simplified_binary]

    st.markdown("---")
    phenotype_col, pattern_col = st.columns([0.9, 1.4], gap="large")
    with phenotype_col:
        st.markdown(
            badge_html(
                "Simplified phenotype output",
                SIMPLIFIED_LABELS[simplified_binary],
                phenotype_color,
                "Binary bedside approximation used for validation risk display.",
            ),
            unsafe_allow_html=True,
        )
    with pattern_col:
        st.markdown(
            badge_html(
                "Bedside pattern",
                pattern,
                "#4D5963",
                PATTERN_EXPLANATIONS[pattern],
            ),
            unsafe_allow_html=True,
        )

    st.markdown("### Validation-risk visualization")
    composite_row = VALIDATION.loc[VALIDATION["outcome"].eq("composite28_adverse")].iloc[0]
    death_row = VALIDATION.loc[VALIDATION["outcome"].eq("death28")].iloc[0]
    hemo_row = VALIDATION.loc[VALIDATION["outcome"].eq("hemostasis7_failure")].iloc[0]

    risk_cols = st.columns([1.55, 1.0, 1.0], gap="large")
    with risk_cols[0]:
        st.markdown(
            risk_card("28-day composite adverse outcome", composite_row, group, large=True),
            unsafe_allow_html=True,
        )
    with risk_cols[1]:
        st.markdown(risk_card("28-day ICU death", death_row, group), unsafe_allow_html=True)
    with risk_cols[2]:
        st.markdown(risk_card("7-day haemostasis failure", hemo_row, group), unsafe_allow_html=True)

    st.markdown("### Interpretability output")
    st.write(PATTERN_EXPLANATIONS[pattern])
    for idx, step in enumerate(decision_path, start=1):
        unit = f" {step['unit']}" if step["unit"] else ""
        st.write(
            f"{idx}. {step['feature_label']}: {step['value']:.2f}{unit} "
            f"{step['direction']} {step['threshold']:.2f}{unit}"
        )

    with st.expander("Show complete bedside tree rules"):
        st.code(
            "\n".join(
                [
                    "If INR <= 1.71:",
                    "    If creatinine <= 129.85 umol/L:",
                    "        If APTT <= 56.90 s: Preserved pattern / simplified low risk",
                    "        Else: Intrinsic pathway coagulopathy pattern / simplified high risk",
                    "    Else: Kidney dysfunction pattern / simplified high risk",
                    "Else:",
                    "    If lactate <= 3.36 mmol/L: Compensated coagulopathy pattern / simplified high risk",
                    "    Else: Hypoperfusion coagulopathy pattern / simplified high risk",
                ]
            ),
            language="text",
        )

with tab_notes:
    st.subheader("Model notes and provenance")
    st.markdown(
        f"""
        - Full phenotype assignment uses the derivation-set 16-variable k-means preprocessing parameters and standardized centroids.
        - Score-combined risk models are logistic models fitted in the common complete-case benchmark subset.
        - Available score-combined models: Phenotype + APACHE II, Phenotype + SOFA, and Phenotype + SOFA-2.
        - Simplified bedside decision tree uses `{", ".join(APP_META["bedside_variables"])}`.
        - Validation performance of the simplified tree: accuracy `{APP_META["tree_validation_accuracy"]:.3f}`, sensitivity `{APP_META["tree_validation_sensitivity"]:.3f}`, specificity `{APP_META["tree_validation_specificity"]:.3f}`.
        - The three demo records are real derivation-cohort examples included only for manuscript demonstration.
        """
    )
