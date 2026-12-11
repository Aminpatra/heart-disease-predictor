"""
Heart Disease Risk Predictor
Streamlit deployment of the Logistic Regression model from
Applied_Machine_Learning_Project.ipynb ("Enhancing Cardiovascular Risks Prediction").

Run from this folder:
    pip install -r requirements.txt
    python train_model.py      # only needed if model/heart_disease_lr.joblib is missing
    streamlit run app.py
"""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "heart_disease_lr.joblib"

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="🫀", layout="wide")


@st.cache_resource
def load_bundle(path):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_model.py` in the deployment folder first.")
    st.stop()

bundle = load_bundle(MODEL_PATH)
model, scaler = bundle["model"], bundle["scaler"]
FEATURES = bundle["feature_order"]          # column order the model was trained on
NUMERICAL = bundle["numerical_cols"]        # columns the StandardScaler was fitted on
if "clip_bounds" not in bundle:
    st.error("The model file is out of date. Run `python train_model.py` in the deployment "
             "folder to rebuild it.")
    st.stop()
CLIP_BOUNDS = bundle["clip_bounds"]         # outlier caps applied before scaling
RANGES, DEFAULTS, SAMPLES = bundle["ranges"], bundle["defaults"], bundle["samples"]

# ---------------------------------------------------------------------------------------
# Input definitions
# ---------------------------------------------------------------------------------------
YES_NO = ["No", "Yes"]
ST_SLOPES = ["Upsloping", "Flat", "Downsloping"]
ECG_TYPES = ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"]
BINARY = ["hypertension", "diabetes", "exercise_angina"]
INTEGER = ["age", "resting_bp", "cholesterol", "max_heart_rate"]
INPUTS = ["age", "bmi", "hypertension", "diabetes", "resting_bp", "cholesterol",
          "max_heart_rate", "hrv_score", "exercise_angina", "st_depression",
          "st_slope", "resting_ecg"]

LABELS = {
    "age": "Age (years)",
    "bmi": "BMI (kg/m²)",
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "resting_bp": "Resting blood pressure (mmHg)",
    "cholesterol": "Cholesterol (mg/dL)",
    "max_heart_rate": "Maximum heart rate (bpm)",
    "hrv_score": "Heart rate variability (HRV) score",
    "exercise_angina": "Exercise-induced angina",
    "st_depression": "ST depression (mm)",
    "st_slope": "ST segment slope",
    "resting_ecg": "Resting ECG result",
}
HELP = {
    "max_heart_rate": "Highest heart rate reached during the exercise test.",
    "hrv_score": "Heart rate variability score. Higher values usually indicate a healthier heart.",
    "exercise_angina": "Chest pain brought on by exercise.",
    "st_depression": "ST-segment depression on the ECG during exercise, relative to rest.",
    "st_slope": "Slope of the ST segment at peak exercise.",
}
CHART_LABELS = {
    "age": "Age", "hypertension": "Hypertension", "st_depression": "ST depression",
    "resting_bp": "Resting blood pressure", "max_heart_rate": "Maximum heart rate",
    "exercise_angina": "Exercise-induced angina", "hrv_score": "HRV score",
    "diabetes": "Diabetes", "bmi": "BMI", "st_slope_Upsloping": "Upsloping ST slope",
    "cholesterol": "Cholesterol", "resting_ecg_Normal": "Normal resting ECG",
}


def widget_value(key, value):
    """Convert a raw data value into the type its widget expects."""
    if key in BINARY:
        return YES_NO[int(value)]
    if key in INTEGER:
        return int(round(float(value)))
    if key in ("st_slope", "resting_ecg"):
        return str(value)
    return round(float(value), 1)


def set_inputs(values):
    for key in INPUTS:
        st.session_state[key] = widget_value(key, values[key])


def load_random_patient():
    row = SAMPLES.sample(1).iloc[0]
    set_inputs(row)
    st.session_state.loaded_sample = {"values": {k: st.session_state[k] for k in INPUTS},
                                      "label": int(row["heart_disease"])}
    st.session_state.result = None


def reset_inputs():
    set_inputs(DEFAULTS)
    st.session_state.loaded_sample = None
    st.session_state.result = None


if "initialized" not in st.session_state:
    reset_inputs()
    st.session_state.initialized = True


# ---------------------------------------------------------------------------------------
# Model logic: the same preprocessing as the notebook, then Logistic Regression
# ---------------------------------------------------------------------------------------
def predict(values):
    row = {
        "age": values["age"],
        "hypertension": int(values["hypertension"] == "Yes"),
        "st_depression": values["st_depression"],
        "resting_bp": values["resting_bp"],
        "max_heart_rate": values["max_heart_rate"],
        "exercise_angina": int(values["exercise_angina"] == "Yes"),
        "hrv_score": values["hrv_score"],
        "diabetes": int(values["diabetes"] == "Yes"),
        "bmi": values["bmi"],
        "st_slope_Upsloping": int(values["st_slope"] == "Upsloping"),
        "cholesterol": values["cholesterol"],
        "resting_ecg_Normal": int(values["resting_ecg"] == "Normal"),
    }
    x = pd.DataFrame([row], dtype=float)
    for col, (lo, hi) in CLIP_BOUNDS.items():          # outlier capping, as in training
        x[col] = x[col].clip(lo, hi)
    x[NUMERICAL] = scaler.transform(x[NUMERICAL])     # standardise like the training data
    x = x[FEATURES]

    label = int(model.predict(x)[0])
    prob = float(model.predict_proba(x)[0, 1])

    # In logistic regression the score is intercept + sum(coef * input), so each
    # feature's share of the score shows how it pushed this prediction.
    contrib = pd.DataFrame({
        "key": FEATURES,
        "Feature": [CHART_LABELS[f] for f in FEATURES],
        "Model input": x.iloc[0].to_numpy(),
        "Coefficient": model.coef_[0],
    })
    contrib["Contribution"] = contrib["Model input"] * contrib["Coefficient"]
    contrib["Effect"] = contrib["Contribution"].map(lambda v: "Raises risk" if v >= 0 else "Lowers risk")
    raw = {**values, "st_slope_Upsloping": values["st_slope"], "resting_ecg_Normal": values["resting_ecg"]}
    contrib["Patient value"] = [str(raw[f]) for f in FEATURES]
    contrib = contrib.reindex(contrib["Contribution"].abs().sort_values(ascending=False).index)
    return label, prob, contrib


def contribution_chart(df, dark):
    # Diverging pair: red = raises risk, blue = lowers risk (validated for colour-blind safety).
    raise_color, lower_color = ("#eb6263", "#338ced") if dark else ("#ec4647", "#257de0")
    base = alt.Chart(df).encode(
        y=alt.Y("Feature:N", sort=df["Feature"].tolist(), title=None,
                axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("Contribution:Q", title="Contribution to the model's risk score (log-odds)"),
        color=alt.Color("Effect:N",
                        scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                        range=[raise_color, lower_color]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("Feature:N"), alt.Tooltip("Patient value:N"),
                 alt.Tooltip("Contribution:Q", format="+.3f"), alt.Tooltip("Effect:N")],
    )
    positive = base.transform_filter("datum.Contribution >= 0").mark_bar(
        size=16, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
    negative = base.transform_filter("datum.Contribution < 0").mark_bar(
        size=16, cornerRadiusTopLeft=4, cornerRadiusBottomLeft=4)
    zero = alt.Chart(pd.DataFrame({"Contribution": [0.0]})).mark_rule(
        color="#8c8c8c", strokeWidth=1).encode(x="Contribution:Q")
    return (positive + negative + zero).properties(height=32 * len(df))


# ---------------------------------------------------------------------------------------
# Sidebar: model information
# ---------------------------------------------------------------------------------------
with st.sidebar:
    st.header("About the model")
    st.markdown("**Logistic Regression** (saga solver, C = 0.1). It scored better than "
                "Random Forest in the project's comparison.")
    st.caption(f"Trained on {bundle['n_train']:,} patients and tested on "
               f"{bundle['n_test']:,} patients it had never seen.")
    m = bundle["metrics"]
    st.markdown(
        "| Test-set metric | Score |\n|---|---|\n"
        f"| Accuracy | {m['Accuracy']:.1%} |\n"
        f"| Precision | {m['Precision']:.1%} |\n"
        f"| Recall | {m['Recall']:.1%} |\n"
        f"| F1-score | {m['F1-Score']:.1%} |\n"
        f"| ROC-AUC | {m['ROC-AUC']:.3f} |"
    )
    st.divider()
    st.markdown("**Applied Machine Learning project**  \nEnhancing Cardiovascular Risks Prediction")
    st.caption("Jawaher Kamal Sakr · Amin Mohamed Amin · Seif Nasser AL Zakwani")
    st.caption("Data: Heart Disease Prediction Dataset 2026 (Kaggle), 100,000 patients.")
    st.warning("Educational demo only. This is not a medical diagnosis.", icon="⚕️")

# ---------------------------------------------------------------------------------------
# Main page: input form
# ---------------------------------------------------------------------------------------
st.title("🫀 Heart Disease Risk Predictor")
st.write("Enter a patient's details and press **Predict** to estimate the chance of heart "
         "disease. You can also load a real patient from the test set and compare the "
         "prediction with their actual diagnosis.")

with st.container(horizontal=True):
    st.button("Load a random test patient", icon="🎲", on_click=load_random_patient,
              help="Fills the form with a real patient from the held-out test set.")
    st.button("Reset to typical values", icon="↩️", on_click=reset_inputs,
              help="Median values from the dataset.")


def number(key):
    lo, hi = RANGES[key]
    hint = f"Dataset range: {lo:g} to {hi:g}."
    help_text = f"{HELP[key]} {hint}" if key in HELP else hint
    if key in INTEGER:
        st.number_input(LABELS[key], int(lo), int(hi), step=1, key=key, help=help_text)
    else:
        st.number_input(LABELS[key], float(lo), float(hi), step=0.1, format="%.1f",
                        key=key, help=help_text)


def yes_no(key):
    st.radio(LABELS[key], YES_NO, key=key, horizontal=True, help=HELP.get(key))


with st.form("patient_form"):
    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        st.subheader("Profile and history")
        number("age")
        number("bmi")
        yes_no("hypertension")
        yes_no("diabetes")
    with col2:
        st.subheader("Clinical measurements")
        number("resting_bp")
        number("cholesterol")
        number("max_heart_rate")
        number("hrv_score")
    with col3:
        st.subheader("Exercise and ECG")
        yes_no("exercise_angina")
        number("st_depression")
        st.selectbox(LABELS["st_slope"], ST_SLOPES, key="st_slope", help=HELP["st_slope"])
        st.selectbox(LABELS["resting_ecg"], ECG_TYPES, key="resting_ecg")
    submitted = st.form_submit_button("Predict", type="primary", icon="🔍", width="stretch")

if submitted:
    values = {k: st.session_state[k] for k in INPUTS}
    st.session_state.result = (values, *predict(values))

# ---------------------------------------------------------------------------------------
# Main page: prediction output
# ---------------------------------------------------------------------------------------
if st.session_state.get("result"):
    values, label, prob, contrib = st.session_state.result
    st.divider()
    left, right = st.columns([2, 3], gap="large")

    with left:
        st.header("Prediction")
        if label == 1:
            st.error("**High risk of heart disease**", icon="⚠️")
        else:
            st.success("**Low risk of heart disease**", icon="✅")
        st.metric("Probability of heart disease", f"{prob:.1%}")
        st.progress(prob)
        st.caption("The model predicts heart disease when this probability is above 50%.")

        sample = st.session_state.get("loaded_sample")
        if sample and sample["values"] == values:
            actual = "Heart disease" if sample["label"] == 1 else "No heart disease"
            if sample["label"] == label:
                st.info(f"**Actual diagnosis in the dataset:** {actual}. "
                        "The model got this patient right.", icon="✔️")
            else:
                st.warning(f"**Actual diagnosis in the dataset:** {actual}. The model got "
                           f"this patient wrong. It is right for about "
                           f"{bundle['metrics']['Accuracy']:.0%} of test patients.", icon="✖️")

    with right:
        st.header("What drove this prediction")
        dark = getattr(getattr(st.context, "theme", None), "type", None) == "dark"
        st.altair_chart(contribution_chart(contrib, dark), width="stretch")
        st.caption("Each bar is the feature's coefficient multiplied by the patient's "
                   "(standardised) value. Red bars pushed the prediction towards heart "
                   "disease and blue bars pushed it away. Longer bars mattered more.")
        with st.expander("Show as a table"):
            st.dataframe(
                contrib[["Feature", "Patient value", "Model input", "Coefficient",
                         "Contribution", "Effect"]],
                hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.3f")
                               for c in ["Model input", "Coefficient", "Contribution"]},
            )
