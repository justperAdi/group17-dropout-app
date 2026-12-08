"""Group 17 · Student Dropout Early-Warning App (MSc ML, Week 4).

Loads the saved Week 3 pipeline (tuned Gradient Boosting), takes one student's
data as input, predicts Dropout / Enrolled / Graduate and explains the dropout
probability with a SHAP waterfall plot.
"""
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import pipeline_utils  # noqa: F401  (needed so joblib can unpickle add_features)
from pipeline_utils import ENGINEERED, add_features

matplotlib.use("Agg")
st.set_page_config(page_title="Student Dropout Early Warning", page_icon="🎓", layout="wide")


# ----------------------------------------------------------------------------- model
@st.cache_resource
def load_artifacts():
    return joblib.load(Path(__file__).parent / "model.joblib")


art = load_artifacts()
PIPE, CLASSES, COLUMNS = art["pipeline"], art["classes"], art["columns"]
DROPOUT = CLASSES.index("Dropout")
PREP, MODEL = PIPE[:-1], PIPE.named_steps["model"]


@st.cache_resource
def get_explainer():
    def dropout_probability(Z):
        return MODEL.predict_proba(Z)[:, DROPOUT]
    masker = shap.maskers.Independent(art["background"])
    return shap.Explainer(dropout_probability, masker, seed=42)


# ----------------------------------------------------------------------------- labels
YES_NO = {1: "Yes", 0: "No"}
LABELS = {
    "Course": {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
               8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
               9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
               9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
               9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
               9773: "Journalism and Communication", 9853: "Basic Education", 9991: "Management (evening)"},
    "Marital status": {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced",
                       5: "Facto union", 6: "Legally separated"},
    "Gender": {1: "Male", 0: "Female"},
    "Daytime/evening attendance": {1: "Daytime", 0: "Evening"},
    "Tuition fees up to date": YES_NO, "Debtor": YES_NO, "Scholarship holder": YES_NO,
    "Displaced": YES_NO, "International": YES_NO, "Educational special needs": YES_NO,
}

PRETTY = {
    "pass_rate_1st": "Pass rate, 1st semester", "pass_rate_2nd": "Pass rate, 2nd semester",
    "eval_success_1st": "Exam success, 1st semester", "eval_success_2nd": "Exam success, 2nd semester",
    "grade_trend": "Grade change (2nd − 1st sem)",
}


def pretty(name):
    if name in PRETTY:
        return PRETTY[name]
    for col in pipeline_utils.NOMINAL:
        prefix = col + "_"
        if name.startswith(prefix):
            code = name[len(prefix):]
            if code == "infrequent_sklearn":
                return f"{col} = rare category"
            try:
                return f"{col} = {LABELS[col][int(float(code))]}"
            except (ValueError, KeyError):
                return f"{col} = code {code}"
    return name.replace("Curricular units ", "Units ")


GROUPS = {
    "📚 Academic record": [
        "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (enrolled)", "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (evaluations)", "Curricular units 2nd sem (grade)",
        "Admission grade", "Previous qualification (grade)"],
    "💶 Financial situation": ["Tuition fees up to date", "Debtor", "Scholarship holder"],
    "👤 Student background": ["Course", "Age at enrollment", "Gender", "Marital status",
                              "Daytime/evening attendance", "Displaced", "International"],
}
ADVANCED = [c for c in COLUMNS if c not in sum(GROUPS.values(), [])]

HELP = {
    "Curricular units 1st sem (grade)": "Average grade on a 0–20 scale (0 if nothing passed).",
    "Curricular units 2nd sem (grade)": "Average grade on a 0–20 scale (0 if nothing passed).",
    "Admission grade": "0–200 scale.",
    "Previous qualification (grade)": "0–200 scale.",
}

# ----------------------------------------------------------------------------- state
for c in COLUMNS:
    st.session_state.setdefault(c, art["defaults"][c])


def load_example():
    name = st.session_state["example"]
    if name in art["examples"]:
        for c, v in art["examples"][name].items():
            st.session_state[c] = v


def widget(col):
    cats = art["categories"].get(col)
    is_cat = cats is not None and (col in LABELS or col in pipeline_utils.NOMINAL or col in pipeline_utils.BINARY)
    if is_cat:
        labels = LABELS.get(col, {})
        st.selectbox(col, cats, key=col, format_func=lambda v: f"{labels.get(v, v)}" if labels else str(v),
                     help=HELP.get(col))
    else:
        is_int = float(art["defaults"][col]).is_integer() and "grade" not in col.lower() and col not in (
            "Unemployment rate", "Inflation rate", "GDP")
        if is_int:
            st.session_state[col] = int(st.session_state[col])
            st.number_input(col, min_value=0, step=1, key=col, help=HELP.get(col))
        else:
            st.session_state[col] = float(st.session_state[col])
            lo = None if col in ("Inflation rate", "GDP") else 0.0
            st.number_input(col, min_value=lo, step=0.1, format="%.2f", key=col, help=HELP.get(col))


# ----------------------------------------------------------------------------- layout
st.title("🎓 Student Dropout Early-Warning System")
st.markdown(
    "Enter what the university knows about a student after the **first two semesters**. "
    "The model predicts whether the student is likely to **drop out**, **stay enrolled** or "
    "**graduate**, and shows *why* with a SHAP explanation.")

with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"""
- **Model:** tuned Gradient Boosting inside the Group 17 pipeline
  (feature engineering → preprocessing → SelectKBest k=25)
- **Data:** UCI *Predict Students' Dropout and Academic Success* (4,424 students, Portugal)
- **CV macro-F1:** {art['metrics']['cv_macro_f1']:.3f} (5-fold stratified)
- **Test macro-F1:** {art['metrics']['test_macro_f1']:.3f}
        """)
    st.caption("Research prototype for an MSc ML group project. Not for real decisions about students.")
    st.header("Demo students")
    st.selectbox("Load a student from the test set", ["— enter your own —"] + list(art["examples"]),
                 key="example", on_change=load_example)

left, right = st.columns([1, 1.25], gap="large")

with left:
    st.subheader("Student data")
    for group, cols in GROUPS.items():
        with st.expander(group, expanded=group != "👤 Student background"):
            c1, c2 = st.columns(2)
            for i, col in enumerate(cols):
                with (c1 if i % 2 == 0 else c2):
                    widget(col)
    with st.expander("⚙️ Other variables (application, parents, economy)"):
        c1, c2 = st.columns(2)
        for i, col in enumerate(ADVANCED):
            with (c1 if i % 2 == 0 else c2):
                widget(col)

student = pd.DataFrame([{c: st.session_state[c] for c in COLUMNS}])[COLUMNS]

warnings = []
for s in ["1st", "2nd"]:
    if student[f"Curricular units {s} sem (approved)"][0] > student[f"Curricular units {s} sem (enrolled)"][0]:
        warnings.append(f"{s} semester: approved units exceed enrolled units.")

with right:
    st.subheader("Prediction")
    for w in warnings:
        st.warning(w)

    proba = PIPE.predict_proba(student)[0]
    pred = CLASSES[int(np.argmax(proba))]
    p_drop = proba[DROPOUT]

    colour = {"Dropout": "🔴", "Enrolled": "🟡", "Graduate": "🟢"}[pred]
    st.markdown(f"### {colour} Predicted outcome: **{pred}**")
    m = st.columns(3)
    for i, c in enumerate(CLASSES):
        m[i].metric(f"P({c})", f"{proba[i]:.0%}")

    if p_drop >= 0.5:
        st.error(f"High dropout risk ({p_drop:.0%}). This student should be contacted by an advisor.")
    elif p_drop >= 0.25:
        st.warning(f"Moderate dropout risk ({p_drop:.0%}). Worth monitoring.")
    else:
        st.success(f"Low dropout risk ({p_drop:.0%}).")

    # --- SHAP
    st.subheader("Why? SHAP explanation of the dropout probability")
    Z = pd.DataFrame(PREP.transform(student), columns=art["feature_names"])
    with st.spinner("Computing SHAP values…"):
        sv = get_explainer()(Z, silent=True)[0]

    # Show original (unscaled) values next to feature names where possible
    raw = add_features(student).iloc[0]
    shown = []
    for name, z in zip(art["feature_names"], Z.iloc[0]):
        col = name if name in raw.index else None
        if col is None:   # one-hot column: 1 = this category, 0 = not
            shown.append("Yes" if float(z) > 0.5 else "No")
        else:
            v = raw[col]
            if col in LABELS and col != "Course":
                v = LABELS[col].get(int(v), v)
            shown.append(round(float(v), 2) if isinstance(v, (int, float, np.number)) else v)

    expl = shap.Explanation(values=sv.values, base_values=sv.base_values,
                            data=np.array(shown, dtype=object),
                            feature_names=[pretty(n) for n in art["feature_names"]])
    fig = plt.figure()
    shap.plots.waterfall(expl, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.5)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    st.caption(
        f"The plot starts from the average dropout probability of the training students "
        f"(**{float(sv.base_values):.2f}**) and adds each feature's contribution until it reaches this "
        f"student's probability (**{p_drop:.2f}**). Red bars raise the risk, blue bars lower it. "
        "Values next to feature names are the student's original values.")

    order = np.argsort(sv.values)
    up = [i for i in order[::-1] if sv.values[i] > 0.005][:3]
    down = [i for i in order if sv.values[i] < -0.005][:3]
    st.markdown("**In plain words**")
    if up:
        st.markdown("Raises the dropout risk most: " + "; ".join(
            f"*{pretty(art['feature_names'][i])}* (+{sv.values[i]:.2f})" for i in up) + ".")
    if down:
        st.markdown("Lowers the dropout risk most: " + "; ".join(
            f"*{pretty(art['feature_names'][i])}* ({sv.values[i]:.2f})" for i in down) + ".")
