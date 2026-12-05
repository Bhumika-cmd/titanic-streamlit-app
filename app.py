"""Titanic survival predictor: a small educational Streamlit app."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"
DEFAULT_FEATURES = ["pclass", "sex", "age", "fare"]     # must match train_model.py
LIMITS = {"age": (1, 80), "fare": (0, 500)}
CLASS_LABELS = {1: "1st class (upper)", 2: "2nd class (middle)", 3: "3rd class (lower)"}

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    """Load the saved model once, not on every click."""
    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict):                           # file made by train_model.py
        return saved["model"], saved.get("features", DEFAULT_FEATURES), saved.get("info", {})
    return saved, DEFAULT_FEATURES, {}                    # a plain model saved with joblib.dump(model, ...)


def validate(pclass, sex, age, fare):
    """Return a list of friendly messages; an empty list means the input is fine."""
    problems = []
    if pclass not in CLASS_LABELS:
        problems.append("Please choose a ticket class (1st, 2nd or 3rd).")
    if sex not in ("female", "male"):
        problems.append("Please choose female or male.")
    if not (LIMITS["age"][0] <= age <= LIMITS["age"][1]):
        problems.append(f"Age should be between {LIMITS['age'][0]} and {LIMITS['age'][1]} years.")
    if not (LIMITS["fare"][0] <= fare <= LIMITS["fare"][1]):
        problems.append(f"Fare should be between {LIMITS['fare'][0]} and {LIMITS['fare'][1]} pounds.")
    return problems


def build_row(pclass, sex, age, fare, features):
    """One-row table with the columns in exactly the same order as in training."""
    values = {"pclass": pclass, "sex": 1 if sex == "female" else 0, "age": age, "fare": fare}
    return pd.DataFrame([[values[f] for f in features]], columns=features)


# ---------- load the model (with friendly messages instead of error traces) ----------
try:
    model, FEATURES, info = load_model()
except FileNotFoundError:
    st.error("The model file (model.joblib) is missing. Run train_model.py first, "
             "then put model.joblib in the same folder as app.py.")
    st.stop()
except Exception:
    st.error("The model file could not be loaded. It may have been saved with a different "
             "scikit-learn version. Run train_model.py again and keep the scikit-learn version "
             "in requirements.txt.")
    st.stop()

# ---------- sidebar: what is this model? ----------
with st.sidebar:
    st.header("About this model")
    st.write("A small **decision tree** (scikit-learn) that learned from Titanic passengers "
             "whose age was recorded. It looks at ticket class, sex, age and fare.")
    if "test_accuracy" in info:
        st.metric("Accuracy on unseen passengers", f"{info['test_accuracy']:.0%}")
        if "baseline_accuracy" in info:
            st.caption(f"Always guessing the most common outcome would score {info['baseline_accuracy']:.0%}.")
    if info.get("importances"):
        st.write("**What the model pays attention to**")
        st.bar_chart(pd.Series(info["importances"]).sort_values())
    st.caption("No personal data is collected or stored by this app.")

# ---------- main page ----------
st.title("Would this passenger have survived?")
st.write("Describe a passenger and the model will estimate their chance of survival on the Titanic.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", list(CLASS_LABELS), format_func=lambda c: CLASS_LABELS[c])
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age (years)", LIMITS["age"][0], LIMITS["age"][1], 30)
    fare = st.slider("Fare paid (pounds)", LIMITS["fare"][0], LIMITS["fare"][1], 30, step=5)

if st.button("Predict survival chance", type="primary"):
    problems = validate(pclass, sex, age, fare)
    if problems:
        for p in problems:
            st.warning(p)
        st.stop()

    try:
        row = build_row(pclass, sex, age, fare, FEATURES)
        survived_col = list(model.classes_).index(1)
        chance = float(model.predict_proba(row)[0][survived_col])
    except Exception:
        st.error("Sorry, the prediction failed. Please change the inputs and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(chance)
    if chance >= 0.5:
        st.success("The model leans towards **survived** for this passenger.")
    else:
        st.info("The model leans towards **did not survive** for this passenger.")
    st.caption("How to read this: the model compares your passenger with similar passengers it has "
               "seen and reports the share of them who survived.")

st.divider()
st.caption("An educational example trained on a small, historical dataset (Titanic, 1912). "
           "It shows patterns in the past data, not what causes survival, and it is not advice.")
