# Titanic Survival Predictor (Streamlit)

A small interactive web app that loads a trained scikit-learn decision tree and shows the estimated
chance of survival for a Titanic passenger. Built for InternCircle Project 05.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (inputs, prediction, friendly error messages) |
| `train_model.py` | Trains the model and saves `model.joblib` + a matching `requirements.txt` |
| `model.joblib` | The saved model (created by `train_model.py`) |
| `requirements.txt` | Packages needed to run the app |

## Run it on your computer
```bash
pip install -r requirements.txt seaborn
python train_model.py        # creates model.joblib
streamlit run app.py
```

## How it works
- The model is a decision tree (max depth 4) trained on Titanic passengers with a known age.
- Features, in this exact order: `pclass`, `sex` (female = 1), `age`, `fare`.
- `app.py` loads the model once with `@st.cache_resource`, builds a one-row table in the same column order,
  and shows the probability from `predict_proba`.
- Missing model file, a model saved with another scikit-learn version, or invalid input all show
  friendly messages instead of an error trace.

## Limitations
Small, historical dataset; passengers with missing age were left out of training; only four features are used.
The app shows patterns in old data, not causes, and is an educational example, not advice.
