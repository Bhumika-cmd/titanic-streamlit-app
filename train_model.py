"""
Train the Titanic survival model and save it for the Streamlit app.

Run this ONCE (in Google Colab or on your computer):
    python train_model.py

It creates:
    model.joblib      - the trained model + the feature order + a few facts about it
    requirements.txt  - packages for deployment (scikit-learn is pinned to the version used here,
                        because a model saved with one version must be loaded with the same version)
"""
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# The order of these columns MUST be the same in training and in app.py
FEATURES = ["pclass", "sex", "age", "fare"]

# 1. Load and prepare the data (same steps as my Project 04 notebook)
df = sns.load_dataset("titanic")[["survived"] + FEATURES].dropna()
df["sex"] = (df["sex"] == "female").astype(int)          # female = 1, male = 0
X, y = df[FEATURES], df["survived"]

# 2. Split, so the accuracy we report comes from passengers the model never saw
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

test_acc = accuracy_score(y_test, model.predict(X_test))
baseline_acc = max(y_test.mean(), 1 - y_test.mean())

# 4. Save everything the app needs in one file
bundle = {
    "model": model,
    "features": FEATURES,
    "info": {
        "test_accuracy": float(test_acc),
        "baseline_accuracy": float(baseline_acc),
        "n_passengers": int(len(df)),
        "max_depth": 4,
        "importances": {f: float(v) for f, v in zip(FEATURES, model.feature_importances_)},
    },
}
joblib.dump(bundle, "model.joblib")

# 5. Write requirements.txt with the exact scikit-learn version used for training
with open("requirements.txt", "w") as f:
    f.write(f"streamlit\nscikit-learn=={sklearn.__version__}\npandas\nnumpy\njoblib\n")

print(f"Passengers used: {len(df)}  (train {len(X_train)}, test {len(X_test)})")
print(f"Baseline accuracy: {baseline_acc:.3f}")
print(f"Model test accuracy: {test_acc:.3f}")
print("Feature importances:", {f: round(float(v), 2) for f, v in zip(FEATURES, model.feature_importances_)})
print(f"Saved model.joblib and requirements.txt (scikit-learn {sklearn.__version__})")

# Optional: in Google Colab, download the two files to your computer
try:
    from google.colab import files
    files.download("model.joblib")
    files.download("requirements.txt")
except ImportError:
    pass
