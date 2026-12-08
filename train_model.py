"""Train the Week 3 best model (tuned Gradient Boosting) and save everything the app needs.

Reproduces the Week 3 notebook exactly: same split, same 5-fold StratifiedKFold,
same RandomizedSearchCV (n_iter=20, random_state=42) with balanced sample weights.

Usage:  python train_model.py            # full search (~3 min), identical to the notebook
        python train_model.py --fast     # skip the search, use the notebook's best parameters
Output: model.joblib  (pipeline + SHAP background + metadata for the app)
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

from pipeline_utils import RANDOM_STATE, build_pipeline

HERE = Path(__file__).parent
FAST = "--fast" in sys.argv

df = pd.read_csv(HERE / "data.csv", sep=";")
df.columns = df.columns.str.strip()
X = df.drop(columns="Target")
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["Target"])
CLASSES = list(label_encoder.classes_)                      # Dropout, Enrolled, Graduate

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
weights = compute_sample_weight("balanced", y_train)

pipe = build_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE), X.columns)
if FAST:
    # Best parameters reported in the Week 3 notebook (rounded to 4 decimals)
    pipe.set_params(model__learning_rate=0.0472, model__max_depth=4, model__min_samples_leaf=19,
                    model__n_estimators=154, model__subsample=0.9933)
    pipe.fit(X_train, y_train, model__sample_weight=weights)
    best, cv_f1 = pipe, None
else:
    gb_params = {
        "model__n_estimators": randint(100, 400),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": randint(2, 6),
        "model__subsample": uniform(0.6, 0.4),
        "model__min_samples_leaf": randint(1, 20),
    }
    search = RandomizedSearchCV(pipe, gb_params, n_iter=20, cv=cv, scoring="f1_macro",
                                random_state=RANDOM_STATE, n_jobs=-1)
    t0 = time.time()
    search.fit(X_train, y_train, model__sample_weight=weights)
    print(f"Search done in {time.time() - t0:.0f} s, CV macro-F1 = {search.best_score_:.4f}")
    print("Best parameters:", search.best_params_)
    best, cv_f1 = search.best_estimator_, float(search.best_score_)

test_f1 = f1_score(y_test, best.predict(X_test), average="macro")
print(f"Test macro-F1 = {test_f1:.4f}")

# SHAP background: same 100 training students as in the notebook
prep = best[:-1]
feature_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
Xt_train = pd.DataFrame(prep.transform(X_train), columns=feature_names)
background = shap.sample(Xt_train, 100, random_state=RANDOM_STATE)

# Two demo students from the notebook's waterfall plots (Section 7.2 / 7.3)
DROPOUT, GRADUATE = CLASSES.index("Dropout"), CLASSES.index("Graduate")
pred, proba = best.predict(X_test), best.predict_proba(X_test)
correct = np.where((y_test == DROPOUT) & (pred == DROPOUT))[0]
wrong = np.where((y_test == DROPOUT) & (pred == GRADUATE))[0]
examples = {
    "High-risk student (correctly flagged dropout)": X_test.iloc[correct[np.argmax(proba[correct, DROPOUT])]],
    "Successful-looking student who dropped out (missed)": X_test.iloc[wrong[np.argmin(proba[wrong, DROPOUT])]],
}
graduates = np.where((y_test == GRADUATE) & (pred == GRADUATE))[0]
examples["Typical graduate"] = X_test.iloc[graduates[np.argmax(proba[graduates, GRADUATE])]]

defaults = {c: (X_train[c].mode()[0] if X_train[c].nunique() < 50 else float(X_train[c].median()))
            for c in X.columns}
categories = {c: sorted(X[c].unique().tolist()) for c in X.columns if X[c].nunique() < 50}

joblib.dump({
    "pipeline": best,
    "classes": CLASSES,
    "columns": list(X.columns),
    "feature_names": feature_names,
    "background": background,
    "defaults": defaults,
    "categories": categories,
    "examples": {k: v.to_dict() for k, v in examples.items()},
    "metrics": {"cv_macro_f1": cv_f1 if cv_f1 is not None else 0.7164, "test_macro_f1": float(test_f1)},
}, HERE / "model.joblib", compress=3)
print("Saved", HERE / "model.joblib")
