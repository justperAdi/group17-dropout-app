"""Week 2 pipeline of Group 17, unchanged from the Week 3 notebook.

Kept in its own module so that the saved joblib pipeline can be loaded by the
Streamlit app (pickle needs `add_features` to be importable by name).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification",
           "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
BINARY = ["Daytime/evening attendance", "Displaced", "Debtor", "Tuition fees up to date",
          "Gender", "Scholarship holder", "International"]
REMOVED = ["Nacionality", "Educational special needs"]          # near-zero variance (Week 2)

ENGINEERED = ["pass_rate_1st", "pass_rate_2nd", "eval_success_1st", "eval_success_2nd", "grade_trend"]
LOG_COLS = ["Age at enrollment", "Application order",
            "Curricular units 1st sem (credited)", "Curricular units 2nd sem (credited)",
            "Curricular units 1st sem (without evaluations)", "Curricular units 2nd sem (without evaluations)"]


def numeric_columns(all_columns):
    return [c for c in all_columns if c not in NOMINAL + BINARY + REMOVED]


def add_features(X_df):
    X_new = X_df.copy()
    for s in ["1st", "2nd"]:
        enrolled = X_new[f"Curricular units {s} sem (enrolled)"]
        approved = X_new[f"Curricular units {s} sem (approved)"]
        evals = X_new[f"Curricular units {s} sem (evaluations)"]
        X_new[f"pass_rate_{s}"] = np.where(enrolled > 0, approved / enrolled.replace(0, 1), 0.0)
        X_new[f"eval_success_{s}"] = np.where(evals > 0, approved / evals.replace(0, 1), 0.0)
    X_new["grade_trend"] = X_new["Curricular units 2nd sem (grade)"] - X_new["Curricular units 1st sem (grade)"]
    return X_new[list(X_df.columns) + ENGINEERED]


def engineered_names(transformer, names_in):
    return list(names_in) + ENGINEERED


def build_pipeline(model, all_columns):
    numeric = numeric_columns(all_columns)
    return Pipeline([
        ("feature_engineering", FunctionTransformer(add_features, feature_names_out=engineered_names)),
        ("preprocessing", ColumnTransformer([
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)), NOMINAL),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    [c for c in numeric + ENGINEERED if c not in LOG_COLS]),
            ("log", make_pipeline(SimpleImputer(strategy="median"),
                                  FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                  StandardScaler()), LOG_COLS),
        ])),
        ("feature_selection", SelectKBest(f_classif, k=25)),
        ("model", model),
    ])
