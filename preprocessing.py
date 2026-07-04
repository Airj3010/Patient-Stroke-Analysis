"""
preprocessing.py
----------------
Reusable preprocessing pipeline for the Stroke Prediction dataset.

Usage:
    from src.preprocessing import load_data, build_preprocessor, split_and_preprocess
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

SEED = 42

NUMERIC_COLS = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
TARGET_COL = "stroke"
DROP_COLS = ["id"]


def load_data(filepath: str) -> pd.DataFrame:
    """Load the stroke dataset from a CSV file."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def get_feature_target(df: pd.DataFrame):
    """Separate features (X) and target (y), dropping ID column."""
    data = df.drop(columns=DROP_COLS, errors="ignore").copy()
    X = data.drop(columns=[TARGET_COL])
    y = data[TARGET_COL]
    return X, y


def split_data(X, y, val_size: float = 0.2, test_size: float = 0.2, seed: int = SEED):
    """
    Stratified 3-way split: train / validation / test.

    Default: 60% train, 20% val, 20% test.
    Stratification preserves the ~5% stroke rate in all splits.
    """
    # First split off test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=seed
    )
    # Then split the remainder into train / val
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        stratify=y_temp,
        random_state=seed
    )

    print(f"Split sizes  →  train: {len(X_train)}  |  val: {len(X_val)}  |  test: {len(X_test)}")
    print(f"Stroke rate  →  train: {y_train.mean():.3f}  |  val: {y_val.mean():.3f}  |  test: {y_test.mean():.3f}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(numeric_cols=None, categorical_cols=None):
    """
    Build a sklearn ColumnTransformer that:
      - Imputes missing BMI with the median
      - Scales numeric features with StandardScaler
      - One-hot encodes categorical features (unknown categories are ignored)

    IMPORTANT: Always call .fit_transform() on training data only,
    then .transform() on validation/test — prevents leakage.
    """
    if numeric_cols is None:
        numeric_cols = NUMERIC_COLS
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_COLS

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # fills missing BMI
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])
    return preprocessor


def split_and_preprocess(df: str | pd.DataFrame, filepath: str = None,
                         val_size=0.2, test_size=0.2, seed=SEED):
    """
    End-to-end convenience function:
      Load → split → preprocess → return numpy arrays + preprocessor.

    Returns
    -------
    X_train_p, X_val_p, X_test_p : np.ndarray (preprocessed)
    y_train, y_val, y_test        : pd.Series
    preprocessor                  : fitted ColumnTransformer
    """
    if isinstance(df, str):
        df = load_data(df)

    X, y = get_feature_target(df)

    # Detect column types dynamically (in case columns differ)
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(include="object").columns.tolist()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, val_size=val_size, test_size=test_size, seed=seed
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)

    # Fit on TRAIN only — no leakage
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p   = preprocessor.transform(X_val)
    X_test_p  = preprocessor.transform(X_test)

    print(f"Features after preprocessing: {X_train_p.shape[1]}")
    return X_train_p, X_val_p, X_test_p, y_train, y_val, y_test, preprocessor
