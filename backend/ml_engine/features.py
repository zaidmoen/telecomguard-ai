"""Stateless, row-wise feature engineering for the Telco churn schema.

Every derived value is computed from a single customer's own columns. Nothing is
learned from other rows, so the transformer can sit at the front of a pipeline
without leaking information between training folds, validation folds or the
held-out test set. It is applied identically during training and prediction.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Add-on services that are only available with an internet subscription.
PROTECTION_COLUMNS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
STREAMING_COLUMNS = ["StreamingTV", "StreamingMovies"]
SERVICE_COLUMNS = ["PhoneService", "MultipleLines", *PROTECTION_COLUMNS, *STREAMING_COLUMNS]

NUMERIC_FEATURES = ["AvgMonthlyCharges", "ChargeDelta", "ServiceCount", "ProtectionCount"]
CATEGORICAL_FEATURES = ["AutoPayment"]
REQUIRED_COLUMNS = {"tenure", "MonthlyCharges", "TotalCharges", "PaymentMethod", *SERVICE_COLUMNS}


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain features and clean two known data issues.

    1. TotalCharges is blank only for brand-new customers (tenure = 0), who have
       not been billed yet. Their true value is 0, so it is set to 0 instead of
       being imputed with the training median later.
    2. "No internet service" / "No phone service" repeat what InternetService and
       PhoneService already say; they are collapsed to "No" so one-hot encoding
       does not create six copies of the same column.
    3. New columns:
       - AvgMonthlyCharges: TotalCharges / tenure (historic average bill).
       - ChargeDelta: current MonthlyCharges minus that average (recent price rise).
       - ServiceCount / ProtectionCount: how many services the customer uses.
       - AutoPayment: whether the payment method is automatic.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        frame = X.copy()
        if not self.enabled:
            return frame
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise ValueError(f"Feature engineering needs columns: {sorted(missing)}")

        tenure = frame["tenure"].astype(float)
        monthly = frame["MonthlyCharges"].astype(float)
        total = frame["TotalCharges"].astype(float)
        total = total.where(~(total.isna() & (tenure == 0)), 0.0)
        frame["TotalCharges"] = total

        for column in SERVICE_COLUMNS:
            frame[column] = frame[column].replace(
                {"No internet service": "No", "No phone service": "No"}
            )

        average = np.where(tenure > 0, total / tenure.where(tenure > 0, 1), monthly)
        frame["AvgMonthlyCharges"] = average
        frame["ChargeDelta"] = monthly - average
        frame["ServiceCount"] = (frame[SERVICE_COLUMNS] == "Yes").sum(axis=1).astype(float)
        frame["ProtectionCount"] = (frame[PROTECTION_COLUMNS] == "Yes").sum(axis=1).astype(float)
        frame["AutoPayment"] = np.where(
            frame["PaymentMethod"].astype(str).str.contains("automatic"), "Yes", "No"
        )
        return frame

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None else input_features)
        if self.enabled:
            names += NUMERIC_FEATURES + CATEGORICAL_FEATURES
        return np.asarray(names, dtype=object)


def engineered_feature_lists(numeric: list, categorical: list, enabled: bool = True):
    """Column lists the preprocessor should expect after feature engineering."""
    if not enabled:
        return list(numeric), list(categorical)
    return list(numeric) + NUMERIC_FEATURES, list(categorical) + CATEGORICAL_FEATURES


def is_supported(features: pd.DataFrame) -> bool:
    return REQUIRED_COLUMNS.issubset(features.columns)
