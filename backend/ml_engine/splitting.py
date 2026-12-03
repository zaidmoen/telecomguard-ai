"""TG-05: make a reproducible, stratified 70/30 train/test split."""

from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from ml_engine.data_loader import LoadedDataset

RANDOM_STATE = 42
TEST_SIZE = 0.30


class DatasetSplit(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_dataset(dataset: LoadedDataset) -> DatasetSplit:
    """Split raw features and labels together, stratifying on the target.

    Preprocessing is not fitted here. Train and tune only on the training
    partition, then use the held-out partition for final evaluation.
    """
    if not dataset.features.index.equals(dataset.target.index):
        raise ValueError("Feature and target indices must match before splitting.")

    return DatasetSplit(*train_test_split(
        dataset.features,
        dataset.target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataset.target,
    ))
