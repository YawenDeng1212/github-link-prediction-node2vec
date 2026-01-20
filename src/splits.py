import numpy as np
from sklearn.model_selection import train_test_split


def make_splits(labels, labeled_mask, train_ratio, val_ratio, test_ratio, seed):
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.")

    labeled_idx = np.where(labeled_mask)[0]
    y = labels[labeled_idx]

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        labeled_idx,
        y,
        test_size=1.0 - train_ratio,
        random_state=seed,
        stratify=y,
    )

    val_size = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx, _, _ = train_test_split(
        temp_idx,
        y_temp,
        test_size=1.0 - val_size,
        random_state=seed,
        stratify=y_temp,
    )

    return {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }
