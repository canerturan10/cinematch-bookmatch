"""Eğitim/doğrulama/test ayrımı (CLAUDE.md §7). train_*.py ve evaluate.py aynı ayrımı kullanır."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml import config


def _last_fraction(ratings: pd.DataFrame, fraction: float) -> np.ndarray:
    """Her kullanıcının zamansal olarak son `fraction` oranındaki satırları için True."""
    order = ratings.sort_values(["user_id", "timestamp", "item_key"], kind="stable")
    g = order.groupby("user_id", sort=False)
    n = g["timestamp"].transform("size")
    n_last = np.ceil(n * fraction - 1e-9)  # en az 1
    mask = g.cumcount() >= n - n_last
    return mask.reindex(ratings.index).to_numpy()


def temporal_split(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, validation, test): son %20 test; kalanın son %10'u doğrulama."""
    test_mask = _last_fraction(ratings, config.TEST_FRACTION)
    rest, test = ratings[~test_mask], ratings[test_mask]
    # VARSAYIM: §7 filmde doğrulama ayrımının biçimini belirtmiyor; testle tutarlı olsun ve
    # gelecekten bilgi sızmasın diye doğrulama da kullanıcı bazlı zamansal ayrılır.
    val_mask = _last_fraction(rest, config.VALIDATION_FRACTION)
    return rest[~val_mask], rest[val_mask], test
