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


def _random_fraction(ratings: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    """Her kullanıcının satırlarından rastgele ceil(n·fraction) tanesi için True (en az 1)."""
    rng = np.random.default_rng(seed)
    key = rng.random(len(ratings))
    order = ratings.assign(_key=key).sort_values(["user_id", "_key"], kind="stable")
    g = order.groupby("user_id", sort=False)
    n = g["_key"].transform("size")
    mask = g.cumcount() < np.ceil(n * fraction - 1e-9)
    return mask.reindex(ratings.index).to_numpy()


def random_split(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Kitap (§7): zaman damgası yok; kullanıcı bazlı rastgele %20 test, kalanın %10'u doğrulama.

    Tek puanlı kullanıcının puanı teste gider (train'i boş kalır); bu kullanıcılar
    değerlendirmeye girmez, çünkü değerlendirme kitlesi train'deki SVD kullanıcılarıdır.
    """
    test_mask = _random_fraction(ratings, config.TEST_FRACTION, config.SEED)
    rest, test = ratings[~test_mask], ratings[test_mask]
    # VARSAYIM: §7 kitapta doğrulama ayrımını belirtmiyor; testle aynı biçimde rastgele ayrılır.
    val_mask = _random_fraction(rest, config.VALIDATION_FRACTION, config.SEED + 1)
    return rest[~val_mask], rest[val_mask], test
