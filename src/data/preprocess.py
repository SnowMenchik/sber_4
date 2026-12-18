"""Препроцессинг (TSKSBR_4-19).

Датасет: Give Me Some Credit (10 признаков + таргет SeriousDlqin2yrs).

Шаги:
  1. age == 0 -> медиана возраста (по age > 0)
  2. пропуски (MonthlyIncome, NumberOfDependents и др.) -> медианы
  3. clip DebtRatio и NumberOfTimes90DaysLate по 99-му перцентилю
  4. стандартизация (mean/std)

Параметры (медианы, пороги, mean/std) считаются ОДИН раз на train
и сохраняются, чтобы preprocess_one давал тот же результат, что и preprocess.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

TARGET = "SeriousDlqin2yrs"

# Ровно 10 признаков в фиксированном порядке
FEATURES: list[str] = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

CLIP_COLS: list[str] = ["DebtRatio", "NumberOfTimes90DaysLate"]
CLIP_QUANTILE = 0.99


def _prepare(df: pd.DataFrame, params: Mapping[str, Any] | None) -> pd.DataFrame:
    """Приводит к 10 колонкам в нужном порядке, чинит age==0 и заполняет пропуски.

    Если params is None, медианы берутся из самого df (режим fit).
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Нет обязательных колонок: {missing}")

    x = df[FEATURES].astype(float).copy()  # копия: вход не мутируем

    # age == 0 -> NaN -> медиана
    x.loc[x["age"] == 0, "age"] = np.nan

    if params is None:
        medians = x.median()
    else:
        medians = pd.Series(params["medians"])
    x = x.fillna(medians)
    return x


def fit_params(df: pd.DataFrame) -> dict[str, Any]:
    """Считает медианы, пороги клиппинга и mean/std на train."""
    x = _prepare(df, None)
    medians = x.median()  # после заполнения те же значения, считаем явно
    # медианы считаем до заполнения, чтобы не смещать
    raw = df[FEATURES].astype(float).copy()
    raw.loc[raw["age"] == 0, "age"] = np.nan
    medians = raw.median()

    clips = {c: float(x[c].quantile(CLIP_QUANTILE)) for c in CLIP_COLS}
    for c, cap in clips.items():
        x[c] = x[c].clip(upper=cap)

    mean = x.mean()
    std = x.std(ddof=0).replace(0, 1.0)  # константный признак -> не делим на 0

    return {
        "features": FEATURES,
        "medians": {k: float(v) for k, v in medians.items()},
        "clips": clips,
        "mean": {k: float(v) for k, v in mean.items()},
        "std": {k: float(v) for k, v in std.items()},
    }


def preprocess(
    df: pd.DataFrame,
    params: Mapping[str, Any] | None = None,
    scale: bool = True,
) -> pd.DataFrame:
    """Препроцессинг датафрейма. Возвращает DataFrame ровно с FEATURES.

    params=None: параметры считаются по самому df (удобно для train/тестов).
    Для val/test/inference передавай params, посчитанные на train.
    """
    if params is None:
        params = fit_params(df)

    x = _prepare(df, params)
    for c, cap in params["clips"].items():
        x[c] = x[c].clip(upper=cap)

    if scale:
        mean = pd.Series(params["mean"])
        std = pd.Series(params["std"])
        x = (x - mean) / std
    return x[FEATURES]


def preprocess_one(
    record: Mapping[str, Any],
    params: Mapping[str, Any],
    scale: bool = True,
) -> pd.DataFrame:
    """Препроцессинг одной заявки (dict). Возвращает DataFrame 1 x 10.

    Отсутствующие ключи и None считаются пропусками.
    """
    row = {c: (np.nan if record.get(c) is None else record.get(c)) for c in FEATURES}
    return preprocess(pd.DataFrame([row]), params=params, scale=scale)


def save_params(params: Mapping[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")


def load_params(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
