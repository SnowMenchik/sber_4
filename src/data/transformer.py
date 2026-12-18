"""Sklearn-обёртка над препроцессингом роли 2 (TSKSBR_4-19 / T2-03) — чтобы модель лежала ОДНИМ объектом:
Pipeline([("preprocess", PreprocessTransformer(params)), ("model", HistGradientBoostingClassifier(...))]).

Зачем: узел core (src/xai/shap_explainer.py, роль 2) грузит из models/model.joblib либо оценщик, либо Pipeline
и сам разрезает Pipeline на «препроцессинг + финальная модель» — SHAP считается по финальной модели на
преобразованных строках, proba — по всему Pipeline. Без этой обёртки сырые значения заявки шли бы в модель
напрямую, минуя медианы/клиппинг из preprocess_params.

Параметры препроцессинга (медианы, пороги клиппинга, mean/std) — те, что посчитал fit_params на train;
они хранятся внутри объекта и едут в joblib вместе с моделью. Деревьям масштабирование не нужно (scale=False).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data.preprocess import FEATURES, preprocess


class PreprocessTransformer(BaseEstimator, TransformerMixin):
    """fit только помечает объект обученным (параметры уже посчитаны на train) — нужно для Pipeline и check_is_fitted."""

    def __init__(self, params: Mapping[str, Any] | None = None, scale: bool = False):
        self.params = params
        self.scale = scale

    def fit(self, X: pd.DataFrame, y: Any = None) -> PreprocessTransformer:
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Сырая заявка (DataFrame с кодами признаков) → DataFrame ровно с FEATURES в фиксированном порядке.
        Нет ключа = пропуск → медиана train. Отдаём DataFrame, а не ndarray: оценщик обучается и предсказывает
        с одними и теми же именами признаков — без предупреждений sklearn и с понятными именами в SHAP."""
        if X is None or len(X) == 0:
            return pd.DataFrame(np.empty((0, len(FEATURES))), columns=FEATURES)
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURES)
        missing = [c for c in FEATURES if c not in frame.columns]
        if missing:
            frame = frame.assign(**{c: np.nan for c in missing})
        return preprocess(frame, self.params, scale=self.scale)[FEATURES]

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(FEATURES)

    def __sklearn_is_fitted__(self) -> bool:
        return bool(getattr(self, "is_fitted_", False))
