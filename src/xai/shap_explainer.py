"""SHAP-модуль (T2-06): объясняет решение скоринговой модели.

Контракт с узлом core (src/agents/core.py -> RealBackend):
    explain_application(application: dict) -> Explanation
где Explanation имеет поля
    proba, decision (Verdict), baseline_proba, model_version,
    reasons = [feature_code, feature_ru, category, direction (Direction), shap_value, value]

Всё настраивается через configs/model.yaml (model_path, metadata_path, decision_threshold, top_k)
и подхватывается автоматически: ничего вызывать вручную перед explain_application не нужно.

Поддерживается:
  * одиночная модель или sklearn Pipeline (препроцессинг + модель);
  * линейные модели (LogisticRegression и т.п.) - точные SHAP-значения, пакет shap не нужен;
  * древесные модели (XGBoost, LightGBM, sklearn-леса и бустинги) - через shap.TreeExplainer.

Если файла модели нет, импорт модуля бросает ImportError. Тогда core в режиме backend: auto
сам остаётся на заглушке, и демо не ломается.

Необязательные файлы рядом с моделью:
  * models/background.parquet|csv - выборка из train (сырые признаки), нужна для точного baseline
    у линейной модели без StandardScaler;
  * configs/features.yaml - {feature_code: {ru: "...", category: "..."}} вместо встроенного справочника.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

from src.agents.state import Direction, Verdict

try:  # shap нужен только для древесных моделей
    import shap  # type: ignore
except ImportError:  # pragma: no cover
    shap = None

log = logging.getLogger("xai.shap")

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "model.yaml"
FEATURES_PATH = ROOT / "configs" / "features.yaml"

DEFAULT_CONFIG: dict[str, Any] = {
    "model_path": "models/model.joblib",
    "metadata_path": "models/metadata.json",
    "decision_threshold": 0.5,
    "top_k": 3,
}

# ───────────────────────── справочник признаков ─────────────────────────
# Give Me Some Credit. Ключ - имя признака в нижнем регистре без знаков, поэтому
# подходят и NumberOfTimes90DaysLate, и number_of_times_90_days_late.
# Категории должны совпадать с теми, которыми пользуются роли 3 и 4 (проверьте по docs/specs).
_FEATURE_META: dict[str, tuple[str, str]] = {
    "revolvingutilizationofunsecuredlines": ("Использование кредитных лимитов", "Долговая нагрузка"),
    "debtratio": ("Отношение долга к доходу", "Долговая нагрузка"),
    "numberoftime3059dayspastduenotworse": ("Просрочки 30-59 дней", "Просрочки"),
    "numberoftime6089dayspastduenotworse": ("Просрочки 60-89 дней", "Просрочки"),
    "numberoftimes90dayslate": ("Просрочки 90+ дней", "Просрочки"),
    "monthlyincome": ("Ежемесячный доход", "Доход"),
    "age": ("Возраст", "Возраст"),
    "numberofopencreditlinesandloans": ("Число открытых кредитов", "Кредитная история"),
    "numberrealestateloansorlines": ("Ипотечные и залоговые кредиты", "Кредитная история"),
    "numberofdependents": ("Число иждивенцев", "Семья"),
}


def _norm(code: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(code).lower())


# ───────────────────────── результат ─────────────────────────
@dataclass
class Reason:
    feature_code: str
    feature_ru: str
    category: str
    direction: Direction
    shap_value: float
    value: float | None


@dataclass
class Explanation:
    proba: float
    decision: Verdict
    baseline_proba: float
    model_version: str
    reasons: list[Reason] = field(default_factory=list)


# ───────────────────────── конфиг ─────────────────────────
def load_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    p = Path(path) if path else CONFIG_PATH
    if p.exists():
        import yaml

        with open(p, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg.update({k: v for k, v in data.items() if k in cfg})
    return cfg


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _load_feature_meta(path: Path = FEATURES_PATH) -> dict[str, tuple[str, str]]:
    meta = dict(_FEATURE_META)
    if path.exists():
        import yaml

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for code, v in data.items():
            meta[_norm(code)] = (str(v.get("ru", code)), str(v.get("category", "Прочее")))
    return meta


# ───────────────────────── вспомогательное ─────────────────────────
def _split(model: Any) -> tuple[Any | None, Any]:
    """(препроцессинг, финальная модель). Для Pipeline препроцессинг - все шаги кроме последнего."""
    if hasattr(model, "steps") and len(model.steps) > 1:
        return model[:-1], model.steps[-1][1]
    if hasattr(model, "steps"):
        return None, model.steps[-1][1]
    return None, model


def _is_linear(est: Any) -> bool:
    coef = getattr(est, "coef_", None)
    return coef is not None and hasattr(est, "intercept_") and np.atleast_2d(coef).shape[0] == 1


def _as_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _opt_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _positive_class(sv: Any) -> np.ndarray:
    """Разные версии shap по-разному отдают бинарную классификацию."""
    if isinstance(sv, list):  # старый формат: список по классам
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, features, classes)
        sv = sv[..., 1] if sv.shape[-1] > 1 else sv[..., 0]
    return sv[0]


# ───────────────────────── движок ─────────────────────────
class ShapEngine:
    def __init__(
        self,
        model: Any,
        *,
        threshold: float = 0.5,
        top_k: int = 3,
        model_version: str = "unknown",
        columns: list[str] | None = None,
        baseline_proba: float | None = None,
        background: pd.DataFrame | None = None,
        feature_meta: Mapping[str, tuple[str, str]] | None = None,
    ):
        self.model = model
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.model_version = model_version
        self.baseline_proba = baseline_proba   # из models/metadata.json: средний прогноз на train (≈ 6.7 % дефолтов);
        self.meta = dict(feature_meta) if feature_meta is not None else _load_feature_meta()
        self.pre, self.est = _split(model)

        cols = columns or list(getattr(model, "feature_names_in_", []) or [])
        self.columns: list[str] | None = [str(c) for c in cols] or None

        self._tree = None
        if _is_linear(self.est):
            self._coef = np.asarray(self.est.coef_, dtype=float).reshape(-1)
            self._intercept = float(np.ravel(self.est.intercept_)[0])
            self._mean = self._background_mean(background)
        else:
            if shap is None:
                raise ImportError("Для древесных моделей нужен пакет shap: pip install shap")
            self._tree = shap.TreeExplainer(self.est)

    # --- подготовка данных ---
    def _background_mean(self, background: pd.DataFrame | None) -> np.ndarray:
        if background is not None:
            return self._transform(background).to_numpy(dtype=float).mean(axis=0)
        last = type(self.pre.steps[-1][1]).__name__ if self.pre is not None else ""
        if last != "StandardScaler":
            log.warning("нет background и последний шаг препроцессинга не StandardScaler: "
                        "baseline считаю от нулевых признаков. Положите models/background.parquet")
        # после StandardScaler среднее по train равно 0, и baseline получается точным
        return np.zeros(len(self._coef))

    def _transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        if self.pre is None:
            return raw.reset_index(drop=True)
        xt = self.pre.transform(raw)
        if sparse.issparse(xt):
            xt = xt.toarray()
        xt = np.asarray(xt, dtype=float)
        try:
            names = [str(n) for n in self.pre.get_feature_names_out()]
        except Exception:  # noqa: BLE001
            names = list(raw.columns) if xt.shape[1] == raw.shape[1] else [f"x{i}" for i in range(xt.shape[1])]
        return pd.DataFrame(xt, columns=names)

    def _raw_frame(self, application: Mapping[str, Any]) -> pd.DataFrame:
        cols = self.columns or list(application)
        return pd.DataFrame([{c: application.get(c, np.nan) for c in cols}], columns=cols)

    # --- SHAP ---
    def _shap(self, x: pd.DataFrame) -> tuple[np.ndarray, float]:
        """(вклады признаков, baseline_proba)."""
        if self._tree is None:
            values = self._coef * (x.to_numpy(dtype=float)[0] - self._mean)
            return values, float(expit(self._intercept + self._coef @ self._mean))

        values = _positive_class(self._tree.shap_values(x))
        ev = np.atleast_1d(self._tree.expected_value)
        ev = float(ev[1] if len(ev) > 1 else ev[0])
        # бустинги считают в log-odds, леса - в вероятностях: определяем по сходимости
        est_proba = float(self.est.predict_proba(x)[0, 1])
        raw = ev + float(values.sum())
        if abs(raw - est_proba) < 1e-2:
            return values, ev
        if abs(expit(raw) - est_proba) >= 1e-2:
            log.warning("SHAP не сходится с predict_proba (%.4f vs %.4f), считаю значения log-odds", raw, est_proba)
        return values, float(expit(ev))

    def contributions(self, application: Mapping[str, Any]) -> tuple[float, float, list[str], np.ndarray]:
        raw = self._raw_frame(application)
        proba = float(self.model.predict_proba(raw)[0, 1])
        x = self._transform(raw)
        values, baseline = self._shap(x)
        self._last_x = x
        return proba, baseline, list(x.columns), values

    def explain(self, application: Mapping[str, Any]) -> Explanation:
        proba, baseline, names, values = self.contributions(application)
        x = self._last_x
        reasons: list[Reason] = []
        for i in np.argsort(-np.abs(values))[: self.top_k]:
            code = names[i]
            base = code.split("__", 1)[-1]  # убираем префикс ColumnTransformer: num__age -> age
            ru, category = self.meta.get(_norm(base), (base, "Прочее"))
            value = _as_float(application.get(base, application.get(code)))
            if value is None:
                value = _as_float(x.iloc[0, i])
            reasons.append(Reason(
                feature_code=base,
                feature_ru=ru,
                category=category,
                direction=Direction.increases_risk if values[i] > 0 else Direction.decreases_risk,
                shap_value=float(values[i]),
                value=value,
            ))
        return Explanation(
            proba=proba,
            decision=Verdict.declined if proba >= self.threshold else Verdict.approved,
            baseline_proba=float(self.baseline_proba) if self.baseline_proba is not None else float(baseline),
            model_version=self.model_version,
            reasons=reasons,
        )


# ───────────────────────── загрузка и публичный API ─────────────────────────
def _assert_model_available(config_path: Path | str | None = None) -> None:
    if os.environ.get("XAI_SKIP_MODEL_CHECK"):
        return
    path = _resolve(load_config(config_path)["model_path"])
    if not path.exists():
        raise ImportError(f"модель {path} не найдена: backend остаётся на заглушке")


def load_engine(config_path: Path | str | None = None) -> ShapEngine:
    import joblib

    cfg = load_config(config_path)
    model = joblib.load(_resolve(cfg["model_path"]))

    meta_path = _resolve(cfg["metadata_path"])
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    version = str(metadata.get("model_version") or metadata.get("version") or "unknown")

    background = None
    for name in ("background.parquet", "background.csv"):
        p = _resolve(cfg["model_path"]).parent / name
        if p.exists():
            try:
                background = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            except Exception as e:  # noqa: BLE001
                log.warning("не удалось прочитать %s: %s", p, e)
            break

    return ShapEngine(
        model,
        threshold=cfg["decision_threshold"],
        top_k=cfg["top_k"],
        model_version=version,
        columns=metadata.get("features"),
        background=background,
        baseline_proba=_opt_float(metadata.get("baseline_proba")),
    )


_ENGINE: ShapEngine | None = None


def get_engine(reload: bool = False) -> ShapEngine:
    """Модель грузится один раз на процесс."""
    global _ENGINE
    if _ENGINE is None or reload:
        _ENGINE = load_engine()
    return _ENGINE


def set_engine(engine: ShapEngine | None) -> None:
    """Подмена движка (тесты, нестандартная загрузка модели)."""
    global _ENGINE
    _ENGINE = engine


def explain_application(application: dict[str, Any]) -> Explanation:
    return get_engine().explain(application)


_assert_model_available()
