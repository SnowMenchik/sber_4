"""Сквозное логирование решений агентов (T1-06).

Одна JSON-строка на вызов узла в `logs/agents.jsonl`; все записи одного прогона заявки/вопроса
связаны общим `trace_id` (он же показывается в демо и UI). Файл в .gitignore — ротации нет,
учебный проект. Секреты и сырые значения заявки в лог не попадают: ключи вроде *credential*/*token*
маскируются, длинные тексты обрезаются, ядро логирует только имена признаков.

    from src.logging import log_agent_call, read_trace
    log_agent_call(trace_id, node="explainer", model=..., prompt_version=..., input={...}, output={...}, latency_ms=...)
    read_trace(trace_id)  → список записей прогона

Путь можно переопределить переменной окружения AGENTS_LOG (тесты пишут во временный файл).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = ROOT / "logs" / "agents.jsonl"
ENV_LOG_PATH = "AGENTS_LOG"
_MAX_TEXT = 500
_MAX_LIST = 50
_SECRET_KEY = re.compile(r"(?i)(credential|secret|password|token|authorization|api[_-]?key|\bkey\b)")
_lock = threading.Lock()
log = logging.getLogger("agents.trace")


def log_path() -> Path:
    override = os.environ.get(ENV_LOG_PATH)
    return Path(override) if override else DEFAULT_LOG_PATH


def _redact(value: Any) -> Any:
    """Маскирует секреты по имени ключа, обрезает длинные строки и списки — в логе не должно быть лишнего."""
    if isinstance(value, dict):
        return {str(k): ("***" if _SECRET_KEY.search(str(k)) else _redact(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in list(value)[:_MAX_LIST]]
    if isinstance(value, str):
        return value if len(value) <= _MAX_TEXT else value[:_MAX_TEXT] + "…"
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    return _redact(str(value))


def log_agent_call(trace_id: str, node: str, model: str | None = None, prompt_version: str | None = None,
                   input: Any = None, output: Any = None, latency_ms: float | None = None,
                   tokens: int | None = None, **extra: Any) -> dict[str, Any]:
    """Дописывает JSON-строку с данными о вызове узла. Никогда не бросает исключений (лог не должен ронять прогон)."""
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "trace_id": trace_id,
        "node": node,
        "model": model,
        "prompt_version": prompt_version,
        "input": _redact(input),
        "output": _redact(output),
        "latency_ms": round(latency_ms, 3) if isinstance(latency_ms, (int, float)) else None,
        "tokens": tokens,
    }
    record.update(_redact(extra))
    path = log_path()
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError as e:
        log.warning("лог агентов не записан (%s): %s", path, e)
    return record


def read_trace(trace_id: str, path: Path | None = None) -> list[dict[str, Any]]:
    """Все записи одного прогона (по trace_id) — для блока «Технические детали» и тестов."""
    p = path or log_path()
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("trace_id") == trace_id:
                out.append(rec)
    return out


__all__ = ["DEFAULT_LOG_PATH", "ENV_LOG_PATH", "log_path", "log_agent_call", "read_trace"]
