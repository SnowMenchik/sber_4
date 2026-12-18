"""Кэш ответов агентов для демо (T1-09).

Зачем: на защите сеть может быть плохой, а живая LLM — медленной. С `DEMO_CACHE=1` узлы explainer / auditor /
answer / guard не ходят в LLM, а берут готовый результат из `cache/llm_cache.json`; на реальных вызовах кэш
накапливается сам, а `scripts/warm_cache.py` прогревает его заранее на демо-заявках и типовых вопросах.

Ключ — хэш (узел + версия промпта + вход узла). Кэшируются только настоящие ответы LLM (не шаблоны fallback),
поэтому испорченный прогрев в кэш не попадает. Файл — обычный JSON, его можно (и нужно) закоммитить после прогрева,
чтобы он приехал на демо-машину вместе с репозиторием.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("agents.cache")


class NodeCache:
    """Файл cache/llm_cache.json: {key: {"node", "prompt", "input", "result", "created"}}. Один экземпляр на процесс."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._data: dict[str, dict[str, Any]] | None = None
        self.hits = 0
        self.misses = 0

    # ── файл ──
    def _load(self) -> dict[str, dict[str, Any]]:
        if self._data is None:
            data: Any = {}
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    log.warning("кэш %s не читается (%s) — начинаю с пустого", self.path, e)
            self._data = data if isinstance(data, dict) else {}
        return self._data

    def _save(self) -> None:
        data = self._load()                       # гарантируем dict (flush пустого кэша не должен писать null)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    # ── ключ ──
    @staticmethod
    def key(node: str, prompt: str, payload: dict[str, Any]) -> str:
        blob = json.dumps({"node": node, "prompt": prompt, "input": payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]

    # ── доступ ──
    def get(self, node: str, prompt: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        entry = self._load().get(self.key(node, prompt, payload))
        if entry is None:
            self.misses += 1
            return None
        self.hits += 1
        log.info("кэш: попадание %s/%s", node, prompt)
        return entry["result"]

    def put(self, node: str, prompt: str, payload: dict[str, Any], result: dict[str, Any]) -> None:
        import time
        data = self._load()
        data[self.key(node, prompt, payload)] = {
            "node": node, "prompt": prompt, "input": payload, "result": result, "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        try:
            self._save()
        except OSError as e:
            log.warning("кэш не записан: %s", e)

    def flush(self) -> None:
        """Записывает файл, даже если он пустой (прогрев без LLM должен оставить файл на месте)."""
        try:
            self._save()
        except OSError as e:
            log.warning("кэш не записан: %s", e)

    def __len__(self) -> int:
        return len(self._load())

    def stats(self) -> str:
        return f"записей {len(self)}, попаданий {self.hits}, промахов {self.misses}"


__all__ = ["NodeCache"]  # noqa
