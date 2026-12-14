from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    def __init__(self, root: Path, enabled: bool = True):
        self.root = root
        self.enabled = enabled
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps({"namespace": namespace, "payload": payload}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, namespace: str, payload: dict[str, Any]) -> Any:
        if not self.enabled:
            return None
        path = self.root / f"{namespace}-{self.key(namespace, payload)}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def put(self, namespace: str, payload: dict[str, Any], value: Any) -> None:
        if not self.enabled:
            return
        path = self.root / f"{namespace}-{self.key(namespace, payload)}.json"
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
