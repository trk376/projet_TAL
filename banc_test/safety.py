from __future__ import annotations

import os
from urllib.parse import urlparse

PRODUCTION_COLLECTIONS = {"tickets_resolus"}


def allowed_glpi_hosts() -> set[str]:
    raw = os.getenv("TEST_ALLOWED_HOSTS", "localhost,127.0.0.1")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def validate_glpi_url(url: str, *, verbose_override: bool = False) -> None:
    host = (urlparse(url).hostname or "").lower()
    allowed = allowed_glpi_hosts()
    if host not in allowed and not verbose_override:
        raise PermissionError(
            f"Hôte GLPI '{host}' interdit. Ajoutez-le à TEST_ALLOWED_HOSTS ou utilisez "
            "explicitement --allow-external-test-hosts --yes."
        )


def validate_collection(name: str) -> None:
    if name in PRODUCTION_COLLECTIONS or not name.startswith("test_"):
        raise PermissionError(
            f"Collection refusée: '{name}'. Utilisez uniquement un nom commençant par test_, "
            "jamais tickets_resolus."
        )


def validate_collection_reset(name: str) -> None:
    validate_collection(name)
