from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"

DEFAULT_PROFILE = {
    "seed": 20260314,
    "max_hours": 8,
    "workers": 1,
    "repetitions": 1,
    "ticket_limit": 20,
}


def load_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = path or (CONFIG_DIR / "profiles.yaml")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def load_grid(path: Path | None = None) -> dict[str, Any]:
    path = path or (CONFIG_DIR / "parameters.yaml")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merge_profile(name: str, profiles: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    profiles = profiles or load_profiles()
    if name not in profiles:
        raise KeyError(f"Profil inconnu: {name}")
    result = copy.deepcopy(DEFAULT_PROFILE)
    result.update(copy.deepcopy(profiles[name]))
    return result


def env_snapshot() -> dict[str, str]:
    names = (
        "ROUTAGE_STRATEGIE", "VECTOR_CANDIDATES", "COS_PLANCHER", "SEUIL_HAUT", "SEUIL_DIRECT",
        "SEUIL_DIRECT_COS", "SEUIL_ADAPTATION", "RERANK_CALIB_A", "RERANK_CALIB_B", "RERANK_SORTIE",
        "ADAPTATION_SOURCES", "ADAPTATION_MODELE", "GENERATION_STRATEGIE", "LLM_MAX_ITER", "LLM_TEMPERATURE",
        "BEST_OF_N", "SELECTION_MODELE", "GUIDEE_VERIFICATION", "GENERATION_INCERTAINE", "PRETRAITEMENT_MODE",
        "WEB_JUGE_MODE", "GENERATION_MAX_TOKENS", "REPONSE_BUDGET_S", "NON_CONVERGE_ACTION",
        "WEB_ACTIF", "WEB_SEARCH_URL", "WEB_DOMAINES", "CLARIFICATION_MAX", "MAX_TENTATIVES",
        "CONVERSATION_MAX_TOURS", "PIPELINE_WORKERS", "RERANK_TIMEOUT", "RECHERCHE_RETRIES", "LLM_RETRIES",
        "GLPI_POLL_INTERVAL", "EMBED_TIMEOUT", "JUGE_2_URL", "JUGE_2_MODEL", "BANC_TEST_GLPI_REEL",
        "PREPROCESS_LLM_ENABLED", "BANC_TEST_LOAD_TIMEOUT_SECONDS",
        "MASQUER_IP", "MASQUER_MAC", "PIPELINE_DB", "QDRANT_URL",
        "QDRANT_COLLECTION", "EMBED_URL", "EMBED_MODEL",
        "GENERATION_LLM_URL", "GENERATION_LLM_BASE_URL", "GENERATION_LLM_MODEL",
        "SMALL_LLM_URL", "SMALL_LLM_BASE_URL", "SMALL_LLM_MODEL",
        "LLM_URL", "LLM_BASE_URL", "LLM_MODEL", "PREPROCESS_LLM_MODEL",
        "RERANK_URL",
        "RERANK_MODEL", "JUGE_URL", "JUGE_MODEL", "JUGE_RESERVE_REQUETES",
        "JUGE_MAX_PAR_JOUR", "JUGE_ATTENTE_MAX_S", "JUGE_MAX_RPM", "JUGE_MAX_TPM",
        "JUGE_MAX_TOKENS", "JUGE_MAX_RETRIES", "JUGE_RETRY_MAX_S", "JUGE_CONNECT_TIMEOUT_S",
        "JUGE_TIMEOUT_S", "TEST_ALLOWED_HOSTS",
        "GLPI_URL", "GLPI_AUTH_MODE", "GLPI_PAGE_SIZE", "HTTP_TIMEOUT",
        "LLM_TIMEOUT", "HTTP_RETRIES", "RETRY_DELAY", "LOG_LEVEL",
        "BANC_TEST_GLPI_TICKET_ID", "BANC_TEST_GLPI_LIVE", "BANC_TEST_GLPI_PREFIX",
    )
    return {name: os.getenv(name, "") for name in names}
