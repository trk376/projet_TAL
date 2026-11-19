#!/usr/bin/env python3
"""Pipeline de réponse automatique GLPI ; les écritures distantes exigent --live."""

from __future__ import annotations

import argparse
import hashlib
import html
from html.parser import HTMLParser
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

import requests

try:
    from local_env import load_environment
except ModuleNotFoundError as exc:
    if exc.name == "dotenv":
        raise RuntimeError(
            "Dépendance python-dotenv absente ; installez les paquets avec "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    raise

load_environment()


# Seuils provisoires : les calibrer avec simtest.py avant production.
DB_PATH = os.getenv("PIPELINE_DB", "pipeline_glpi.sqlite3")
LOG_FILE = os.getenv("PIPELINE_LOG_FILE", "pipeline_glpi.log")
GLPI_URL = os.getenv(
    "GLPI_URL", "http://localhost:8081/apirest.php"
).rstrip("/")
GLPI_APP_TOKEN = os.getenv("GLPI_APP_TOKEN", os.getenv("APP_TOKEN", ""))
GLPI_USER_TOKEN = os.getenv("GLPI_USER_TOKEN", os.getenv("ADMIN_TOKEN", ""))
GLPI_USERNAME = os.getenv("GLPI_USERNAME", "")
GLPI_PASSWORD = os.getenv("GLPI_PASSWORD", "")
GLPI_AUTH_MODE = os.getenv("GLPI_AUTH_MODE", "auto").lower()
GLPI_POLL_INTERVAL = float(os.getenv("GLPI_POLL_INTERVAL", "60"))
GLPI_PAGE_SIZE = int(os.getenv("GLPI_PAGE_SIZE", "100"))
GLPI_AUTO_PREFIX = os.getenv(
    "GLPI_AUTO_PREFIX", "[Réponse générée automatiquement]\n\n"
)
GLPI_PRIVATE_PREFIX = os.getenv(
    "GLPI_PRIVATE_PREFIX", "[Brouillon automatique non validé]\n\n"
)
HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "15"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "180"))
HTTP_RETRIES = max(1, int(os.getenv("HTTP_RETRIES", "3")))
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "1.0"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "tickets_resolus")
EMBED_URL = os.getenv(
    "EMBED_URL", ""
).removesuffix("/v1/embeddings").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-multilingual-gemma2")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
LLM_URL = os.getenv(
    "LLM_URL", ""
)
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma3-4b-it")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", LLM_URL.removesuffix("/v1/chat/completions")
).rstrip("/")
RERANK_URL = os.getenv("RERANK_URL", "")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-gemma")
PREPROCESS_LLM_ENABLED = os.getenv("PREPROCESS_LLM_ENABLED", "1") == "1"
MAX_ITER = int(os.getenv("LLM_MAX_ITER", "3"))
SEUIL_HAUT = float(os.getenv("SEUIL_HAUT", "0.80"))
SEUIL_RERANK = float(os.getenv("SEUIL_RERANK", "0.75"))
VECTOR_CANDIDATES = 3
GLPI_NEW_STATUS = 1
GLPI_STATUS_FIELD = 12
LOG = logging.getLogger("pipeline_glpi")


def maintenant() -> str:
    return datetime.now(timezone.utc).isoformat()


def creer_base(path: str = DB_PATH) -> None:
    """Crée le journal local et la file de validation, sans données de ticket en clair dans les logs."""
    with sqlite3.connect(path) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS tickets_traites (
                ticket_id TEXT PRIMARY KEY,
                statut TEXT NOT NULL,
                etape TEXT NOT NULL,
                raison TEXT NOT NULL DEFAULT '',
                date_creation TEXT NOT NULL,
                date_modification TEXT NOT NULL
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS reponses_en_attente (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL UNIQUE,
                pb_nettoye TEXT NOT NULL,
                reponse TEXT NOT NULL,
                score REAL,
                nb_verifs INTEGER NOT NULL DEFAULT 0,
                duree_s REAL NOT NULL DEFAULT 0,
                tokens_generes INTEGER NOT NULL DEFAULT 0,
                date TEXT NOT NULL,
                statut TEXT NOT NULL CHECK (statut IN ('en_attente','valide','refuse')),
                envoi_confirme INTEGER NOT NULL DEFAULT 0,
                date_creation TEXT NOT NULL,
                date_modification TEXT NOT NULL
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS journal_etapes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                etape TEXT NOT NULL,
                duree_s REAL NOT NULL,
                statut TEXT NOT NULL,
                raison TEXT NOT NULL DEFAULT '',
                date_creation TEXT NOT NULL
            )"""
        )


def journaliser(
    ticket_id: str,
    etape: str,
    duree_s: float,
    statut: str = "ok",
    raison: str = "",
    db_path: str = DB_PATH,
) -> None:
    """Journalise la durée et une raison technique, jamais le contenu du ticket."""
    safe_reason = raison[:240]
    with sqlite3.connect(db_path) as db:
        db.execute(
            """INSERT INTO journal_etapes
               (ticket_id, etape, duree_s, statut, raison, date_creation)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (ticket_id, etape, max(0.0, duree_s), statut, safe_reason, maintenant()),
        )


def enregistrer_ticket(
    ticket_id: str, statut: str, etape: str, raison: str = "", db_path: str = DB_PATH
) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(
            """INSERT INTO tickets_traites
               (ticket_id, statut, etape, raison, date_creation, date_modification)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(ticket_id) DO UPDATE SET
                 statut=excluded.statut, etape=excluded.etape, raison=excluded.raison,
                 date_modification=excluded.date_modification""",
            (ticket_id, statut, etape, raison[:240], maintenant(), maintenant()),
        )


def ticket_deja_enregistre(ticket_id: str, db_path: str = DB_PATH) -> bool:
    with sqlite3.connect(db_path) as db:
        return db.execute(
            """SELECT 1 FROM tickets_traites
               WHERE ticket_id = ? AND statut NOT LIKE 'simulation%'""",
            (ticket_id,),
        ).fetchone() is not None


def ticket_deja_journalise(ticket_id: str, db_path: str = DB_PATH) -> bool:
    with sqlite3.connect(db_path) as db:
        return db.execute(
            "SELECT 1 FROM tickets_traites WHERE ticket_id = ?", (ticket_id,)
        ).fetchone() is not None


def reserver_ticket(ticket_id: str, db_path: str = DB_PATH) -> bool:
    """Réservation atomique ; une réservation existante n'est jamais rejouée automatiquement."""
    now = maintenant()
    with sqlite3.connect(db_path, timeout=30) as db:
        cur = db.execute(
            """INSERT OR IGNORE INTO tickets_traites
               (ticket_id, statut, etape, date_creation, date_modification)
               VALUES (?, 'en_cours', 'reservation', ?, ?)""",
            (ticket_id, now, now),
        )
        if cur.rowcount == 1:
               return True
        cur = db.execute(
               """UPDATE tickets_traites SET statut='en_cours', etape='reservation',
                  raison='', date_modification=?
                  WHERE ticket_id=? AND statut LIKE 'simulation%'""",
               (now, ticket_id),
        )
        return cur.rowcount == 1


def erreur_sure(exc: BaseException) -> str:
    """Retourne une cause technique sans recopier une réponse serveur potentiellement sensible."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, requests.HTTPError) and current.response is not None:
            status = current.response.status_code
            code = ""
            try:
                body = current.response.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                value = body.get("ERROR") or body.get("error") or body.get("code")
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
                    code = value
            hints = {
                400: "requête ou App-Token à vérifier",
                401: "User Token ou authentification à vérifier",
                403: "droits du compte ou App-Token à vérifier",
                404: "URL API GLPI à vérifier",
            }
            hint = hints.get(status, "réponse HTTP du serveur")
            details = f"; GLPI={code}" if code else ""
            return f"HTTP {status} ({hint}{details})"
        if isinstance(current, requests.Timeout):
            return "timeout réseau GLPI"
        if isinstance(current, requests.ConnectionError):
            return "connexion GLPI refusée ou interrompue"
        current = current.__cause__ or current.__context__
    return type(current or exc).__name__


def mesurer(
    ticket_id: str,
    etape: str,
    operation: Callable[[], Any],
    db_path: str = DB_PATH,
) -> Any:
    debut = time.perf_counter()
    LOG.info("ticket=%s étape=%s début", ticket_id, etape)
    try:
        resultat = operation()
    except Exception as exc:
        duree = time.perf_counter() - debut
        journaliser(ticket_id, etape, duree, "erreur", erreur_sure(exc), db_path)
        LOG.error("ticket=%s étape=%s échec durée=%.3fs raison=%s",
                  ticket_id, etape, duree, erreur_sure(exc))
        raise
    duree = time.perf_counter() - debut
    journaliser(ticket_id, etape, duree, db_path=db_path)
    LOG.info("ticket=%s étape=%s terminée durée=%.3fs", ticket_id, etape, duree)
    return resultat


class TexteHTML(HTMLParser):
    """Extrait le texte visible d'un contenu GLPI HTML, y compris les balises mal formées."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        del _attrs
        if tag.lower() in {"script", "style"}:
            self.hidden += 1
        elif tag.lower() in {"br", "p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self.hidden:
            self.hidden -= 1
        elif tag.lower() in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def nettoyer_html(value: Any) -> str:
    """Décode du HTML éventuellement échappé puis retire les balises et espaces superflus."""
    text = str(value or "")
    for _ in range(2):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    parser = TexteHTML()
    parser.feed(text)
    return " ".join(" ".join(parser.parts).split()).strip()


def texte_ticket(ticket: dict[str, Any]) -> str:
    titre = nettoyer_html(ticket.get("name"))
    contenu = nettoyer_html(ticket.get("content"))
    return "\n\n".join(part for part in (titre, contenu) if part)


def retry(operation: Callable[[], Any], label: str, attempts: int = HTTP_RETRIES) -> Any:
    """Relance les opérations de lecture ou idempotentes, avec backoff simple."""
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            last = exc
            if attempt < attempts:
                time.sleep(RETRY_DELAY * attempt)
    raise RuntimeError(f"{label} après {attempts} tentatives") from last


class GLPIClient:
    """Client pour l'API REST historique GLPI (`/apirest.php`).

    La version serveur est lue via `getGlpiConfig`. L'API REST v1 récente
    (`/api.php/v1`) n'est pas prise en charge par cet adaptateur.
    """

    def __init__(
        self,
        base_url: str = GLPI_URL,
        app_token: str = GLPI_APP_TOKEN,
        user_token: str = GLPI_USER_TOKEN,
        db_path: str = DB_PATH,
        username: str = GLPI_USERNAME,
        password: str = GLPI_PASSWORD,
        auth_mode: str = GLPI_AUTH_MODE,
    ) -> None:
        if not app_token:
            raise RuntimeError("GLPI_APP_TOKEN doit être configuré.")
        if auth_mode not in {"auto", "user_token", "password"}:
            raise RuntimeError("GLPI_AUTH_MODE doit être auto, user_token ou password.")
        if bool(username) != bool(password):
            raise RuntimeError("GLPI_USERNAME et GLPI_PASSWORD doivent être fournis ensemble.")
        if auth_mode == "password" and not (username and password):
            raise RuntimeError(
                "GLPI_AUTH_MODE=password exige GLPI_USERNAME et GLPI_PASSWORD."
            )
        if auth_mode == "user_token" and not user_token:
            raise RuntimeError(
                "GLPI_AUTH_MODE=user_token exige GLPI_USER_TOKEN."
            )
        if auth_mode == "auto" and not (user_token or (username and password)):
            raise RuntimeError(
                "Configurer GLPI_USER_TOKEN ou GLPI_USERNAME et GLPI_PASSWORD."
            )
        if not base_url.endswith("/apirest.php"):
            raise RuntimeError(
                "GLPI_URL doit cibler l'API REST historique, par exemple "
                "https://glpi.example/apirest.php."
            )
        self.base_url = base_url.rstrip("/")
        self.app_token = app_token
        self.user_token = user_token
        self.username = username
        self.password = password
        self.auth_mode = (
            "password"
            if auth_mode == "password" or (auth_mode == "auto" and username and password)
            else "user_token"
        )
        self.db_path = db_path
        creer_base(self.db_path)
        self.session = requests.Session()
        self.session_token: str | None = None
        self.version = "inconnue"

    def _headers(self) -> dict[str, str]:
        if not self.session_token:
            raise RuntimeError("Session GLPI non initialisée.")
        return {
            "App-Token": self.app_token,
            "Session-Token": self.session_token,
            "Content-Type": "application/json",
        }

    def _request_get(self, path: str, **kwargs: Any) -> requests.Response:
        def faire() -> requests.Response:
            response = self.session.get(
                f"{self.base_url}/{path.lstrip('/')}",
                headers=self._headers(),
                timeout=HTTP_TIMEOUT,
                **kwargs,
            )
            response.raise_for_status()
            return response

        return retry(faire, f"GET GLPI {path}")

    def ouvrir(self) -> str:
        def init() -> requests.Response:
            headers = {"App-Token": self.app_token}
            kwargs: dict[str, Any] = {}
            if self.auth_mode == "password":
                kwargs["auth"] = (self.username, self.password)
            else:
                headers["Authorization"] = f"user_token {self.user_token}"
            response = self.session.get(
                f"{self.base_url}/initSession",
                headers=headers,
                timeout=HTTP_TIMEOUT,
                **kwargs,
            )
            response.raise_for_status()
            return response

        LOG.info("Connexion GLPI initSession (authentification=%s)", self.auth_mode)
        response = mesurer(
            "GLPI", "glpi_init_session",
            lambda: retry(init, "initialisation de session GLPI"), self.db_path,
        )
        self.session_token = str(response.json()["session_token"])
        config = mesurer(
            "GLPI", "glpi_version",
            lambda: self._request_get("getGlpiConfig").json(), self.db_path,
        )
        self.version = str(config.get("glpi_version") or config.get("version") or "inconnue")
        LOG.info("API GLPI historique détectée, version serveur=%s", self.version)
        return self.version

    def fermer(self) -> None:
        if not self.session_token:
            return
        try:
            mesurer(
                "GLPI",
                "glpi_kill_session",
                lambda: self._request_get("killSession"),
                self.db_path,
            )
        finally:
            self.session_token = None

    def lire_ticket(self, ticket_id: str) -> dict[str, Any]:
        return mesurer(
            ticket_id, "glpi_lecture_ticket",
            lambda: self._request_get(f"Ticket/{ticket_id}").json(), self.db_path,
        )

    def nouveaux_tickets(self) -> Iterable[dict[str, Any]]:
        """Liste les tickets GLPI au statut 1 (Nouveau) en parcourant les pages REST."""
        offset = 0
        while True:
            response = mesurer(
                "GLPI",
                "glpi_liste_nouveaux",
                lambda: self._request_get(
                    "search/Ticket",
                    params={
                        "criteria[0][field]": GLPI_STATUS_FIELD,
                        "criteria[0][searchtype]": "equals",
                        "criteria[0][value]": GLPI_NEW_STATUS,
                        "range": f"{offset}-{offset + GLPI_PAGE_SIZE - 1}",
                        "forcedisplay[0]": 2,
                        "forcedisplay[1]": 1,
                        "forcedisplay[2]": 12,
                    },
                ),
                self.db_path,
            )
            data = response.json()
            rows = data.get("data", []) if isinstance(data, dict) else []
            if not rows:
                break
            for row in rows:
                ticket_id = row.get("2") or row.get("id")
                if ticket_id is not None:
                    ticket = self.lire_ticket(str(ticket_id))
                    if str(ticket.get("status")) == str(GLPI_NEW_STATUS):
                        yield ticket
                    else:
                        LOG.info("ticket=%s ignoré (statut modifié pendant le polling)",
                                 ticket_id)
            if len(rows) < GLPI_PAGE_SIZE:
                break
            offset += GLPI_PAGE_SIZE

    def poster_suivi(self, ticket_id: str, content: str, prive: bool) -> None:
        """Tente une seule fois le POST non idempotent pour éviter les suivis en double."""
        def envoyer() -> None:
            response = self.session.post(
                f"{self.base_url}/ITILFollowup",
                headers=self._headers(),
                json={
                    "input": {
                        "itemtype": "Ticket",
                        "items_id": int(ticket_id),
                        "content": content,
                        "is_private": 1 if prive else 0,
                    }
                },
                timeout=HTTP_TIMEOUT,
            )
            response.raise_for_status()

        mesurer(
            ticket_id,
            "glpi_suivi_prive" if prive else "glpi_suivi_public",
            envoyer,
            self.db_path,
        )


def charger_qdrant() -> Any:
    """Construit le client Qdrant à la demande ; toute recherche demeure en lecture seule."""
    if not QDRANT_URL:
        raise RuntimeError("QDRANT_URL n'est pas configurée.")
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError("Dépendance qdrant-client absente (voir requirements.txt).") from exc
    return QdrantClient(url=QDRANT_URL, timeout=HTTP_TIMEOUT)


def embed(text: str) -> list[float]:
    """Réutilise `ingestqdrant.embed` pour conserver le contrat d'embedding existant."""
    if not EMBED_URL:
        raise RuntimeError("EMBED_URL n'est pas configurée.")
    try:
        from ingestqdrant import embed as embed_existant
    except ImportError as exc:
        raise RuntimeError("Fonction embed existante dans ingestqdrant.py indisponible.") from exc
    return embed_existant(text, EMBED_URL, EMBED_MODEL, retries=HTTP_RETRIES)


def filtre_resolu() -> Any:
    try:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
    except ImportError as exc:
        raise RuntimeError("Dépendance qdrant-client absente.") from exc
    return Filter(must=[FieldCondition(key="statut", match=MatchValue(value="resolu"))])


def chercher_vecteurs(
    client: Any, vecteur: list[float], k: int = VECTOR_CANDIDATES
) -> list[Any]:
    """Recherche uniquement les points résolus ; aucun upsert n'est fait ici."""
    try:
        from simtest import chercher as chercher_existante
    except ImportError as exc:
        raise RuntimeError("Fonction chercher existante dans simtest.py indisponible.") from exc
    return retry(
        lambda: chercher_existante(client, COLLECTION, vecteur, k),
        "recherche Qdrant",
    )


def reranker(
    query: str, candidats: list[Any]
) -> list[tuple[Any, float]]:
    """Classe des candidats Qdrant via l'API /rerank et retourne les scores réels."""
    if not RERANK_URL:
        raise RuntimeError("RERANK_URL n'est pas configurée.")
    if not candidats:
        return []
    documents = [
        str((point.payload or {}).get("ticket") or "") for point in candidats
    ]
    if any(not document for document in documents):
        raise ValueError("Un candidat Qdrant ne contient pas de payload 'ticket'.")

    def appeler() -> list[tuple[Any, float]]:
        response = requests.post(
            RERANK_URL,
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": documents,
            },
            timeout=(HTTP_TIMEOUT, LLM_TIMEOUT),
        )
        response.raise_for_status()
        data = response.json()
        results = data if isinstance(data, list) else (
            data.get("results", data.get("data")) if isinstance(data, dict) else None
        )
        if results is None and isinstance(data, dict):
            scores = data.get("scores")
            if isinstance(scores, list):
                results = [
                    {"index": index, "score": score}
                    for index, score in enumerate(scores)
                ]
        if not isinstance(results, list):
            raise ValueError("Réponse /rerank sans liste 'results'.")
        ranked: list[tuple[Any, float]] = []
        for result_index, result in enumerate(results):
            if isinstance(result, (float, int)):
                index, score = result_index, result
            elif isinstance(result, dict):
                index = result.get("index")
                score = result.get("relevance_score", result.get("score"))
            else:
                raise ValueError("Entrée de résultat /rerank invalide.")
            if index is None or score is None:
                raise ValueError("Résultat /rerank sans index ou score.")
            index = int(index)
            if not 0 <= index < len(candidats):
                raise ValueError("Indice de candidat /rerank hors limites.")
            ranked.append((candidats[index], float(score)))
        return sorted(ranked, key=lambda pair: pair[1], reverse=True)

    return retry(appeler, "API reranker")


def pretraiter(raw: str) -> str:
    """Utilise pretraitement.preprocess et renvoie le texte final anonymisé."""
    if PREPROCESS_LLM_ENABLED and not LLM_URL:
        raise RuntimeError("LLM_URL doit être configurée dans .env pour le prétraitement.")
    try:
        import pretraitement
    except ImportError as exc:
        raise RuntimeError("Module existant pretraitement.py indisponible.") from exc
    pretraitement.LLM_URL = LLM_URL
    pretraitement.LLM_MODEL = os.getenv("PREPROCESS_LLM_MODEL", LLM_MODEL)
    pretraitement.LLM_TIMEOUT = LLM_TIMEOUT
    def lancer() -> dict[str, Any]:
        resultat = pretraitement.preprocess(raw, use_llm=PREPROCESS_LLM_ENABLED)
        if (PREPROCESS_LLM_ENABLED and not resultat.get("bloque")
                and not resultat.get("llm_anonymisation_ok")):
            raise RuntimeError("anonymisation par le LLM non confirmée")
        return resultat

    resultat = retry(lancer, "prétraitement LLM")
    if resultat.get("bloque"):
        raise ValueError("ticket bloqué par le contrôle de sécurité du prétraitement")
    texte = str(resultat.get("texte_final") or "").strip()
    if not texte:
        raise ValueError("prétraitement sans texte exploitable")
    return texte


def generer(pb_nettoye: str) -> tuple[str, bool, int, list[Any]]:
    """Réutilise la boucle existante et configure son endpoint/modèle à l'exécution."""
    if not LLM_BASE_URL:
        raise RuntimeError(
            "LLM_BASE_URL ou LLM_URL doit être configurée dans .env pour la génération."
        )
    try:
        import bench_boucle
    except ImportError as exc:
        raise RuntimeError("Module existant bench_boucle.py indisponible.") from exc
    bench_boucle.BASE_URL = LLM_BASE_URL
    bench_boucle.MODEL = LLM_MODEL
    reponse, converge, nb_verifs, stats = bench_boucle.trouver_soluce(
        pb_nettoye, MAX_ITER
    )
    return str(reponse), bool(converge), int(nb_verifs), stats


def enregistrer_reponse(
    ticket_id: str,
    pb_nettoye: str,
    reponse: str,
    score: float | None,
    nb_verifs: int,
    duree_s: float,
    tokens_generes: int,
    db_path: str,
) -> int:
    now = maintenant()
    with sqlite3.connect(db_path) as db:
        db.execute(
            """INSERT INTO reponses_en_attente
               (ticket_id, pb_nettoye, reponse, score, nb_verifs, duree_s,
                tokens_generes, date, statut, envoi_confirme, date_creation, date_modification)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'en_attente', 0, ?, ?)
               ON CONFLICT(ticket_id) DO NOTHING""",
            (ticket_id, pb_nettoye, reponse, score, nb_verifs, duree_s,
             tokens_generes, now, now, now),
        )
        row = db.execute(
            "SELECT id FROM reponses_en_attente WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
        return int(row[0])


def confirmer_envoi(ticket_id: str, db_path: str) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(
            """UPDATE reponses_en_attente SET envoi_confirme=1, date_modification=?
               WHERE ticket_id=?""",
            (maintenant(), ticket_id),
        )


def upsert_qdrant(
    ticket_id: str,
    ticket: str,
    solution: str,
    nb_verifs: int,
    duree_s: float,
    tokens_generes: int,
    date: str,
) -> None:
    """Seul point d'écriture Qdrant : appelée uniquement après validation --oui --live."""
    try:
        from qdrant_client.models import PointStruct
    except ImportError as exc:
        raise RuntimeError("Dépendance qdrant-client absente.") from exc
    try:
        from ingestqdrant import point_id
    except ImportError as exc:
        raise RuntimeError("Fonction point_id existante dans ingestqdrant.py indisponible.") from exc
    client = charger_qdrant()
    vector = embed(ticket)
    point = PointStruct(
        id=point_id(ticket),
        vector=vector,
        payload={
            "ticket_id": ticket_id,
            "ticket": ticket,
            "solution": solution,
            "statut": "resolu",
            "nb_verifs": nb_verifs,
            "duree_s": round(duree_s, 2),
            "tokens_generes": tokens_generes,
            "date": date,
        },
    )
    retry(
        lambda: client.upsert(collection_name=COLLECTION, points=[point]),
        "upsert Qdrant après validation",
    )


def extension_validation_glpi(ticket_id: str, decision: str) -> None:
    """TODO : futur point d'extension pour valider/refuser depuis l'interface GLPI."""
    raise NotImplementedError(
        f"Validation GLPI non implémentée pour ticket={ticket_id}, décision={decision} ; "
        "utiliser la CLI."
    )


def _traiter(
    ticket: dict[str, Any],
    ticket_id: str,
    live: bool,
    db_path: str = DB_PATH,
    glpi: GLPIClient | None = None,
    texte_local: bool = False,
) -> str:
    """Traite un ticket. En live, réserve l'ID avant tout travail pour garantir l'at-most-once."""
    creer_base(db_path)
    if live and not reserver_ticket(ticket_id, db_path):
        LOG.info("ticket=%s ignoré (déjà réservé/traité)", ticket_id)
        return "deja_traite"
    if not live:
        enregistrer_ticket(ticket_id, "simulation", "demarrage", db_path=db_path)

    try:
        LOG.info("ticket=%s traitement début mode=%s", ticket_id, "live" if live else "dry-run")
        raw = texte_ticket(ticket)
        pb_nettoye = mesurer(ticket_id, "pretraitement",
                             lambda: pretraiter(raw), db_path)
        if texte_local:
            LOG.info("ticket=%s texte local prétraité", ticket_id)

        score_haut: float | None = None
        candidats: list[tuple[Any, float]] = []
        qdrant = None
        if QDRANT_URL and EMBED_URL and RERANK_URL:
            try:
                qdrant = charger_qdrant()
                query_vector = mesurer(
                    ticket_id, "embedding", lambda: embed(pb_nettoye), db_path
                )
                vecteurs = mesurer(
                    ticket_id,
                    "recherche",
                    lambda: chercher_vecteurs(qdrant, query_vector, VECTOR_CANDIDATES),
                    db_path,
                )
                score_haut = float(vecteurs[0].score) if vecteurs else 0.0
                LOG.info(
                    "ticket=%s score_cosinus_max=%.4f seuil_haut=%.3f voisins=%s",
                    ticket_id, score_haut, SEUIL_HAUT, len(vecteurs),
                )
                if score_haut >= SEUIL_HAUT and vecteurs:
                    candidats = mesurer(
                        ticket_id,
                        "rerank",
                        lambda: reranker(pb_nettoye, vecteurs),
                        db_path,
                    )
                else:
                    journaliser(ticket_id, "rerank", 0.0, "ignore",
                                "score inférieur à SEUIL_HAUT ou aucun voisin", db_path)
            except Exception as exc:
                journaliser(
                    ticket_id,
                    "recherche_fallback",
                    0.0,
                    "fallback",
                    erreur_sure(exc),
                    db_path,
                )
                LOG.warning(
                    "ticket=%s recherche/rerank indisponible (%s) ; repli sur génération",
                    ticket_id, erreur_sure(exc),
                )
        else:
            raison = "QDRANT_URL, EMBED_URL ou RERANK_URL absent"
            journaliser(ticket_id, "embedding", 0.0, "ignore", raison, db_path)
            journaliser(ticket_id, "recherche", 0.0, "ignore", raison, db_path)
            journaliser(ticket_id, "rerank", 0.0, "ignore",
                        raison, db_path)

        meilleur = candidats[0] if candidats else None
        if meilleur and meilleur[1] >= SEUIL_RERANK:
            solution = str((meilleur[0].payload or {}).get("solution") or "").strip()
            if solution:
                LOG.info(
                    "ticket=%s réutilisation Qdrant (cosinus=%.3f, rerank=%.3f)",
                    ticket_id, score_haut or 0.0, meilleur[1],
                )
                if not live:
                    print(f"[DRY-RUN] Suivi public réutilisé : {GLPI_AUTO_PREFIX}{solution}")
                    journaliser(ticket_id, "envoi", 0.0, "dry_run",
                                "aucun appel GLPI", db_path)
                    enregistrer_ticket(ticket_id, "simulation", "reponse_reutilisee",
                                       db_path=db_path)
                    return "reutilise"
                if glpi is None:
                    raise RuntimeError("Client GLPI absent pour l'envoi live.")
                enregistrer_ticket(ticket_id, "envoi_incertain", "suivi_public_tente",
                                   db_path=db_path)
                mesurer(ticket_id, "envoi", lambda: glpi.poster_suivi(
                    ticket_id, GLPI_AUTO_PREFIX + solution, prive=False), db_path)
                enregistrer_ticket(ticket_id, "reutilise_envoye", "suivi_public",
                                   db_path=db_path)
                return "reutilise_envoye"

        # Génération et envoi différés : les cas réutilisés n'appellent jamais la boucle LLM.
        reponse, converge, nb_verifs, stats = mesurer(
            ticket_id, "generation", lambda: generer(pb_nettoye), db_path
        )
        if not converge:
            if live:
                if glpi is None:
                    raise RuntimeError("Client GLPI absent pour le suivi privé.")
                enregistrer_ticket(ticket_id, "non_converge", "suivi_prive_tente",
                                   db_path=db_path)
                mesurer(ticket_id, "envoi_prive", lambda: glpi.poster_suivi(
                    ticket_id, GLPI_PRIVATE_PREFIX + reponse, prive=True), db_path)
            else:
                print(f"[DRY-RUN] Note privée au technicien : {GLPI_PRIVATE_PREFIX}{reponse}")
                journaliser(ticket_id, "envoi_prive", 0.0, "dry_run",
                            "aucun appel GLPI", db_path)
                enregistrer_ticket(ticket_id, "simulation_non_converge",
                                   "aucun_envoi_public", db_path=db_path)
            return "non_converge"

        if not live:
            print(f"[DRY-RUN] Suivi public généré : {GLPI_AUTO_PREFIX}{reponse}")
            journaliser(ticket_id, "envoi", 0.0, "dry_run",
                        "aucun appel GLPI", db_path)
            enregistrer_ticket(ticket_id, "simulation", "aucun_envoi_public",
                               db_path=db_path)
            return "dry_run"
        if glpi is None:
            raise RuntimeError("Client GLPI absent pour le suivi public.")

        # Écrire la file avant l'appel GLPI : un crash réseau reste bloqué, jamais renvoyé.
        pending_id = enregistrer_reponse(
            ticket_id,
            pb_nettoye,
            reponse,
            score_haut,
            nb_verifs,
            sum(float(getattr(stat, "duree_s", 0.0)) for stat in stats),
            sum(int(getattr(stat, "completion_tokens", 0)) for stat in stats),
            db_path,
        )
        enregistrer_ticket(ticket_id, "envoi_incertain", "suivi_public_tente",
                           db_path=db_path)
        mesurer(ticket_id, "envoi", lambda: glpi.poster_suivi(
            ticket_id, GLPI_AUTO_PREFIX + reponse, prive=False), db_path)
        confirmer_envoi(ticket_id, db_path)
        enregistrer_ticket(ticket_id, "reponse_envoyee", "file_validation",
                           db_path=db_path)
        LOG.info("ticket=%s réponse générée envoyée, file_validation=%s",
                 ticket_id, pending_id)
        return "envoye"
    except Exception as exc:
        raison = erreur_sure(exc)
        enregistrer_ticket(ticket_id, "echec_non_rejouable", "erreur", raison, db_path)
        LOG.error("ticket=%s échec (%s) ; réservation conservée, aucun renvoi automatique",
                  ticket_id, raison)
        return "erreur"


def traiter(
    ticket: dict[str, Any],
    ticket_id: str,
    live: bool,
    db_path: str = DB_PATH,
    glpi: GLPIClient | None = None,
    texte_local: bool = False,
) -> str:
    debut = time.perf_counter()
    resultat = _traiter(ticket, ticket_id, live, db_path, glpi, texte_local)
    duree = time.perf_counter() - debut
    journaliser(ticket_id, "traitement_total", duree, resultat, db_path=db_path)
    LOG.info("ticket=%s traitement terminé statut=%s durée=%.3fs",
             ticket_id, resultat, duree)
    return resultat


def traiter_une_fois(args: argparse.Namespace) -> int:
    creer_base(args.db)
    if args.texte is not None and args.live:
        LOG.error("--live n'est pas compatible avec --texte (aucun ticket GLPI cible).")
        return 2
    client: GLPIClient | None = None
    if args.ticket is not None:
        client = GLPIClient(db_path=args.db)
        try:
            client.ouvrir()
            ticket = client.lire_ticket(str(args.ticket))
        except Exception as exc:
            LOG.error("Lecture GLPI ticket=%s impossible (%s)", args.ticket, erreur_sure(exc))
            try:
                client.fermer()
            except Exception as close_exc:
                LOG.warning("Fermeture de session GLPI en échec (%s)",
                            erreur_sure(close_exc))
            return 1
    else:
        ticket = {"name": "Essai local", "content": args.texte}
    result = traiter(
        ticket,
        str(args.ticket) if args.ticket is not None else "local:" + hashlib.sha256(
            args.texte.encode("utf-8")
        ).hexdigest()[:16],
        args.live,
        args.db,
        client,
        texte_local=args.texte is not None,
    )
    if client:
        client.fermer()
    return 1 if result == "erreur" else 0


def boucle_polling(args: argparse.Namespace) -> int:
    creer_base(args.db)
    LOG.info("Polling GLPI toutes les %ss (mode=%s)", GLPI_POLL_INTERVAL,
             "live" if args.live else "dry-run")
    while True:
        client = None
        try:
            client = GLPIClient(db_path=args.db)
            version = client.ouvrir()
            if version == "inconnue":
                LOG.warning("Version GLPI non déterminée via getGlpiConfig.")
            tickets = mesurer(
                "GLPI",
                "polling_cycle",
                lambda: list(client.nouveaux_tickets()),
                args.db,
            )
            LOG.info("polling tickets_nouveaux=%s", len(tickets))
            for ticket in tickets:
                ticket_id = str(ticket.get("id", ""))
                if not ticket_id:
                    LOG.error("Ticket sans identifiant ignoré.")
                    continue
                if (ticket_deja_enregistre(ticket_id, args.db)
                        or (not args.live and ticket_deja_journalise(ticket_id, args.db))):
                    continue
                traiter(ticket, ticket_id, args.live, args.db, client)
        except Exception as exc:
            LOG.error("Cycle de polling GLPI en échec (%s)", erreur_sure(exc))
        finally:
            if client:
                try:
                    client.fermer()
                except Exception as exc:
                    LOG.warning("Fermeture de session GLPI en échec (%s)", erreur_sure(exc))
        time.sleep(GLPI_POLL_INTERVAL)


def afficher_attente(db_path: str) -> None:
    creer_base(db_path)
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """SELECT id, ticket_id, score, statut, envoi_confirme, date_creation
               FROM reponses_en_attente WHERE statut='en_attente' ORDER BY id"""
        ).fetchall()
    if not rows:
        print("Aucune réponse en attente.")
        return
    print("id | ticket | score | statut | envoi GLPI | date")
    for row in rows:
        confirmation = "confirmé" if row[4] else "incertain/non confirmé"
        score = "-" if row[2] is None else f"{row[2]:.3f}"
        print(f"{row[0]} | {row[1]} | {score} | {row[3]} | {confirmation} | {row[5]}")


def afficher_historique(ticket_id: str, db_path: str) -> None:
    """Affiche le parcours d'un ticket et les durées, sans imprimer son contenu."""
    creer_base(db_path)
    with sqlite3.connect(db_path) as db:
        statut = db.execute(
            "SELECT statut, etape, date_modification FROM tickets_traites WHERE ticket_id=?",
            (ticket_id,),
        ).fetchone()
        etapes = db.execute(
            """SELECT etape, duree_s, statut, raison, date_creation
               FROM journal_etapes WHERE ticket_id=? ORDER BY id""",
            (ticket_id,),
        ).fetchall()
    if statut:
        print(f"Ticket {ticket_id}: statut={statut[0]}, dernière étape={statut[1]}, "
              f"modifié={statut[2]}")
    else:
        print(f"Aucun ticket {ticket_id} dans cette base.")
    if not etapes:
        print("Aucune étape journalisée.")
        return
    print("étape | durée (s) | statut | raison | date UTC")
    for etape in etapes:
        print(f"{etape[0]} | {etape[1]:.3f} | {etape[2]} | {etape[3] or '-'} | {etape[4]}")


def verifier_glpi(db_path: str) -> int:
    """Teste l'ouverture de session et la version GLPI, sans lire ni modifier de ticket."""
    creer_base(db_path)
    has_token = bool(GLPI_APP_TOKEN and GLPI_USER_TOKEN)
    has_password = bool(GLPI_APP_TOKEN and GLPI_USERNAME and GLPI_PASSWORD)
    if not GLPI_APP_TOKEN or not (has_token or has_password):
        message = (
            "Renseigner GLPI_APP_TOKEN et soit GLPI_USER_TOKEN, soit "
            "GLPI_USERNAME + GLPI_PASSWORD dans .env."
        )
        LOG.error(message)
        print(message)
        return 1
    client: GLPIClient | None = None
    try:
        client = GLPIClient(db_path=db_path)
        version = client.ouvrir()
        print(f"Connexion GLPI OK — version détectée : {version}")
        return 0
    except Exception as exc:
        LOG.error("Diagnostic GLPI en échec (%s)", erreur_sure(exc))
        print(f"Connexion GLPI en échec : {erreur_sure(exc)}")
        return 1
    finally:
        if client and client.session_token:
            try:
                client.fermer()
            except Exception as exc:
                LOG.warning("Fermeture de session GLPI en échec (%s)", erreur_sure(exc))


def valider(id_reponse: int, oui: bool, live: bool, db_path: str) -> int:
    creer_base(db_path)
    with sqlite3.connect(db_path) as db:
        row = db.execute(
            """SELECT ticket_id, pb_nettoye, reponse, statut, envoi_confirme,
                      nb_verifs, duree_s, tokens_generes, date
               FROM reponses_en_attente WHERE id=?""",
            (id_reponse,),
        ).fetchone()
    if row is None:
        print(f"Réponse {id_reponse} introuvable.", file=sys.stderr)
        return 1
    ticket_id, pb, reponse, statut, envoi_confirme, nb_verifs, duree_s, tokens, date = row
    if statut != "en_attente":
        print(f"Réponse {id_reponse} déjà traitée : {statut}.", file=sys.stderr)
        return 1
    if not envoi_confirme:
        print("Envoi GLPI non confirmé ; validation Qdrant refusée par sécurité.",
              file=sys.stderr)
        return 1
    if oui and not live:
        print("[DRY-RUN] Upsert Qdrant prévu ; relancer avec --oui --live.")
        return 0
    if oui:
        try:
            upsert_qdrant(str(ticket_id), str(pb), str(reponse), nb_verifs,
                          duree_s, tokens, date)
        except Exception as exc:
            LOG.error("Upsert Qdrant réponse=%s en échec (%s)",
                      id_reponse, erreur_sure(exc))
            return 1
    with sqlite3.connect(db_path) as db:
        db.execute(
            """UPDATE reponses_en_attente SET statut=?, date_modification=?
               WHERE id=? AND statut='en_attente'""",
            ("valide" if oui else "refuse", maintenant(), id_reponse),
        )
        if oui:
            db.execute(
                """UPDATE tickets_traites SET statut='valide', etape='validation_qdrant',
                   date_modification=? WHERE ticket_id=?""",
                (maintenant(), ticket_id),
            )
        else:
            db.execute(
                """UPDATE tickets_traites SET statut='refuse', etape='validation_refusee',
                   date_modification=? WHERE ticket_id=?""",
                (maintenant(), ticket_id),
            )
    print(f"Réponse {id_reponse} : {'validée et ajoutée à Qdrant' if oui else 'refusée'}.")
    return 0


def construire_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="commande", required=True)
    run = sub.add_parser("run", help="polling périodique des nouveaux tickets GLPI")
    run.add_argument("--live", action="store_true", help="autorise les suivis GLPI")
    run.add_argument("--db", default=DB_PATH)
    once = sub.add_parser("once", help="traite un ticket GLPI ou un texte local")
    source = once.add_mutually_exclusive_group(required=True)
    source.add_argument("--ticket")
    source.add_argument("--texte")
    once.add_argument("--live", action="store_true", help="autorise les suivis GLPI")
    once.add_argument("--db", default=DB_PATH)
    pending = sub.add_parser("en-attente", help="liste les réponses à valider")
    pending.add_argument("--db", default=DB_PATH)
    validate = sub.add_parser("valider", help="valide ou refuse une réponse générée")
    validate.add_argument("id", type=int)
    decision = validate.add_mutually_exclusive_group(required=True)
    decision.add_argument("--oui", action="store_true")
    decision.add_argument("--non", action="store_true")
    validate.add_argument("--live", action="store_true",
                          help="autorise l'upsert Qdrant après --oui")
    validate.add_argument("--db", default=DB_PATH)
    history = sub.add_parser("historique", help="affiche les étapes et durées d'un ticket")
    history.add_argument("ticket_id")
    history.add_argument("--db", default=DB_PATH)
    check_glpi = sub.add_parser(
        "verifier-glpi",
        help="teste les jetons, l'API et la version GLPI sans toucher aux tickets",
    )
    check_glpi.add_argument("--db", default=DB_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if LOG_FILE:
        log_path = os.path.abspath(LOG_FILE)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        if not any(
            isinstance(handler, RotatingFileHandler)
            and os.path.abspath(handler.baseFilename) == log_path
            for handler in LOG.handlers
        ):
            file_handler = RotatingFileHandler(
                log_path, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)s %(message)s"
            ))
            LOG.addHandler(file_handler)
    args = construire_parser().parse_args(argv)
    LOG.info(
        "configuration GLPI=%s Qdrant=%s collection=%s embeddings=%s modèle_embedding=%s "
        "LLM=%s modèle_LLM=%s reranker=%s modèle_reranker=%s",
        GLPI_URL,
        QDRANT_URL,
        COLLECTION,
        EMBED_URL,
        EMBED_MODEL,
        LLM_BASE_URL,
        LLM_MODEL,
        RERANK_URL,
        RERANK_MODEL,
    )
    if args.commande == "run":
        return boucle_polling(args)
    if args.commande == "once":
        return traiter_une_fois(args)
    if args.commande == "en-attente":
        afficher_attente(args.db)
        return 0
    if args.commande == "valider":
        return valider(args.id, args.oui, args.live, args.db)
    if args.commande == "historique":
        afficher_historique(args.ticket_id, args.db)
        return 0
    if args.commande == "verifier-glpi":
        return verifier_glpi(args.db)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
