#!/usr/bin/env python3
"""Pipeline de réponse automatique GLPI (chatbot) ; les écritures distantes exigent --live.

Le dialogue lui-même (routage en branches, génération, clarification...) est dans
chatbot.py ; ce module gère GLPI, la base locale (réservations, conversations, tours,
file de validation) et la ligne de commande.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import html
from html.parser import HTMLParser
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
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
# Les utilisateurs appellent le support après 10-15 s sans réponse : interroger souvent.
GLPI_POLL_INTERVAL = float(os.getenv("GLPI_POLL_INTERVAL", "5"))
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
LLM_RETRIES = max(1, int(os.getenv("LLM_RETRIES", "2")))
# Essais des appels de recherche (embedding, Qdrant, reranker) : une panne doit vite
# basculer sur la génération plutôt que faire attendre l'utilisateur.
RECHERCHE_RETRIES = max(1, int(os.getenv("RECHERCHE_RETRIES", "2")))
RETRY_DELAY = float(os.getenv("RETRY_DELAY", "1.0"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "tickets_resolus")
EMBED_URL = os.getenv(
    "EMBED_URL", ""
).removesuffix("/v1/embeddings").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-multilingual-gemma2")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
LLM_URL = os.getenv("LLM_URL", "")
LLM_MODEL = os.getenv("LLM_MODEL", "google/gemma3-4b-it")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", LLM_URL.removesuffix("/v1/chat/completions")
).removesuffix("/v1/chat/completions").rstrip("/")
GENERATION_LLM_URL = os.getenv("GENERATION_LLM_URL", "")
GENERATION_LLM_BASE_URL = (
    os.getenv("GENERATION_LLM_BASE_URL")
    or GENERATION_LLM_URL.removesuffix("/v1/chat/completions")
    or LLM_BASE_URL
).removesuffix("/v1/chat/completions").rstrip("/")
GENERATION_LLM_MODEL = os.getenv(
    "GENERATION_LLM_MODEL", os.getenv("LLM_MODEL", "google/gemma-3-27b-it")
)
SMALL_LLM_URL = os.getenv("SMALL_LLM_URL", "")
SMALL_LLM_BASE_URL = (
    os.getenv("SMALL_LLM_BASE_URL")
    or SMALL_LLM_URL.removesuffix("/v1/chat/completions")
    or LLM_BASE_URL
    or GENERATION_LLM_BASE_URL
).removesuffix("/v1/chat/completions").rstrip("/")
SMALL_LLM_URL = (
    SMALL_LLM_URL
    or (f"{SMALL_LLM_BASE_URL}/v1/chat/completions" if SMALL_LLM_BASE_URL else "")
    or LLM_URL
)
SMALL_LLM_MODEL = os.getenv(
    "SMALL_LLM_MODEL",
    os.getenv("PREPROCESS_LLM_MODEL", os.getenv("LLM_MODEL", "google/gemma-3-4b-it")),
)
RERANK_URL = os.getenv("RERANK_URL", "")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-gemma")
RERANK_TIMEOUT = float(os.getenv("RERANK_TIMEOUT", "15"))
PREPROCESS_LLM_ENABLED = os.getenv("PREPROCESS_LLM_ENABLED", "1") == "1"
# Nombre de voisins Qdrant transmis au reranker (les seuils de routage sont lus par chatbot.py).
VECTOR_CANDIDATES = max(1, int(os.getenv("VECTOR_CANDIDATES", "3")))
PIPELINE_WORKERS = max(1, int(os.getenv("PIPELINE_WORKERS", "2")))
CONVERSATION_EXPIRATION_H = float(os.getenv("CONVERSATION_EXPIRATION_H", "72"))
GLPI_CLORE_SI_RESOLU = os.getenv("GLPI_CLORE_SI_RESOLU", "0") == "1"
# Message « en cours » publié dès la prise en charge, puis supprimé quand la réponse est postée :
# l'API GLPI n'exécute ni script ni animation, c'est l'équivalent d'un indicateur de chargement.
GLPI_INDICATEUR_ATTENTE = os.getenv("GLPI_INDICATEUR_ATTENTE", "1") == "1"
# Validation depuis GLPI (plugin assistantia) : une note privée « Réponse à valider » signale
# chaque réponse nouvelle aux techniciens, qui décident avec deux boutons ; le service applique.
GLPI_VALIDATION_BOUTONS = os.getenv("GLPI_VALIDATION_BOUTONS", "1") == "1"
GLPI_VALIDATION_INTERVALLE = float(os.getenv("GLPI_VALIDATION_INTERVALLE", "30"))
# Par défaut, pas de mail : les techniciens voient le badge « à valider » dans GLPI.
GLPI_VALIDATION_NOTIFIER = os.getenv("GLPI_VALIDATION_NOTIFIER", "0") == "1"
VALIDATION_PREFIXE = "[Assistant IA] "
# Jetons lus par le plugin (glpi_plugin/assistantia/ajax/validation.php) : ne pas les modifier seuls.
RE_MARQUEUR_VALIDATION = re.compile(r"\[validation #(\d+)\]")
RE_DECISION_VALIDATION = re.compile(r"\[decision #(\d+) (ajouter|refuser)\]")
# Début exact des notes écrites par le plugin ; le service n'écrit jamais ce texte lui-même.
DECISION_PREFIXE = VALIDATION_PREFIXE + "Décision du technicien"
GLPI_TEXTE_ATTENTE = os.getenv(
    "GLPI_TEXTE_ATTENTE",
    "⏳ L'assistant analyse votre demande, la réponse arrive dans quelques secondes…",
)
GLPI_NEW_STATUS = 1
GLPI_STATUT_RESOLU = 5
GLPI_STATUS_FIELD = 12
LOG = logging.getLogger("pipeline_glpi")


class TicketBloque(ValueError):
    """Ticket refusé par le contrôle de sécurité du prétraitement (aucun appel LLM)."""


class TexteVide(ValueError):
    """Le prétraitement n'a laissé aucun texte exploitable."""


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
        colonnes = {row[1] for row in db.execute("PRAGMA table_info(reponses_en_attente)")}
        for nom, definition in (("branche", "TEXT NOT NULL DEFAULT ''"),
                                ("confirme_utilisateur", "INTEGER NOT NULL DEFAULT 0"),
                                ("suivi_validation_id", "INTEGER")):
            if nom not in colonnes:
                db.execute(f"ALTER TABLE reponses_en_attente ADD COLUMN {nom} {definition}")
        db.execute(
            """CREATE TABLE IF NOT EXISTS conversations (
                ticket_id TEXT PRIMARY KEY,
                etat TEXT NOT NULL,
                etat_json TEXT NOT NULL DEFAULT '{}',
                dernier_suivi_vu INTEGER NOT NULL DEFAULT 0,
                suivis_bot TEXT NOT NULL DEFAULT '[]',
                demandeur_id TEXT NOT NULL DEFAULT '',
                raison TEXT NOT NULL DEFAULT '',
                date_creation TEXT NOT NULL,
                date_modification TEXT NOT NULL
            )"""
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS tours (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                tour INTEGER NOT NULL,
                action TEXT NOT NULL,
                branche TEXT NOT NULL,
                intention TEXT NOT NULL DEFAULT '',
                score REAL,
                cosinus REAL,
                rerank REAL,
                sources TEXT NOT NULL DEFAULT '',
                strategie TEXT NOT NULL DEFAULT '',
                confiance INTEGER,
                duree_s REAL NOT NULL,
                appels_llm INTEGER NOT NULL DEFAULT 0,
                details TEXT NOT NULL DEFAULT '{}',
                date_creation TEXT NOT NULL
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
        self._bot_id: str | None = None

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

    def lire_suivis(self, ticket_id: str) -> list[dict[str, Any]]:
        """Suivis (ITILFollowup) du ticket, du plus ancien au plus récent."""
        data = self._request_get(f"Ticket/{ticket_id}/ITILFollowup").json()
        items = data if isinstance(data, list) else []
        return sorted((i for i in items if isinstance(i, dict)), key=lambda i: int(i.get("id") or 0))

    def identifiant_bot(self) -> str:
        """Identifiant GLPI du compte du pipeline (auteur de ses suivis) ; '' si inconnu."""
        if self._bot_id is None:
            try:
                data = self._request_get("getFullSession").json()
                self._bot_id = str((data.get("session") or {}).get("glpiID") or "")
            except Exception as exc:
                LOG.warning("getFullSession indisponible (%s) : suivis du bot repérés par leur id",
                            erreur_sure(exc))
                self._bot_id = ""
        return self._bot_id

    def changer_statut(self, ticket_id: str, statut: int) -> None:
        response = self.session.put(
            f"{self.base_url}/Ticket/{ticket_id}", headers=self._headers(),
            json={"input": {"id": int(ticket_id), "status": int(statut)}}, timeout=HTTP_TIMEOUT)
        response.raise_for_status()

    def supprimer_suivi(self, suivi_id: int) -> None:
        """Purge un suivi sans notification. L'id passe dans le corps (et non l'URL) : c'est la
        seule forme où l'API GLPI transmet `_disablenotif` à l'objet supprimé."""
        response = self.session.delete(
            f"{self.base_url}/ITILFollowup", headers=self._headers(),
            json={"input": {"id": int(suivi_id), "_disablenotif": True}, "force_purge": True},
            timeout=HTTP_TIMEOUT)
        response.raise_for_status()

    def poster_suivi(self, ticket_id: str, content: str, prive: bool,
                     notifier: bool = True) -> int | None:
        """Tente une seule fois le POST non idempotent pour éviter les suivis en double.

        Retourne l'identifiant du suivi créé (pour reconnaître ensuite les messages du bot).
        Le texte (sortie de LLM, potentiellement influencée par le ticket ou le web) est envoyé
        en texte : <, > et & sont échappés pour qu'aucune balise ne soit interprétée par GLPI."""
        content = html.escape(content, quote=False)

        def envoyer() -> int | None:
            response = self.session.post(
                f"{self.base_url}/ITILFollowup",
                headers=self._headers(),
                json={
                    "input": {
                        "itemtype": "Ticket",
                        "items_id": int(ticket_id),
                        "content": content,
                        "is_private": 1 if prive else 0,
                        **({} if notifier else {"_disablenotif": True}),
                    }
                },
                timeout=HTTP_TIMEOUT,
            )
            response.raise_for_status()
            try:
                body = response.json()
                return int(body.get("id")) if isinstance(body, dict) and body.get("id") else None
            except ValueError:
                return None

        return mesurer(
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


def embed(text: str, retries: int | None = None) -> list[float]:
    """Réutilise `ingestqdrant.embed` pour conserver le contrat d'embedding existant."""
    if not EMBED_URL:
        raise RuntimeError("EMBED_URL n'est pas configurée.")
    try:
        from ingestqdrant import embed as embed_existant
    except ImportError as exc:
        raise RuntimeError("Fonction embed existante dans ingestqdrant.py indisponible.") from exc
    return embed_existant(text, EMBED_URL, EMBED_MODEL, retries=retries or HTTP_RETRIES)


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
        RECHERCHE_RETRIES,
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
                "pairs": [[query, document] for document in documents],
                "top_n": len(documents),
            },
            timeout=(HTTP_TIMEOUT, RERANK_TIMEOUT),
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

    return retry(appeler, "API reranker", RECHERCHE_RETRIES)


def pretraiter_complet(raw: str) -> dict[str, Any]:
    """Prétraitement (sécurité, anonymisation, clarté) normalisé pour chatbot.py.

    Exige la confirmation de l'anonymisation par le petit LLM s'il est activé : sans elle,
    le texte n'est envoyé ni au gros LLM ni à la mémoire."""
    if PREPROCESS_LLM_ENABLED and not SMALL_LLM_URL:
        raise RuntimeError("SMALL_LLM_URL doit être configurée dans .env pour le prétraitement.")
    try:
        import pretraitement
    except ImportError as exc:
        raise RuntimeError("Module existant pretraitement.py indisponible.") from exc
    pretraitement.LLM_URL = SMALL_LLM_URL
    pretraitement.LLM_MODEL = SMALL_LLM_MODEL
    pretraitement.LLM_TIMEOUT = LLM_TIMEOUT

    def lancer() -> dict[str, Any]:
        resultat = pretraitement.preprocess(raw, use_llm=PREPROCESS_LLM_ENABLED)
        if (PREPROCESS_LLM_ENABLED and not resultat.get("bloque")
                and str(resultat.get("texte_final") or "").strip()
                and not resultat.get("llm_anonymisation_ok")):
            raise RuntimeError("anonymisation par le LLM non confirmée")
        return resultat

    resultat = retry(lancer, "prétraitement LLM")
    return {
        "bloque": bool(resultat.get("bloque")),
        "texte_final": str(resultat.get("texte_final") or "").strip(),
        "texte_anonymise": str(resultat.get("texte_anonymise") or "").strip(),
        "questions": [str(q) for q in resultat.get("questions_clarification") or []],
        "clair": bool(resultat.get("clair", True)),
        "reformulation_utilisee": bool(resultat.get("reformulation_utilisee")),
        "niveau_securite": str((resultat.get("securite") or {}).get("niveau", "ok")),
    }


def _pretraitement_module():
    import pretraitement

    pretraitement.LLM_URL = SMALL_LLM_URL
    pretraitement.LLM_MODEL = SMALL_LLM_MODEL
    pretraitement.LLM_TIMEOUT = LLM_TIMEOUT
    return pretraitement


def pretraiter_rapide(raw: str) -> dict[str, Any]:
    """PRETRAITEMENT_MODE=rapide : sécurité + masques déterministes (regex), aucun appel LLM.

    Le triage (clair / questions) est fait par `trier_demande` en parallèle de la recherche ;
    l'anonymisation LLM est faite après l'envoi de la réponse, sur le texte gardé pour la
    validation et la mémoire. Les LLM internes voient donc un texte masqué par les seules regex ;
    vers internet ne partent que des mots-clés, nettoyés par recherche_web.nettoyer_requete."""
    resultat = _pretraitement_module().preprocess(raw, use_llm=False)
    texte = str(resultat.get("texte_final") or "").strip()
    return {
        "bloque": bool(resultat.get("bloque")), "texte_final": texte, "texte_anonymise": texte,
        "questions": [], "clair": True, "reformulation_utilisee": False,
        "niveau_securite": str((resultat.get("securite") or {}).get("niveau", "ok")),
    }


def trier_demande(texte: str) -> dict[str, Any]:
    return retry(lambda: _pretraitement_module().trier(texte), "triage LLM")


def anonymiser_texte(texte: str) -> str:
    return _pretraitement_module().anonymiser_llm(texte)


def pretraiter(raw: str) -> str:
    """Texte final anonymisé ; TicketBloque / TexteVide sinon (interface historique)."""
    resultat = pretraiter_complet(raw)
    if resultat["bloque"]:
        raise TicketBloque("ticket bloqué par le contrôle de sécurité du prétraitement")
    if not resultat["texte_final"]:
        raise TexteVide("prétraitement sans texte exploitable")
    return resultat["texte_final"]


def llm_role(system: str, user: str, *, role: str = "gros", temperature: float = 0.7,
             max_tokens: int = 800, timeout: float | None = None) -> tuple[str, dict, float]:
    """Appel au gros modèle (génération) ou au petit (contrôles) : (texte, usage, durée)."""
    import bench_boucle

    if role == "petit":
        base, model = SMALL_LLM_BASE_URL or GENERATION_LLM_BASE_URL, SMALL_LLM_MODEL
    else:
        base, model = GENERATION_LLM_BASE_URL, GENERATION_LLM_MODEL
    if not base:
        raise RuntimeError("GENERATION_LLM_BASE_URL / SMALL_LLM_BASE_URL doivent être configurées.")
    delai = min(float(timeout), LLM_TIMEOUT) if timeout else LLM_TIMEOUT
    return bench_boucle.llm_call(system, user, temperature=temperature, max_tokens=max_tokens,
                                 base_url=base, model=model, timeout=delai, retries=LLM_RETRIES)


_QDRANT_CLIENT: Any = None
_QDRANT_LOCK = threading.Lock()


def qdrant_partage() -> Any:
    """Client Qdrant réutilisé entre les tickets (évite une connexion par recherche)."""
    global _QDRANT_CLIENT
    with _QDRANT_LOCK:
        if _QDRANT_CLIENT is None:
            _QDRANT_CLIENT = charger_qdrant()
        return _QDRANT_CLIENT


def construire_assistant(cfg: Any = None) -> Any:
    """Assistant de chatbot.py branché sur les services configurés dans .env."""
    import chatbot
    import recherche_web

    recherche_ok = bool(QDRANT_URL and EMBED_URL)
    services = chatbot.ServicesIA(
        pretraiter=pretraiter_complet,
        llm=llm_role,
        embed=(lambda texte: embed(texte, RECHERCHE_RETRIES)) if recherche_ok else None,
        chercher=(lambda vecteur, k: chercher_vecteurs(qdrant_partage(), vecteur, k)) if recherche_ok else None,
        reranker=reranker if RERANK_URL else None,
        web=recherche_web.RechercheWeb(),
        pretraiter_rapide=pretraiter_rapide,
        trier=trier_demande if SMALL_LLM_URL else None,
    )
    return chatbot.Assistant(services, cfg or chatbot.ConfigChatbot.depuis_env())


def enregistrer_reponse(
    ticket_id: str,
    pb_nettoye: str,
    reponse: str,
    score: float | None,
    nb_verifs: int,
    duree_s: float,
    tokens_generes: int,
    db_path: str,
    branche: str = "",
) -> int:
    """File de validation : une réponse par ticket ; dans une conversation, la dernière
    réponse proposée remplace la précédente tant qu'elle n'a pas été validée ou refusée."""
    now = maintenant()
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute(
            """INSERT INTO reponses_en_attente
               (ticket_id, pb_nettoye, reponse, score, nb_verifs, duree_s,
                tokens_generes, date, statut, envoi_confirme, date_creation, date_modification, branche)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'en_attente', 0, ?, ?, ?)
               ON CONFLICT(ticket_id) DO UPDATE SET
                 pb_nettoye=excluded.pb_nettoye, reponse=excluded.reponse, score=excluded.score,
                 nb_verifs=excluded.nb_verifs, duree_s=excluded.duree_s,
                 tokens_generes=excluded.tokens_generes, date=excluded.date, envoi_confirme=0,
                 branche=excluded.branche, date_modification=excluded.date_modification
               WHERE reponses_en_attente.statut='en_attente'""",
            (ticket_id, pb_nettoye, reponse, score, nb_verifs, duree_s,
             tokens_generes, now, now, now, branche),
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
    if PREPROCESS_LLM_ENABLED and SMALL_LLM_URL:
        # en prétraitement « rapide » le texte n'a été masqué que par les regex : passe LLM ici,
        # hors du chemin de réponse (validation humaine), avant que la mémoire ne le conserve
        ticket = retry(lambda: anonymiser_texte(ticket), "anonymisation LLM avant stockage")
        # la réponse aussi : en mode rapide le gros LLM a vu le prénom et peut l'avoir repris
        solution = retry(lambda: anonymiser_texte(solution), "anonymisation LLM de la solution avant stockage")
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


def texte_marqueur_validation(id_reponse: int) -> str:
    return (f"{VALIDATION_PREFIXE}Réponse à valider [validation #{id_reponse}]\n\n"
            "L'assistant a publié une réponse nouvelle (adaptée ou générée). Après l'avoir relue, "
            "choisissez avec les boutons en haut du ticket si elle doit entrer dans sa mémoire.")


def texte_bilan_validation(id_reponse: int, oui: bool) -> str:
    etat = "ajoutee" if oui else "refusee"
    return (f"{VALIDATION_PREFIXE}Mémoire de l'assistant : réponse "
            f"{'ajoutée' if oui else 'non ajoutée'} [memoire #{id_reponse} {etat}]")


def signaler_validation(ticket_id: str, glpi: GLPIClient, db_path: str) -> int | None:
    """Note privée « Réponse à valider » (sans mail par défaut) : les techniciens la voient
    dans le ticket et dans le badge du plugin. Remplace la note d'une réponse précédente du même
    ticket (conversation) si aucune décision n'a encore été prise. Best-effort."""
    if not GLPI_VALIDATION_BOUTONS:
        return None
    with sqlite3.connect(db_path, timeout=30) as db:
        row = db.execute("""SELECT id, suivi_validation_id FROM reponses_en_attente
                            WHERE ticket_id=? AND statut='en_attente' AND envoi_confirme=1""",
                         (ticket_id,)).fetchone()
    if row is None:
        return None
    id_reponse, ancien = int(row[0]), row[1]
    try:
        suivi_id = glpi.poster_suivi(ticket_id, texte_marqueur_validation(id_reponse), prive=True,
                                     notifier=GLPI_VALIDATION_NOTIFIER)
    except Exception as exc:
        LOG.warning("ticket=%s note « à valider » non publiée (%s) ; validation par la CLI",
                    ticket_id, erreur_sure(exc))
        return None
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("UPDATE reponses_en_attente SET suivi_validation_id=?, date_modification=? WHERE id=?",
                   (suivi_id, maintenant(), id_reponse))
    if ancien and ancien != suivi_id:
        try:
            glpi.supprimer_suivi(int(ancien))
        except Exception as exc:
            LOG.warning("ticket=%s ancienne note « à valider » non supprimée (%s)", ticket_id, erreur_sure(exc))
    return suivi_id


def publier_bilan_validation(ticket_id: str, id_reponse: int, oui: bool, glpi: GLPIClient) -> None:
    """Note privée finale (sans mail) : le plugin affiche alors « décision appliquée »."""
    try:
        glpi.poster_suivi(ticket_id, texte_bilan_validation(id_reponse, oui), prive=True, notifier=False)
    except Exception as exc:
        LOG.warning("ticket=%s bilan de validation non publié (%s)", ticket_id, erreur_sure(exc))


def lire_decision_glpi(id_reponse: int, suivis: list[dict[str, Any]], depuis: int,
                       demandeur: str) -> tuple[bool, str] | None:
    """Dernière décision valable pour cette réponse : suivi PRIVÉ (un demandeur ne peut pas en
    écrire), postérieur à la note « à valider », au texte exact du plugin, pas du demandeur.
    L'auteur n'est pas comparé au compte du service : en test, technicien et service partagent
    souvent le compte `glpi`. Les brouillons privés du service (texte de LLM) commencent par
    GLPI_PRIVATE_PREFIX, donc ne peuvent jamais passer pour une décision."""
    decision = None
    for suivi in suivis:
        if int(suivi.get("id") or 0) <= depuis or not int(suivi.get("is_private") or 0):
            continue
        auteur = str(suivi.get("users_id") or "")
        if demandeur and auteur == demandeur:
            continue
        contenu = nettoyer_html(suivi.get("content"))
        m = RE_DECISION_VALIDATION.search(contenu)
        if contenu.startswith(DECISION_PREFIXE) and m and int(m.group(1)) == id_reponse:
            decision = (m.group(2) == "ajouter", auteur)
    return decision


def appliquer_decisions_glpi(glpi: GLPIClient, db_path: str) -> int:
    """Applique les décisions prises avec les boutons du plugin ; retourne leur nombre.
    Une décision dont l'application échoue (Qdrant, LLM d'anonymisation) est retentée au
    passage suivant : la réponse reste « en_attente »."""
    with sqlite3.connect(db_path, timeout=30) as db:
        lignes = db.execute(
            """SELECT r.id, r.ticket_id, r.suivi_validation_id, COALESCE(c.demandeur_id, '')
               FROM reponses_en_attente r LEFT JOIN conversations c ON c.ticket_id = r.ticket_id
               WHERE r.statut='en_attente' AND r.envoi_confirme=1 AND r.suivi_validation_id IS NOT NULL"""
        ).fetchall()
    if not lignes:
        return 0
    appliquees = 0
    for id_reponse, ticket_id, marqueur, demandeur in lignes:
        ticket_id = str(ticket_id)
        try:
            if not demandeur:
                demandeur = str(glpi.lire_ticket(ticket_id).get("users_id_recipient") or "")
            decision = lire_decision_glpi(int(id_reponse), glpi.lire_suivis(ticket_id), int(marqueur),
                                          str(demandeur))
        except Exception as exc:
            LOG.warning("ticket=%s lecture de la décision impossible (%s)", ticket_id, erreur_sure(exc))
            continue
        if decision is None:
            continue
        oui, auteur = decision
        if valider(int(id_reponse), oui, True, db_path) != 0:
            journaliser(ticket_id, "validation_glpi", 0.0, "echec", f"utilisateur {auteur}", db_path)
            continue
        publier_bilan_validation(ticket_id, int(id_reponse), oui, glpi)
        journaliser(ticket_id, "validation_glpi", 0.0, "ajoutee" if oui else "refusee",
                    f"utilisateur {auteur}", db_path)
        LOG.info("ticket=%s réponse=%s %s depuis GLPI (utilisateur %s)", ticket_id, id_reponse,
                 "ajoutée à la mémoire" if oui else "refusée", auteur)
        appliquees += 1
    return appliquees


# --------------------------------------------------------------------------- #
# Conversations et tours
# --------------------------------------------------------------------------- #
def enregistrer_tour(ticket_id: str, numero: int, tour: Any, db_path: str) -> None:
    """Route empruntée, scores et durées d'un tour (aucun texte de ticket ni de réponse)."""
    routage = tour.routage or {}
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute(
            """INSERT INTO tours (ticket_id, tour, action, branche, intention, score, cosinus, rerank,
                   sources, strategie, confiance, duree_s, appels_llm, details, date_creation)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (ticket_id, numero, tour.action, tour.branche, tour.intention, routage.get("score"),
             routage.get("cosinus_meilleur", routage.get("cosinus_top1")), routage.get("rerank_meilleur"),
             "|".join(routage.get("sources", [])), (tour.generation or {}).get("strategie", ""),
             None if tour.confiance is None else int(bool(tour.confiance)),
             float(tour.durees.get("total", 0.0)), len(tour.appels_llm),
             json.dumps(tour.resume(), ensure_ascii=False, default=str), maintenant()),
        )


def nombre_tours(ticket_id: str, db_path: str) -> int:
    with sqlite3.connect(db_path, timeout=30) as db:
        return int(db.execute("SELECT COUNT(*) FROM tours WHERE ticket_id=?", (ticket_id,)).fetchone()[0])


def lire_conversation(ticket_id: str, db_path: str) -> dict[str, Any] | None:
    with sqlite3.connect(db_path, timeout=30) as db:
        row = db.execute(
            """SELECT etat, etat_json, dernier_suivi_vu, suivis_bot, demandeur_id, date_modification
               FROM conversations WHERE ticket_id=?""", (ticket_id,)).fetchone()
    if row is None:
        return None
    return {"etat": row[0], "etat_json": row[1], "dernier_suivi_vu": int(row[2]),
            "suivis_bot": set(json.loads(row[3] or "[]")), "demandeur_id": row[4],
            "date_modification": row[5]}


def sauver_conversation(ticket_id: str, etat_conv: str, etat: Any, db_path: str, *,
                        suivis_bot: Iterable[int] = (), dernier_suivi_vu: int | None = None,
                        demandeur_id: str | None = None, raison: str = "") -> None:
    now = maintenant()
    actuelle = lire_conversation(ticket_id, db_path)
    ids = sorted(set(actuelle["suivis_bot"] if actuelle else set()) | {int(i) for i in suivis_bot if i})
    vu = max([dernier_suivi_vu or 0, actuelle["dernier_suivi_vu"] if actuelle else 0] + ids)
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute(
            """INSERT INTO conversations (ticket_id, etat, etat_json, dernier_suivi_vu, suivis_bot,
                   demandeur_id, raison, date_creation, date_modification)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(ticket_id) DO UPDATE SET etat=excluded.etat, etat_json=excluded.etat_json,
                   dernier_suivi_vu=excluded.dernier_suivi_vu, suivis_bot=excluded.suivis_bot,
                   demandeur_id=CASE WHEN excluded.demandeur_id != '' THEN excluded.demandeur_id
                                     ELSE conversations.demandeur_id END,
                   raison=excluded.raison, date_modification=excluded.date_modification""",
            (ticket_id, etat_conv, etat.to_json() if etat is not None else "{}", vu, json.dumps(ids),
             demandeur_id or "", raison[:240], now, now),
        )


def changer_etat_conversation(ticket_id: str, etat_conv: str, raison: str, db_path: str) -> None:
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("UPDATE conversations SET etat=?, raison=?, date_modification=? WHERE ticket_id=?",
                   (etat_conv, raison[:240], maintenant(), ticket_id))


def reserver_tour_conversation(ticket_id: str, vu_avant: int, vu_apres: int, db_path: str) -> bool:
    """Réservation atomique d'un tour de conversation (au plus une réponse par message)."""
    with sqlite3.connect(db_path, timeout=30) as db:
        cur = db.execute(
            """UPDATE conversations SET etat='en_cours', dernier_suivi_vu=?, date_modification=?
               WHERE ticket_id=? AND etat='attente_utilisateur' AND dernier_suivi_vu=?""",
            (vu_apres, maintenant(), ticket_id, vu_avant))
        return cur.rowcount == 1


def conversations_actives(db_path: str) -> list[str]:
    """Conversations en attente d'une réponse de l'utilisateur ; expire les plus anciennes."""
    limite = (datetime.now(timezone.utc) - timedelta(hours=CONVERSATION_EXPIRATION_H)).isoformat()
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("""UPDATE conversations SET etat='abandonnee', raison='sans réponse de l''utilisateur',
                      date_modification=? WHERE etat='attente_utilisateur' AND date_modification < ?""",
                   (maintenant(), limite))
        return [r[0] for r in db.execute(
            "SELECT ticket_id FROM conversations WHERE etat='attente_utilisateur' ORDER BY date_modification")]


def _afficher_tour(ticket_id: str, numero: int, tour: Any) -> None:
    resume = {"ticket": ticket_id, "tour": numero, "action": tour.action, "branche": tour.branche,
              "intention": tour.intention, "confiance": tour.confiance,
              "score": (tour.routage or {}).get("score"), "duree_s": round(tour.durees.get("total", 0.0), 3),
              "appels_llm": len(tour.appels_llm)}
    print("[TOUR] " + json.dumps(resume, ensure_ascii=False), flush=True)


def appliquer_tour(ticket_id: str, numero: int, tour: Any, etat: Any, live: bool,
                   glpi: GLPIClient | None, db_path: str) -> str:
    """Journalise le tour puis publie dans GLPI (live) ou affiche (dry-run)."""
    enregistrer_tour(ticket_id, numero, tour, db_path)
    for etape, duree in tour.durees.items():
        if etape != "total":
            journaliser(ticket_id, etape, duree, db_path=db_path)
    for appel in tour.appels_llm:
        journaliser(ticket_id, f"llm_{appel['etape']}", appel["duree_s"],
                    raison=json.dumps({"role": appel["role"], "prompt": appel["prompt_tokens"],
                                       "completion": appel["completion_tokens"]}, separators=(",", ":")),
                    db_path=db_path)
    for erreur in tour.erreurs:
        etape = "recherche_fallback" if erreur.startswith("recherche_fallback") else "avertissement"
        journaliser(ticket_id, etape, 0.0, "fallback", erreur, db_path)
        LOG.warning("ticket=%s %s ; traitement poursuivi", ticket_id, erreur)
    _afficher_tour(ticket_id, numero, tour)
    LOG.info("ticket=%s tour=%s action=%s branche=%s durée=%.2fs", ticket_id, numero, tour.action,
             tour.branche, tour.durees.get("total", 0.0))

    if tour.action == "bloquer":
        enregistrer_ticket(ticket_id, "bloque", "pretraitement",
                           "TicketBloque: contrôle de sécurité du prétraitement", db_path)
        if live:
            sauver_conversation(ticket_id, "terminee", etat, db_path, raison="bloqué")
        return "bloque"
    if not live:
        if tour.texte_public:
            print(f"[DRY-RUN] Suivi public : {GLPI_AUTO_PREFIX}{tour.texte_public}")
        if tour.note_privee:
            print(f"[DRY-RUN] Note privée : {GLPI_PRIVATE_PREFIX}{tour.note_privee}")
        journaliser(ticket_id, "envoi", 0.0, "dry_run", "aucun appel GLPI", db_path)
        enregistrer_ticket(ticket_id, "simulation", tour.branche, db_path=db_path)
        return tour.branche
    if glpi is None:
        raise RuntimeError("Client GLPI absent pour l'envoi live.")
    ids: list[int] = []
    if tour.a_valider and tour.reponse:
        # Écrite AVANT l'envoi : un crash réseau reste bloqué (envoi incertain), jamais renvoyé.
        enregistrer_reponse(ticket_id, tour.probleme, tour.reponse, (tour.routage or {}).get("score"),
                            int((tour.generation or {}).get("nb_verifications", 0)),
                            float(tour.durees.get("total", 0.0)),
                            sum(int(a.get("completion_tokens", 0)) for a in tour.appels_llm), db_path,
                            branche=tour.branche)
    if tour.texte_public:
        enregistrer_ticket(ticket_id, "envoi_incertain", f"suivi_public:{tour.branche}", db_path=db_path)
        ids.append(mesurer(ticket_id, "envoi", lambda: glpi.poster_suivi(
            ticket_id, GLPI_AUTO_PREFIX + tour.texte_public, prive=False), db_path) or 0)
        if tour.a_valider and tour.reponse:
            confirmer_envoi(ticket_id, db_path)
            ids.append(signaler_validation(ticket_id, glpi, db_path) or 0)
    if tour.note_privee:
        ids.append(mesurer(ticket_id, "envoi_prive", lambda: glpi.poster_suivi(
            ticket_id, GLPI_PRIVATE_PREFIX + tour.note_privee, prive=True), db_path) or 0)
    if tour.action == "clore":
        marquer_confirmation_utilisateur(ticket_id, db_path)
        if GLPI_CLORE_SI_RESOLU:
            try:
                glpi.changer_statut(ticket_id, GLPI_STATUT_RESOLU)
            except Exception as exc:
                LOG.warning("ticket=%s passage en résolu impossible (%s)", ticket_id, erreur_sure(exc))
    if tour.action in {"repondre", "clarifier"} and not etat.termine:
        etat_conv = "attente_utilisateur"
    else:
        etat_conv = {"escalader": "escalade", "clore": "resolue"}.get(tour.action, "terminee")
    sauver_conversation(ticket_id, etat_conv, etat, db_path, suivis_bot=ids)
    enregistrer_ticket(ticket_id, "traite", tour.branche, db_path=db_path)
    if tour.a_valider and tour.reponse:
        anonymiser_apres_reponse(ticket_id, tour.probleme, db_path)
    return tour.branche


@contextlib.contextmanager
def indicateur_attente(ticket_id: str, glpi: GLPIClient | None, db_path: str):
    """Affiche « l'assistant analyse… » dans le ticket le temps du traitement, puis l'efface.

    Ni l'ajout ni la suppression n'envoient de notification (mail) : `_disablenotif`.
    Best-effort : un échec d'affichage ou de suppression ne bloque jamais la réponse. Le message
    porte le préfixe automatique, donc il n'est jamais relu comme un message de l'utilisateur."""
    suivi_id = None
    if glpi is not None and GLPI_INDICATEUR_ATTENTE:
        try:
            suivi_id = glpi.poster_suivi(ticket_id, GLPI_AUTO_PREFIX + GLPI_TEXTE_ATTENTE,
                                        prive=False, notifier=False)
        except Exception as exc:
            LOG.warning("ticket=%s indicateur d'attente non affiché (%s)", ticket_id, erreur_sure(exc))
    try:
        yield suivi_id
    finally:
        if suivi_id:
            try:
                mesurer(ticket_id, "glpi_indicateur_suppression", lambda: glpi.supprimer_suivi(suivi_id), db_path)
            except Exception as exc:
                LOG.warning("ticket=%s indicateur d'attente non supprimé (%s)", ticket_id, erreur_sure(exc))


def anonymiser_apres_reponse(ticket_id: str, texte: str, db_path: str) -> None:
    """Prétraitement rapide : la demande n'a été masquée que par les regex pour répondre vite.
    Une fois la réponse envoyée (hors du temps de réponse), passe LLM d'anonymisation sur le texte
    gardé pour la validation. upsert_qdrant la refait de toute façon avant la mémoire."""
    if os.getenv("PRETRAITEMENT_MODE", "complet") != "rapide" or not (PREPROCESS_LLM_ENABLED and SMALL_LLM_URL):
        return
    debut = time.perf_counter()
    try:
        propre = anonymiser_texte(texte)
    except Exception as exc:
        LOG.warning("ticket=%s anonymisation LLM après réponse impossible (%s) ; refaite à la validation",
                    ticket_id, erreur_sure(exc))
        return
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("""UPDATE reponses_en_attente SET pb_nettoye=?, date_modification=?
                      WHERE ticket_id=? AND statut='en_attente'""", (propre, maintenant(), ticket_id))
    journaliser(ticket_id, "anonymisation_apres_reponse", time.perf_counter() - debut, db_path=db_path)


def marquer_confirmation_utilisateur(ticket_id: str, db_path: str) -> None:
    """L'utilisateur a dit que la solution marche : signal pour la validation humaine."""
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("""UPDATE reponses_en_attente SET confirme_utilisateur=1, date_modification=?
                      WHERE ticket_id=?""", (maintenant(), ticket_id))


def _traiter(
    ticket: dict[str, Any],
    ticket_id: str,
    live: bool,
    db_path: str = DB_PATH,
    glpi: GLPIClient | None = None,
    texte_local: bool = False,
    assistant: Any = None,
) -> str:
    """Premier message d'un ticket. En live, réserve l'ID avant tout travail (at-most-once)."""
    creer_base(db_path)
    if live and not reserver_ticket(ticket_id, db_path):
        LOG.info("ticket=%s ignoré (déjà réservé/traité)", ticket_id)
        return "deja_traite"
    if not live:
        enregistrer_ticket(ticket_id, "simulation", "demarrage", db_path=db_path)
    try:
        LOG.info("ticket=%s traitement début mode=%s", ticket_id, "live" if live else "dry-run")
        assistant = assistant or construire_assistant()
        with indicateur_attente(ticket_id, glpi if live else None, db_path):
            tour, etat = assistant.premier_message(texte_ticket(ticket))
            if live:
                sauver_conversation(ticket_id, "en_cours", etat, db_path,
                                    demandeur_id=str(ticket.get("users_id_recipient") or ""))
            return appliquer_tour(ticket_id, 1, tour, etat, live, glpi, db_path)
    except Exception as exc:
        raison = erreur_sure(exc)
        enregistrer_ticket(ticket_id, "echec_non_rejouable", "erreur", raison, db_path)
        if live:
            changer_etat_conversation(ticket_id, "echec", raison, db_path)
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
    assistant: Any = None,
) -> str:
    debut = time.perf_counter()
    resultat = _traiter(ticket, ticket_id, live, db_path, glpi, texte_local, assistant)
    duree = time.perf_counter() - debut
    journaliser(ticket_id, "traitement_total", duree, resultat, db_path=db_path)
    LOG.info("ticket=%s traitement terminé statut=%s durée=%.3fs",
             ticket_id, resultat, duree)
    return resultat


def continuer_conversation(ticket_id: str, glpi: GLPIClient, db_path: str = DB_PATH,
                           assistant: Any = None) -> str:
    """Traite les nouveaux messages de l'utilisateur dans les suivis d'un ticket (live)."""
    import chatbot

    conv = lire_conversation(ticket_id, db_path)
    if not conv or conv["etat"] != "attente_utilisateur":
        return "aucune_conversation"
    ticket = glpi.lire_ticket(ticket_id)
    if int(ticket.get("status") or 0) >= GLPI_STATUT_RESOLU:
        changer_etat_conversation(ticket_id, "terminee", "ticket résolu ou clos dans GLPI", db_path)
        return "ticket_clos"
    bot_id = glpi.identifiant_bot()
    demandeur = conv["demandeur_id"] or str(ticket.get("users_id_recipient") or "")
    nouveaux = [f for f in glpi.lire_suivis(ticket_id) if int(f.get("id") or 0) > conv["dernier_suivi_vu"]]
    if not nouveaux:
        return "rien_de_nouveau"
    messages = []
    for suivi in nouveaux:
        auteur = str(suivi.get("users_id") or "")
        contenu = nettoyer_html(suivi.get("content"))
        du_bot = (int(suivi.get("id") or 0) in conv["suivis_bot"] or (bot_id and auteur == bot_id)
                  or contenu.startswith((GLPI_AUTO_PREFIX.strip(), GLPI_PRIVATE_PREFIX.strip(),
                                         VALIDATION_PREFIXE.strip())))
        if du_bot:
            continue
        if int(suivi.get("is_private") or 0) and contenu.startswith(DECISION_PREFIXE):
            continue  # décision de validation d'un technicien : ce n'est pas une reprise du ticket
        if demandeur and auteur and auteur != demandeur:
            changer_etat_conversation(ticket_id, "reprise_technicien",
                                      "un autre intervenant a répondu dans le ticket", db_path)
            LOG.info("ticket=%s : un technicien a pris la main, l'assistant se retire", ticket_id)
            return "reprise_technicien"
        if not int(suivi.get("is_private") or 0) and contenu:
            messages.append(contenu)
    vu = max(int(f.get("id") or 0) for f in nouveaux)
    if not messages:
        with sqlite3.connect(db_path, timeout=30) as db:
            db.execute("UPDATE conversations SET dernier_suivi_vu=? WHERE ticket_id=? AND dernier_suivi_vu<?",
                       (vu, ticket_id, vu))
        return "rien_de_nouveau"
    if not reserver_tour_conversation(ticket_id, conv["dernier_suivi_vu"], vu, db_path):
        return "deja_en_cours"
    numero = nombre_tours(ticket_id, db_path) + 1
    debut = time.perf_counter()
    try:
        assistant = assistant or construire_assistant()
        etat = chatbot.EtatConversation.from_json(conv["etat_json"])
        with indicateur_attente(ticket_id, glpi, db_path):
            tour, etat = assistant.message_suivant(etat, "\n\n".join(messages))
            resultat = appliquer_tour(ticket_id, numero, tour, etat, True, glpi, db_path)
    except Exception as exc:
        resultat = "erreur"
        changer_etat_conversation(ticket_id, "echec", erreur_sure(exc), db_path)
        enregistrer_ticket(ticket_id, "echec_non_rejouable", f"tour_{numero}", erreur_sure(exc), db_path)
        LOG.error("ticket=%s tour=%s échec (%s) ; aucun renvoi automatique", ticket_id, numero,
                  erreur_sure(exc))
    journaliser(ticket_id, f"traitement_tour_{numero}", time.perf_counter() - debut, resultat, db_path=db_path)
    return resultat


def traiter_une_fois(args: argparse.Namespace) -> int:
    """Un ticket GLPI (premier message, ou suite de la conversation en live) ou un texte local."""
    creer_base(args.db)
    if args.texte is not None and args.live:
        LOG.error("--live n'est pas compatible avec --texte (aucun ticket GLPI cible).")
        return 2
    if args.ticket is None:
        ticket_id = "local:" + hashlib.sha256(args.texte.encode("utf-8")).hexdigest()[:16]
        result = traiter({"name": "", "content": args.texte}, ticket_id, False, args.db, None,
                         texte_local=True)
        return 1 if result == "erreur" else 0
    ticket_id = str(args.ticket)
    client = GLPIClient(db_path=args.db)
    try:
        try:
            client.ouvrir()
            conv = lire_conversation(ticket_id, args.db) if args.live else None
            if conv and conv["etat"] == "attente_utilisateur":
                result = continuer_conversation(ticket_id, client, args.db)
                return 1 if result == "erreur" else 0
            ticket = client.lire_ticket(ticket_id)
        except Exception as exc:
            LOG.error("Lecture GLPI ticket=%s impossible (%s)", ticket_id, erreur_sure(exc))
            return 1
        result = traiter(ticket, ticket_id, args.live, args.db, client)
        return 1 if result == "erreur" else 0
    finally:
        try:
            client.fermer()
        except Exception as close_exc:
            LOG.warning("Fermeture de session GLPI en échec (%s)", erreur_sure(close_exc))


def _executer_travail(travail: tuple[str, Any], live: bool, db_path: str, assistant: Any,
                      client: GLPIClient | None) -> str:
    """Un nouveau ticket ou une suite de conversation ; ouvre sa propre session si besoin."""
    propre = client is None
    if propre:
        client = GLPIClient(db_path=db_path)
        client.ouvrir()
    try:
        genre, objet = travail
        if genre == "nouveau":
            return traiter(objet, str(objet.get("id")), live, db_path, client, assistant=assistant)
        return continuer_conversation(str(objet), client, db_path, assistant)
    finally:
        if propre:
            try:
                client.fermer()
            except Exception as exc:
                LOG.warning("Fermeture de session GLPI en échec (%s)", erreur_sure(exc))


def boucle_polling(args: argparse.Namespace) -> int:
    creer_base(args.db)
    workers = max(1, int(getattr(args, "workers", None) or PIPELINE_WORKERS))
    LOG.info("Polling GLPI toutes les %ss (mode=%s, %s worker(s))", GLPI_POLL_INTERVAL,
             "live" if args.live else "dry-run", workers)
    assistant = construire_assistant()
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    derniere_validation = 0.0
    while True:
        debut_cycle = time.perf_counter()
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
            travaux: list[tuple[str, Any]] = []
            for ticket in tickets:
                ticket_id = str(ticket.get("id", ""))
                if not ticket_id:
                    LOG.error("Ticket sans identifiant ignoré.")
                    continue
                if (ticket_deja_enregistre(ticket_id, args.db)
                        or (not args.live and ticket_deja_journalise(ticket_id, args.db))):
                    continue
                travaux.append(("nouveau", ticket))
            if args.live:
                travaux += [("suite", tid) for tid in conversations_actives(args.db)]
            if travaux:
                LOG.info("polling : %s travail(aux) (%s nouveau(x) ticket(s))", len(travaux),
                         sum(1 for g, _ in travaux if g == "nouveau"))
            if executor is None:
                for travail in travaux:
                    _executer_travail(travail, args.live, args.db, assistant, client)
            else:
                futures = [executor.submit(_executer_travail, t, args.live, args.db, assistant, None)
                           for t in travaux]
                for future in futures:
                    try:
                        future.result()
                    except Exception as exc:
                        LOG.error("Travail de polling en échec (%s)", erreur_sure(exc))
            if (args.live and GLPI_VALIDATION_BOUTONS
                    and time.perf_counter() - derniere_validation >= GLPI_VALIDATION_INTERVALLE):
                derniere_validation = time.perf_counter()
                try:
                    appliquer_decisions_glpi(client, args.db)
                except Exception as exc:
                    LOG.error("Application des décisions GLPI en échec (%s)", erreur_sure(exc))
        except Exception as exc:
            LOG.error("Cycle de polling GLPI en échec (%s)", erreur_sure(exc))
        finally:
            if client:
                try:
                    client.fermer()
                except Exception as exc:
                    LOG.warning("Fermeture de session GLPI en échec (%s)", erreur_sure(exc))
        time.sleep(max(0.0, GLPI_POLL_INTERVAL - (time.perf_counter() - debut_cycle)))


def chat_local(args: argparse.Namespace) -> int:
    """Conversation dans le terminal (aucun appel GLPI) ; --message répétable pour un script."""
    creer_base(args.db)
    assistant = construire_assistant()
    ticket_id = "chat:" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    scriptes = list(args.message or [])

    def messages() -> Iterable[str]:
        if scriptes:
            yield from scriptes
            return
        print("Assistant de support (ligne vide ou Ctrl-D pour quitter).")
        while True:
            try:
                ligne = input("\nvous> ").strip()
            except EOFError:
                return
            if not ligne:
                return
            yield ligne

    etat = None
    for numero, message in enumerate(messages(), start=1):
        if etat is None:
            tour, etat = assistant.premier_message(message)
        else:
            tour, etat = assistant.message_suivant(etat, message)
        enregistrer_tour(ticket_id, numero, tour, args.db)
        _afficher_tour(ticket_id, numero, tour)
        print(f"\n[assistant · {tour.branche} · {tour.durees.get('total', 0.0):.1f} s]\n"
              f"{tour.texte_public or '(aucune réponse publique)'}")
        if tour.note_privee:
            print(f"\n[note privée au technicien]\n{tour.note_privee}")
        if etat.termine:
            print("\n[conversation terminée]")
            break
    return 0


def afficher_attente(db_path: str) -> None:
    creer_base(db_path)
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """SELECT id, ticket_id, score, statut, envoi_confirme, date_creation, branche,
                      confirme_utilisateur
               FROM reponses_en_attente WHERE statut='en_attente'
               ORDER BY confirme_utilisateur DESC, id"""
        ).fetchall()
    if not rows:
        print("Aucune réponse en attente.")
        return
    print("id | ticket | branche | score | utilisateur | envoi GLPI | date")
    for row in rows:
        confirmation = "confirmé" if row[4] else "incertain/non confirmé"
        score = "-" if row[2] is None else f"{row[2]:.3f}"
        retour = "a confirmé que ça marche" if row[7] else "-"
        print(f"{row[0]} | {row[1]} | {row[6] or '-'} | {score} | {retour} | {confirmation} | {row[5]}")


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
        tours = db.execute(
            """SELECT tour, action, branche, intention, score, duree_s, appels_llm
               FROM tours WHERE ticket_id=? ORDER BY id""", (ticket_id,)).fetchall()
        conversation = db.execute(
            "SELECT etat, raison FROM conversations WHERE ticket_id=?", (ticket_id,)).fetchone()
    if statut:
        print(f"Ticket {ticket_id}: statut={statut[0]}, dernière étape={statut[1]}, "
              f"modifié={statut[2]}")
    else:
        print(f"Aucun ticket {ticket_id} dans cette base.")
    if conversation:
        print(f"Conversation : {conversation[0]}" + (f" ({conversation[1]})" if conversation[1] else ""))
    if tours:
        print("tour | action | branche | intention | score | durée (s) | appels LLM")
        for t in tours:
            score = "-" if t[4] is None else f"{t[4]:.3f}"
            print(f"{t[0]} | {t[1]} | {t[2]} | {t[3] or '-'} | {score} | {t[5]:.2f} | {t[6]}")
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


def bilan_validation_cli(id_reponse: int, oui: bool, db_path: str) -> None:
    """Après une validation en ligne de commande, met à jour l'encadré du plugin dans GLPI."""
    with sqlite3.connect(db_path) as db:
        row = db.execute("SELECT ticket_id, suivi_validation_id FROM reponses_en_attente WHERE id=?",
                         (id_reponse,)).fetchone()
    if not row or not row[1] or not GLPI_VALIDATION_BOUTONS:
        return
    client = None
    try:
        client = GLPIClient(db_path=db_path)
        client.ouvrir()
        publier_bilan_validation(str(row[0]), id_reponse, oui, client)
    except Exception as exc:
        LOG.warning("bilan de validation non publié dans GLPI (%s)", erreur_sure(exc))
    finally:
        if client:
            with contextlib.suppress(Exception):
                client.fermer()


def construire_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="commande", required=True)
    run = sub.add_parser("run", help="polling périodique des nouveaux tickets GLPI")
    run.add_argument("--live", action="store_true", help="autorise les suivis GLPI")
    run.add_argument("--db", default=DB_PATH)
    run.add_argument("--workers", type=int, default=None,
                     help=f"tickets traités en parallèle (défaut PIPELINE_WORKERS={PIPELINE_WORKERS})")
    chat = sub.add_parser("chat", help="conversation locale avec l'assistant, sans GLPI")
    chat.add_argument("--message", action="append",
                      help="message de l'utilisateur (répétable) ; sans option : mode interactif")
    chat.add_argument("--db", default=DB_PATH)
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
    if os.getenv("SEUIL_RERANK"):
        LOG.warning("SEUIL_RERANK n'est plus utilisé : le routage emploie SEUIL_DIRECT, SEUIL_ADAPTATION "
                    "et la calibration RERANK_CALIB_A/B (voir le banc de test 03_routing).")
    LOG.info(
        "configuration GLPI=%s Qdrant=%s collection=%s embeddings=%s modèle_embedding=%s "
        "LLM génération=%s modèle_génération=%s petit_LLM=%s modèle_petit_LLM=%s "
        "reranker=%s modèle_reranker=%s",
        GLPI_URL,
        QDRANT_URL,
        COLLECTION,
        EMBED_URL,
        EMBED_MODEL,
        GENERATION_LLM_BASE_URL,
        GENERATION_LLM_MODEL,
        SMALL_LLM_BASE_URL,
        SMALL_LLM_MODEL,
        RERANK_URL,
        RERANK_MODEL,
    )
    if args.commande == "run":
        return boucle_polling(args)
    if args.commande == "once":
        return traiter_une_fois(args)
    if args.commande == "chat":
        return chat_local(args)
    if args.commande == "en-attente":
        afficher_attente(args.db)
        return 0
    if args.commande == "valider":
        code = valider(args.id, args.oui, args.live, args.db)
        if code == 0 and args.live:
            bilan_validation_cli(args.id, args.oui, args.db)
        return code
    if args.commande == "historique":
        afficher_historique(args.ticket_id, args.db)
        return 0
    if args.commande == "verifier-glpi":
        return verifier_glpi(args.db)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
