"""Doublures HTTP locales : LLM OpenAI-compatible, embeddings, reranker et API GLPI.

Elles servent à deux choses :
  * la suite 07_chaos, qui injecte des pannes dépendance par dépendance ;
  * le mode --simulate, qui exécute le VRAI code du banc et du pipeline contre ces
    doublures (aucune qualité mesurée, seulement la plomberie).

Les réponses sont déterministes (hachage md5, jamais hash() qui varie entre processus)
et assez réalistes pour exercer tous les chemins : embeddings lexicaux (les paraphrases
restent proches), scores de reranker sur une échelle brute non bornée, JSON attendus par
pretraitement.py, bench_boucle.py et les prompts du juge.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

EMBED_DIM = 256
FAULTS = ("none", "connexion_refusee", "timeout", "500", "429", "json_malformed", "vide", "lent")
ROUTES = ("embeddings", "rerank", "chat_generation", "chat_petit", "glpi", "glpi_post", "web", "tout")
BOT_USER_ID = 999        # compte GLPI du pipeline (auteur de ses suivis)
REQUESTER_ID = 5         # demandeur des tickets de la doublure
TECHNICIAN_ID = 7

_WORD = re.compile(r"[a-zà-öø-ÿ0-9]{3,}", re.I)
_STOP = {
    "bonjour", "merci", "cordialement", "pour", "avec", "dans", "les", "des", "une", "est",
    "pas", "plus", "sur", "que", "qui", "mon", "ma", "mes", "vous", "nous", "depuis",
}


def _tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "") if w.lower() not in _STOP]


def _h(value: str) -> int:
    return int(hashlib.md5(value.encode("utf-8")).hexdigest(), 16)


def mock_embedding(text: str) -> list[float]:
    """Sac de mots + 4-grammes de caractères hachés, normalisé L2."""
    vec = [0.0] * EMBED_DIM
    toks = _tokens(text)
    for tok in toks:
        vec[_h("w:" + tok) % EMBED_DIM] += 1.0
        padded = f"_{tok}_"
        for i in range(len(padded) - 3):
            vec[_h("c:" + padded[i:i + 4]) % EMBED_DIM] += 0.35
    if not toks:
        vec[0] = 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_tokens(a)), set(_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def mock_rerank_score(query: str, document: str) -> float:
    """Échelle brute de type logit (≈ -5..10), comme bge-reranker-v2-gemma."""
    return round(16.0 * _jaccard(query, document) - 4.5, 4)


# --------------------------------------------------------------------------- #
# Réponses de chat : routage selon le prompt système
# --------------------------------------------------------------------------- #
def _json_from_user(user: str, key: str) -> str:
    match = re.search(rf"{key}\s*:\s*\n(.*?)(?:\n\n[A-ZÉ][^\n]*:\s*\n|\Z)", user, re.S)
    return match.group(1).strip() if match else ""


def _evaluation(system: str, user: str) -> str:
    demande = _json_from_user(user, "Demande")
    reponse = _json_from_user(user, "Réponse (?:générée|finale) à évaluer")
    reference = _json_from_user(user, "Réponse de référence du technicien")
    overlap = _jaccard(demande, reponse)
    generic = len(_tokens(reponse)) < 8
    good = overlap >= 0.06 and not generic and not reponse.rstrip().endswith("…")
    base = 4 if good else 2
    scores = {
        "pertinence": base + (1 if overlap > 0.15 else 0) if good else base,
        "exactitude": base,
        "completude": base if len(reponse) > 120 else 2,
        "faisabilite": base,
        "clarte": 4,
    }
    if "accord_reference" in system:
        scores["accord_reference"] = 4 if (not reference or _jaccard(reference, reponse) > 0.02) else 3
    scores = {k: max(1, min(5, int(v))) for k, v in scores.items()}
    verdict = "pass" if all(v >= 4 for k, v in scores.items() if k != "accord_reference") else "fail"
    return json.dumps({"scores": scores, "verdict": verdict,
                       "problemes": [] if verdict == "pass" else ["réponse trop générique"]},
                      ensure_ascii=False)


_RECENT = re.compile(r"(mise à jour|update|version|\b\d+\.\d+|0x[0-9a-f]{4,}|kb\d{6,}|depuis hier|nouvelle version)", re.I)


def mock_chat(system: str, user: str, temperature: float = 0.0) -> str:
    s = system.lower()
    if "tu tries les demandes" in s:                         # pretraitement.SYSTEM_TRIAGE
        return "OUI" if len(_tokens(user)) >= 5 else "NON"
    if "trop vague pour être traitée" in s:                  # pretraitement.SYSTEM_QUESTIONS
        return "Quel appareil est concerné ?\nQuel est le message d'erreur ?"
    if "un seul mot : oui ou non" in s:                     # recherche_web.SYSTEM_JUGE_WEB_OUINON
        return "OUI" if _RECENT.search(user.split(":", 1)[-1]) else "NON"
    if "requête courte de mots-clés pour chercher" in s:    # recherche_web.SYSTEM_REQUETE_WEB
        return " ".join(w for w in _tokens(user.split(":", 1)[-1]) if not w.startswith("<"))
    if "recherche sur internet" in s:                       # recherche_web.SYSTEM_JUGE_WEB
        demande = user.split(":", 1)[-1]
        web = bool(_RECENT.search(demande))
        mots = [w for w in _tokens(demande) if not w.startswith("<")][:6]
        return json.dumps({"web": web, "requete": " ".join(mots) if web else ""}, ensure_ascii=False)
    if "réponses candidates" in s:                          # chatbot.SYSTEM_SELECTION
        n = len(re.findall(r"(?m)^Réponse \d+:", user)) or 1
        return json.dumps({"meilleure": 1 + _h(user) % n, "acceptable": (_h(user) % 10) < 8})
    if "une intention" in s:                                # chatbot.SYSTEM_INTENTION
        message = user.split("Message de l'utilisateur :", 1)[-1].lower()
        if re.search(r"merci|fonctionne maintenant|c'est réglé", message) and "pas" not in message:
            intention = "resolu"
        elif re.search(r"toujours|pas mieux|même erreur|échoue encore", message):
            intention = "echec"
        elif re.search(r"technicien|appel|humain", message):
            intention = "technicien"
        else:
            intention = "precision"
        return json.dumps({"intention": intention})
    if "validées par les techniciens" in s:                 # chatbot.SYSTEM_ADAPTATION
        demande = _json_from_user(user, "Demande de l'utilisateur")
        solutions = re.findall(r"Solution validée \d+ \(ticket similaire : (.*?)\) :\n(.*?)(?=\n\nSolution validée|\Z)",
                               user, re.S)
        if not solutions or max(_jaccard(demande, t) for t, _ in solutions) < 0.12:
            return "AUCUNE"
        return "Voici la marche à suivre adaptée à votre demande :\n" + solutions[0][1].strip()
    if "données personnelles" in s:                       # pretraitement.SYSTEM_PII
        ents = []
        for m in re.finditer(r"\b(?:je suis|par|M\.|Mme)\s+([A-Z][a-zé]+(?:\s+[A-Z][a-zé]+)?)", user):
            ents.append({"texte": m.group(1), "type": "PERSONNE"})
        return json.dumps({"entites": ents}, ensure_ascii=False)
    if "chatbot de dépannage" in s:                         # pretraitement.SYSTEM_REWRITE
        clair = len(_tokens(user)) >= 5
        return json.dumps({
            "clair": clair,
            "reformulation": "" if clair else "",
            "categorie": "autre",
            "elements_manquants": [] if clair else ["Quel appareil est concerné ?"],
        }, ensure_ascii=False)
    if "critères essentiels, courts" in s:                  # bench_boucle.SYSTEM_CREATION_VERIFS
        return json.dumps({"points": [
            "La réponse traite le problème décrit.",
            "Les étapes sont concrètes.",
            "Aucune information n'est inventée.",
        ]}, ensure_ascii=False)
    if "un booléen par critère" in s:                       # bench_boucle.SYSTEM_VERIFICATION
        n = len(re.findall(r"(?m)^\d+\.\s", user.split("Critères", 1)[-1])) or 3
        reponse = user.split("Réponse proposée :", 1)[-1]
        # Convergence pseudo-aléatoire mais déterministe : ~70 % au premier essai.
        ok = (_h(reponse) % 10) < 7 or "corrigée" in reponse
        return json.dumps({"ok": [ok] + [True] * (n - 1)})
    if "paraphras" in s:                                     # banc_test.datasets
        texte = user.split(":", 1)[-1].strip()
        mots = texte.split()
        if len(mots) > 6:
            mots = mots[len(mots) // 3:] + mots[:len(mots) // 3]
        return "Signalement : " + " ".join(mots)
    if "applicable" in s and "ticket résolu" in s:          # adjudication de similarité
        nouveau = _json_from_user(user, "Nouveau ticket")
        candidat = _json_from_user(user, "Ticket résolu")
        return json.dumps({"applicable": _jaccard(nouveau, candidat) >= 0.2, "confiance": 3})
    if "évaluateur" in s:                                   # juges
        return _evaluation(system, user)
    # Génération / correction (bench_boucle) et appels libres.
    probleme = user.split(":", 1)[-1]
    mots = [w for w in _tokens(probleme)][:8]
    prefixe = "Réponse corrigée. " if "précédente" in user else ""
    return (prefixe + "1. Vérifier " + " ".join(mots[:4]) + ".\n2. Redémarrer le service lié à "
            + " ".join(mots[4:8]) + ".\n3. Si le problème persiste, contacter le support "
            "avec le message d'erreur exact.")


# --------------------------------------------------------------------------- #
# Serveur HTTP
# --------------------------------------------------------------------------- #
class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.faults: dict[str, tuple[str, float]] = {}
        self.calls: dict[str, int] = {}
        self.glpi_tickets: dict[int, dict] = {}
        self.web_results: list[dict] | None = None
        self.glpi_followups: list[dict] = []
        self.next_followup = 1
        self.glpi_suivis_supprimes: list[int] = []
        self.small_models: set[str] = set()


class MockHandler(BaseHTTPRequestHandler):
    state: _State  # injecté par MockServices
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------------ outils
    def log_message(self, format, *args):  # noqa: A002 - signature imposée
        return

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            return {}

    def _send(self, status: int, payload, raw: bytes | None = None) -> None:
        body = raw if raw is not None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _route(self, method: str, path: str, body: dict) -> str:
        if path.endswith("/v1/embeddings"):
            return "embeddings"
        if path.endswith("/rerank"):
            return "rerank"
        if path.rstrip("/").endswith("/search") and "/apirest.php" not in path:
            return "web"
        if path.endswith("/chat/completions"):
            model = str(body.get("model", ""))
            return "chat_petit" if model in self.state.small_models else "chat_generation"
        if "/apirest.php" in path:
            return "glpi_post" if method == "POST" else "glpi"
        return "autre"

    def _apply_fault(self, route: str) -> bool:
        """Retourne True si la requête a été entièrement traitée par la panne."""
        with self.state.lock:
            self.state.calls[route] = self.state.calls.get(route, 0) + 1
            fault, delay = self.state.faults.get(route) or self.state.faults.get("tout") or ("none", 0.0)
            if route == "glpi_post" and fault == "none":
                fault, delay = self.state.faults.get("glpi", ("none", 0.0))
        if fault == "none":
            return False
        if fault == "connexion_refusee":
            try:
                self.connection.shutdown(2)
            except OSError:
                pass
            self.close_connection = True
            return True
        if fault == "timeout":
            time.sleep(delay or 8.0)
            self.close_connection = True
            return True
        if fault == "500":
            self._send(500, {"error": "panne simulée"})
            return True
        if fault == "429":
            self.send_response(429)
            self.send_header("Retry-After", "1")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        if fault == "json_malformed":
            self._send(200, None, raw=b"{malforme")
            return True
        if fault == "vide":
            self._send(200, {})
            return True
        if fault == "lent":
            time.sleep(delay or 1.0)
            return False
        return False

    # ------------------------------------------------------------------ HTTP
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_PUT(self):
        self._dispatch("PUT")

    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        body = self._body() if method in {"POST", "PUT", "DELETE"} else {}
        route = self._route(method, parsed.path, body)
        if self._apply_fault(route):
            return
        try:
            if route == "embeddings":
                inputs = body.get("input", "")
                items = inputs if isinstance(inputs, list) else [inputs]
                self._send(200, {"data": [{"index": i, "embedding": mock_embedding(str(t))}
                                          for i, t in enumerate(items)],
                                 "model": body.get("model", "mock")})
            elif route == "rerank":
                pairs = body.get("pairs")
                if pairs is None:
                    pairs = [[body.get("query", ""), d] for d in body.get("documents", [])]
                results = [{"index": i, "score": mock_rerank_score(q, d)} for i, (q, d) in enumerate(pairs)]
                results.sort(key=lambda r: r["score"], reverse=True)
                self._send(200, {"results": results})
            elif route.startswith("chat"):
                messages = body.get("messages", [])
                system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
                user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                if not system and messages and messages[0].get("role") == "user":
                    system = messages[0].get("content", "")
                text = mock_chat(system, user, float(body.get("temperature") or 0.0))
                self._send(200, {
                    "id": "mock", "object": "chat.completion", "model": body.get("model", "mock"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len((system + user).split()),
                              "completion_tokens": len(text.split())},
                })
            elif route in {"glpi", "glpi_post"}:
                self._glpi(method, parsed, body)
            elif route == "web":
                query = parse_qs(parsed.query).get("q", [""])[0]
                results = self.state.web_results
                if results is None:
                    results = [{"title": f"Résultat {i} : {query}", "url": f"https://learn.microsoft.com/fr-fr/doc{i}",
                                "content": f"Pour {query}, installer le correctif cumulatif puis redémarrer ({i})."}
                               for i in range(1, 4)]
                self._send(200, {"query": query, "results": results})
            elif parsed.path.rstrip("/") == "/v1/models":
                self._send(200, {"data": [{"id": "mock"}]})
            else:
                self._send(404, {"error": "route inconnue"})
        except Exception as exc:  # une doublure ne doit jamais tuer le thread serveur
            self._send(500, {"error": f"{type(exc).__name__}"})

    # ------------------------------------------------------------------ GLPI
    def _glpi(self, method: str, parsed, body: dict) -> None:
        path = parsed.path.split("/apirest.php", 1)[-1].strip("/")
        if not self.headers.get("App-Token"):
            self._send(400, ["ERROR_APP_TOKEN_PARAMETERS_MISSING", "App-Token absent"])
            return
        if path == "initSession":
            self._send(200, {"session_token": "mock-session"})
            return
        if self.headers.get("Session-Token") != "mock-session":
            self._send(401, ["ERROR_SESSION_TOKEN_INVALID", "session invalide"])
            return
        st = self.state
        if path == "getGlpiConfig":
            self._send(200, {"glpi_version": "10.0-mock", "cfg_glpi": {"version": "10.0-mock"}})
        elif path == "getFullSession":
            self._send(200, {"session": {"glpiID": BOT_USER_ID, "glpiname": "bot"}})
        elif method == "GET" and re.fullmatch(r"Ticket/\d+/ITILFollowup", path):
            tid = int(path.split("/")[1])
            with st.lock:
                items = [dict(f) for f in st.glpi_followups if int(f.get("items_id", -1)) == tid]
            self._send(200, items)
        elif method == "PUT" and re.fullmatch(r"Ticket/\d+", path):
            tid = int(path.split("/")[1])
            data = body.get("input", {}) if isinstance(body, dict) else {}
            with st.lock:
                if tid in st.glpi_tickets and "status" in data:
                    st.glpi_tickets[tid]["status"] = int(data["status"])
            self._send(200, [{str(tid): tid in st.glpi_tickets, "message": ""}])
        elif path == "killSession":
            self._send(200, {})
        elif method == "GET" and re.fullmatch(r"Ticket/\d+", path):
            ticket = st.glpi_tickets.get(int(path.split("/")[1]))
            self._send(200, ticket) if ticket else self._send(404, ["ERROR_ITEM_NOT_FOUND", ""])
        elif method == "GET" and path == "search/Ticket":
            query = parse_qs(parsed.query)
            status = query.get("criteria[0][value]", [None])[0]
            start, end = (int(x) for x in query.get("range", ["0-99"])[0].split("-"))
            with st.lock:
                rows = [t for t in sorted(st.glpi_tickets.values(), key=lambda t: t["id"])
                        if status is None or str(t.get("status")) == str(status)]
            page = rows[start:end + 1]
            self._send(200, {"totalcount": len(rows), "count": len(page),
                             "data": [{"2": t["id"], "1": t["name"], "12": t["status"]} for t in page]})
        elif method == "DELETE" and path == "ITILFollowup":
            data = body.get("input", {}) if isinstance(body, dict) else {}
            fid = int(data.get("id", -1))
            with st.lock:
                avant = len(st.glpi_followups)
                st.glpi_followups[:] = [f for f in st.glpi_followups if int(f.get("id", -1)) != fid]
                st.glpi_suivis_supprimes.append(fid)
            self._send(200, [{str(fid): avant != len(st.glpi_followups), "message": ""}])
        elif method == "POST" and path == "ITILFollowup":
            data = body.get("input", {}) if isinstance(body, dict) else {}
            with st.lock:
                fid = st.next_followup
                st.next_followup += 1
                st.glpi_followups.append({"id": fid, "users_id": BOT_USER_ID, **data})
            self._send(201, {"id": fid, "message": ""})
        else:
            self._send(404, ["ERROR_RESOURCE_NOT_FOUND_NOR_COMMONDBTM", path])


class MockServices:
    """Démarre les doublures dans un thread ; à utiliser comme gestionnaire de contexte."""

    def __init__(self, small_model: str = "mock-petit", generation_model: str = "mock-generation"):
        self.state = _State()
        self.state.small_models.add(small_model)
        self.small_model = small_model
        self.generation_model = generation_model
        handler = type("BoundMockHandler", (MockHandler,), {"state": self.state})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # URLs au format attendu par pipeline_glpi / bench_boucle / pretraitement
    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def glpi_url(self) -> str:
        return self.base + "/apirest.php"

    def start(self) -> "MockServices":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> "MockServices":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------ pilotage
    def set_fault(self, route: str, fault: str, delay: float = 0.0) -> None:
        if route not in ROUTES or fault not in FAULTS:
            raise ValueError(f"panne inconnue : {route}/{fault}")
        with self.state.lock:
            self.state.faults = {} if fault == "none" else {route: (fault, delay)}

    def clear_faults(self) -> None:
        with self.state.lock:
            self.state.faults = {}

    def calls(self, route: str) -> int:
        with self.state.lock:
            return self.state.calls.get(route, 0)

    def add_ticket(self, ticket_id: int, name: str, content: str, status: int = 1) -> None:
        with self.state.lock:
            self.state.glpi_tickets[ticket_id] = {
                "id": ticket_id, "name": name, "content": content, "status": status,
                "users_id_recipient": REQUESTER_ID,
            }

    def add_user_followup(self, ticket_id: int, content: str, users_id: int = REQUESTER_ID,
                          private: bool = False) -> int:
        """Réponse de l'utilisateur (ou d'un technicien) dans les suivis d'un ticket."""
        with self.state.lock:
            fid = self.state.next_followup
            self.state.next_followup += 1
            self.state.glpi_followups.append({"id": fid, "itemtype": "Ticket", "items_id": int(ticket_id),
                                              "content": content, "is_private": int(private),
                                              "users_id": users_id})
        return fid

    def ticket_status(self, ticket_id: int) -> int | None:
        with self.state.lock:
            ticket = self.state.glpi_tickets.get(ticket_id)
            return int(ticket["status"]) if ticket else None

    def set_web_results(self, results: list[dict] | None) -> None:
        with self.state.lock:
            self.state.web_results = results

    def bot_followups(self, ticket_id: int) -> list[dict]:
        return [f for f in self.followups(ticket_id) if int(f.get("users_id", 0)) == BOT_USER_ID]

    def remove_ticket(self, ticket_id: int) -> None:
        with self.state.lock:
            self.state.glpi_tickets.pop(ticket_id, None)

    def followups(self, ticket_id: int | None = None) -> list[dict]:
        with self.state.lock:
            items = list(self.state.glpi_followups)
        if ticket_id is None:
            return items
        return [f for f in items if int(f.get("items_id", -1)) == int(ticket_id)]

    def env(self) -> dict[str, str]:
        """Variables d'environnement qui branchent le pipeline sur les doublures."""
        return {
            "EMBED_URL": self.base,
            "EMBED_MODEL": "mock-embedding",
            "RERANK_URL": self.base + "/rerank",
            "RERANK_MODEL": "mock-reranker",
            "GENERATION_LLM_URL": self.base + "/v1/chat/completions",
            "GENERATION_LLM_BASE_URL": self.base,
            "GENERATION_LLM_MODEL": self.generation_model,
            "SMALL_LLM_URL": self.base + "/v1/chat/completions",
            "SMALL_LLM_BASE_URL": self.base,
            "SMALL_LLM_MODEL": self.small_model,
            "WEB_SEARCH_URL": self.base,
        }

    def glpi_env(self) -> dict[str, str]:
        return {
            "GLPI_URL": self.glpi_url,
            "GLPI_APP_TOKEN": "mock-app-token",
            "GLPI_USER_TOKEN": "mock-user-token",
            "GLPI_USERNAME": "",
            "GLPI_PASSWORD": "",
            "GLPI_AUTH_MODE": "user_token",
        }
