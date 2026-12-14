"""Exécution du VRAI pipeline (`pipeline_glpi.py`) en sous-processus et lecture du résultat.

Le pipeline lit sa configuration au démarrage (variables d'environnement prioritaires
sur .env, cf. local_env.py) : chaque exécution reçoit donc les paramètres à tester sans
modifier le .env de l'utilisateur. Le résultat est relu dans sa base SQLite : table
`tours` (route empruntée, scores, durées par tour), `journal_etapes` et `tickets_traites`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Branches du chatbot (chatbot.py)
DIRECT, ADAPTATION, GENERATION, GENERATION_WEB = "1_direct", "2_adaptation", "3_generation", "3_generation_web"
REUTILISATION = {DIRECT, ADAPTATION}
GENERATIONS = {GENERATION, GENERATION_WEB}
PANNES_PREFIXES = ("recherche_fallback", "generation:", "triage:", "adaptation:")


def route_du_tour(tour: dict) -> str:
    """Ce que l'utilisateur a reçu : une escalade reste une escalade, même si le chatbot a noté
    la branche de génération tentée (réponse générée jugée non fiable -> technicien)."""
    if tour.get("action") == "escalader":
        return "escalade"
    return tour.get("branche", "")


def branche_tentee(tour: dict) -> str:
    branche = tour.get("branche", "")
    if branche in GENERATIONS | REUTILISATION:
        return branche
    generation = (tour.get("details") or {}).get("generation") or {}
    return (generation.get("branche_tentee") or GENERATION) if generation else branche


@dataclass
class PipelineRun:
    exit_code: int | None
    duration: float
    status: str = ""
    stage: str = ""
    reason: str = ""
    decision: str = ""          # branche du dernier tour, ou bloque / erreur / timeout / deja_traite
    action: str = ""            # repondre | clarifier | escalader | clore | bloquer
    tours: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    public_text: str = ""
    private_text: str = ""
    cosine: float | None = None
    rerank: float | None = None
    score: float | None = None
    sources: list[str] = field(default_factory=list)
    timeout: bool = False
    traceback: bool = False
    stderr_tail: str = ""

    def step_seconds(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for step in self.steps:
            totals[step["etape"]] = totals.get(step["etape"], 0.0) + float(step["duree_s"])
        return totals

    def step_status(self, name: str) -> list[str]:
        return [s["statut"] for s in self.steps if s["etape"] == name]

    @property
    def llm_calls(self) -> int:
        return sum(1 for s in self.steps if s["etape"].startswith("llm_"))

    @property
    def last_tour(self) -> dict:
        return self.tours[-1] if self.tours else {}

    @property
    def branche_tentee(self) -> str:
        """Branche que le bot a suivie avant une éventuelle escalade (génération jugée non fiable)."""
        return branche_tentee(self.last_tour) if self.tours else self.decision

    @property
    def pannes(self) -> list[str]:
        """Services en erreur pendant le traitement (repli de recherche, génération, triage, adaptation)."""
        out = []
        for s in self.steps:
            raison = str(s.get("raison") or "")
            if s["etape"] == "recherche_fallback":
                out.append(raison or "recherche_fallback")
            elif s["etape"] == "avertissement" and raison.startswith(PANNES_PREFIXES):
                out.append(raison)
        return out

    @property
    def service_ko(self) -> bool:
        """Une panne a décidé de l'issue (recherche ou génération indisponible) : mesure non valable."""
        return any(p.startswith(("recherche_fallback", "generation")) for p in self.pannes)


def read_db(db_path: Path, ticket_id: str | None = None) -> tuple[tuple[str, str, str], list[dict], list[dict]]:
    if not db_path.exists():
        return ("", "", ""), [], []
    where = "ticket_id = ?" if ticket_id else "ticket_id LIKE 'local:%'"
    args = (ticket_id,) if ticket_id else ()
    try:
        with sqlite3.connect(db_path) as db:
            row = db.execute(f"SELECT statut, etape, raison FROM tickets_traites WHERE {where}",
                             args).fetchone()
            steps = db.execute(
                f"SELECT etape, duree_s, statut, raison FROM journal_etapes WHERE {where} ORDER BY id",
                args,
            ).fetchall()
            try:
                tours = db.execute(
                    f"""SELECT tour, action, branche, intention, score, cosinus, rerank, sources, strategie,
                               confiance, duree_s, appels_llm, details FROM tours WHERE {where} ORDER BY id""",
                    args).fetchall()
            except sqlite3.Error:
                tours = []
    except sqlite3.Error:
        return ("", "", ""), [], []
    status = tuple(str(x or "") for x in row) if row else ("", "", "")
    tour_dicts = []
    for t in tours:
        try:
            details = json.loads(t[12] or "{}")
        except ValueError:
            details = {}
        tour_dicts.append({"tour": t[0], "action": t[1], "branche": t[2], "intention": t[3], "score": t[4],
                           "cosinus": t[5], "rerank": t[6], "sources": [x for x in (t[7] or "").split("|") if x],
                           "strategie": t[8], "confiance": t[9], "duree_s": float(t[10] or 0.0),
                           "appels_llm": t[11], "details": details})
    return status, [{"etape": s[0], "duree_s": float(s[1]), "statut": s[2], "raison": s[3]}
                    for s in steps], tour_dicts


def classify(status: str, stage: str, reason: str, tours: list[dict]) -> str:
    if status == "bloque":
        return "bloque"
    if status == "echec_non_rejouable":
        return "erreur"
    if tours:
        return route_du_tour(tours[-1])
    if status in {"en_cours", "envoi_incertain"}:
        return "erreur"
    return status or "inconnu"


def _parse_stdout(stdout: str) -> tuple[str, str]:
    public = private = ""
    for line in stdout.split("\n[DRY-RUN] "):
        line = line.removeprefix("[DRY-RUN] ")
        if line.startswith("Suivi public : "):
            public = line.split(" : ", 1)[1].split("\n[TOUR]")[0].strip()
        elif line.startswith("Note privée : "):
            private = line.split(" : ", 1)[1].split("\n[TOUR]")[0].strip()
    return public, private


def run_pipeline(root: Path, args: list[str], env: dict[str, str], workdir: Path,
                 *, ticket_id: str | None = None, timeout: float = 600.0,
                 db_path: Path | None = None) -> PipelineRun:
    """Lance `pipeline_glpi.py <args>` ; `--db` est ajouté si absent."""
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = db_path or workdir / f"pipeline-{time.time_ns()}.sqlite3"
    log_path = db_path.with_suffix(".log")
    command = [sys.executable, str(root / "pipeline_glpi.py"), *args]
    if "--db" not in args and args and args[0] in {"once", "run", "valider", "en-attente", "chat"}:
        command += ["--db", str(db_path)]
    full_env = {**os.environ, **env, "PIPELINE_DB": str(db_path),
                "PIPELINE_LOG_FILE": str(log_path), "PYTHONUNBUFFERED": "1"}
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, cwd=root, env=full_env, capture_output=True,
                                   text=True, timeout=timeout, check=False)
        exit_code, stdout, stderr, timed_out = completed.returncode, completed.stdout, completed.stderr, False
    except subprocess.TimeoutExpired as exc:
        exit_code, timed_out = None, True
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    duration = time.perf_counter() - started
    (status, stage, reason), steps, tours = read_db(db_path, ticket_id)
    public, private = _parse_stdout(stdout)
    last = tours[-1] if tours else {}
    return PipelineRun(
        exit_code=exit_code, duration=duration, status=status, stage=stage, reason=reason,
        decision="timeout" if timed_out else classify(status, stage, reason, tours),
        action=last.get("action", ""), tours=tours, steps=steps, public_text=public, private_text=private,
        cosine=last.get("cosinus"), rerank=last.get("rerank"), score=last.get("score"),
        sources=last.get("sources", []), timeout=timed_out,
        traceback="Traceback (most recent call last)" in stderr, stderr_tail=stderr[-1500:],
    )


# --------------------------------------------------------------------------- #
# Paramètres du pipeline
# --------------------------------------------------------------------------- #
PARAM_ENV = {
    "strategie_routage": "ROUTAGE_STRATEGIE", "k": "VECTOR_CANDIDATES", "cos_plancher": "COS_PLANCHER",
    "seuil_haut": "SEUIL_HAUT", "seuil_direct": "SEUIL_DIRECT", "seuil_direct_cos": "SEUIL_DIRECT_COS",
    "seuil_adaptation": "SEUIL_ADAPTATION", "calib_a": "RERANK_CALIB_A", "calib_b": "RERANK_CALIB_B",
    "adaptation_modele": "ADAPTATION_MODELE", "generation_strategie": "GENERATION_STRATEGIE",
    "temperature": "LLM_TEMPERATURE", "max_iter": "LLM_MAX_ITER", "best_of_n": "BEST_OF_N",
    "selection_modele": "SELECTION_MODELE", "budget_s": "REPONSE_BUDGET_S",
    "guidee_verification": "GUIDEE_VERIFICATION", "pretraitement_mode": "PRETRAITEMENT_MODE",
    "web_juge_mode": "WEB_JUGE_MODE", "incertain": "GENERATION_INCERTAINE",
    "embed_consigne": "EMBED_CONSIGNE", "adaptation_sources": "ADAPTATION_SOURCES",
}


def threshold_env(config: dict) -> dict[str, str]:
    """Paramètres du pipeline (routage, génération) sous forme de variables d'environnement."""
    return {env: str(config[key]) for key, env in PARAM_ENV.items() if config.get(key) is not None}


def current_config() -> dict:
    """Configuration actuelle lue dans l'environnement / .env (valeurs par défaut de chatbot.py)."""
    import chatbot

    cfg = chatbot.ConfigChatbot.depuis_env()
    return {key: getattr(cfg, attr) for key, attr in (
        ("strategie_routage", "strategie_routage"), ("k", "k"), ("cos_plancher", "cos_plancher"),
        ("seuil_haut", "seuil_haut"), ("seuil_direct", "seuil_direct"), ("seuil_direct_cos", "seuil_direct_cos"),
        ("seuil_adaptation", "seuil_adaptation"), ("calib_a", "calib_a"), ("calib_b", "calib_b"),
        ("adaptation_modele", "adaptation_modele"), ("generation_strategie", "generation_strategie"),
        ("temperature", "temperature"), ("max_iter", "max_iter"), ("best_of_n", "best_of_n"),
        ("selection_modele", "selection_modele"), ("budget_s", "budget_s"),
        ("pretraitement_mode", "pretraitement_mode"), ("web_juge_mode", "web_juge_mode"),
        ("incertain", "incertain"))} | {"guidee_verification": int(cfg.guidee_verification), "embed_consigne": int(cfg.embed_consigne)}


def config_label(config: dict) -> str:
    return (f"{config.get('strategie_routage')} k={config.get('k')} direct≥{config.get('seuil_direct')} "
            f"adapt≥{config.get('seuil_adaptation')} | {config.get('generation_strategie')} "
            f"T={config.get('temperature')} it={config.get('max_iter')}"
            + (f" vérif={config.get('guidee_verification')}" if config.get('generation_strategie') == "guidee" else "")
            + f" | prétrait. {config.get('pretraitement_mode', 'complet')} | web {config.get('web_juge_mode', 'un_appel')}")
