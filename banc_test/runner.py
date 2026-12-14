from __future__ import annotations

import json
import os
import shutil
import signal
import time
import traceback
from pathlib import Path

from banc_test.config import env_snapshot, load_grid, merge_profile
from banc_test.report import git_hash, make_notebook, make_report
from banc_test.safety import validate_glpi_url
from banc_test.services import Context, Services, configure_modules
from banc_test.suites import (s00_env, s01_preprocess, s02_similarity, s03_routing, s04_generation,
                              s05_e2e, s06_memory, s07_chaos, s08_load, s09_chatbot,
                              s10_representation, s11_adaptation_k)
from banc_test.suites.common import write_metrics

ROOT = Path(__file__).resolve().parent.parent
RESULTATS = ROOT / "resultats"

SUITE_RUNNERS = {
    "00_env": s00_env.run,
    "01_preprocess": s01_preprocess.run,
    "02_similarity": s02_similarity.run,
    "03_routing": s03_routing.run,
    "04_generation": s04_generation.run,
    "05_e2e_glpi": s05_e2e.run,
    "06_memory": s06_memory.run,
    "07_chaos": s07_chaos.run,
    "08_load": s08_load.run,
    "09_chatbot": s09_chatbot.run,
    "10_representation": s10_representation.run,
    "11_adaptation_k": s11_adaptation_k.run,
}

REQUIREMENTS = {
    "00_env": (),
    "01_preprocess": ("small_llm",),
    "02_similarity": ("qdrant", "embeddings", "reranker", "generation_llm", "juge"),
    "03_routing": ("qdrant", "embeddings", "reranker", "generation_llm", "juge"),
    "04_generation": ("generation_llm", "small_llm", "juge", "embeddings"),
    "05_e2e_glpi": ("qdrant", "embeddings", "reranker", "generation_llm", "small_llm", "juge"),
    "06_memory": ("qdrant", "embeddings", "reranker", "generation_llm", "small_llm"),
    "07_chaos": ("qdrant",),
    "08_load": ("qdrant", "embeddings", "reranker", "generation_llm", "small_llm"),
    "09_chatbot": ("generation_llm", "small_llm", "juge"),
    "10_representation": ("qdrant", "embeddings", "reranker", "small_llm", "juge"),
    "11_adaptation_k": ("generation_llm", "juge"),
}


# --------------------------------------------------------------------------- #
# Estimation du coût
# --------------------------------------------------------------------------- #
def estimate(profile: dict, grid: dict, suites: list[str]) -> dict:
    """Ordres de grandeur (appels et durée) ; les caches réduisent fortement les relances."""
    p, g = profile, grid
    temps = len(p.get("temperatures", g["generation"]["temperature"]))
    reps = int(p.get("repetitions", 1))
    w = max(1, int(p.get("workers", 1)))
    traces = int(p.get("tickets_generation", 20)) * temps * reps
    n_sim = int(p.get("paraphrases", 0)) + int(p.get("quasi_doublons", 0)) + 25 + 10 + 20
    configs = len(p.get("e2e_configurations", ["actuelle"]))
    e2e_runs = (int(p.get("e2e_cas", 20)) + 6) * configs + 4
    load_runs = len(p.get("charge_concurrence", [1])) * int(p.get("charge_requetes_par_niveau", 4))
    llm_per_pipeline = 6.5  # 2 prétraitement + juge web + ~3,5 boucle (moins en branches 1/2)
    n_best = max([int(x) for x in g["generation"].get("best_of_n", [1])] or [1])
    n_sel = len(g["generation"].get("selection_modele", ["petit"]))
    gen_per_trace = 4.5 + (n_best - 1) + (n_best - 1) * n_sel
    n_strat_variants = int(p.get("max_iter_max", 3)) + 1 + len(g["generation"].get("best_of_n", [])) * n_sel
    adapt = int(p.get("chatbot_adaptation_cas", 8))
    per = {
        "00_env": {"llm": 4 * int(p.get("sondes_env", 5)), "secondes": 30},
        "01_preprocess": {"llm": (24 + 2 * int(p.get("corpus_pretraitement_llm", 100))) if p.get("pretraitement_llm", True) else 0},
        "02_similarity": {"llm": int(p.get("paraphrases", 0)) + 2 * (n_sim - 20), "embeddings": 75 + n_sim},
        "03_routing": {"llm": 0},
        "04_generation": {"llm": int(traces * gen_per_trace) + 2 * int(traces * n_strat_variants * 0.6
                                                                          + 3 * int(p.get("tickets_generation", 20)))},
        "05_e2e_glpi": {"llm": int(e2e_runs * llm_per_pipeline + e2e_runs * 0.6 + 12 * llm_per_pipeline)},
        "06_memory": {"llm": int(int(p.get("memoire_paires", 4)) * (llm_per_pipeline * (1 + configs)))},
        "07_chaos": {"llm": 0, "secondes": 420},
        "08_load": {"llm": int(load_runs * llm_per_pipeline)},
        "10_representation": {"llm": 300 + 150, "embeddings": 6 * (300 + n_sim)},
        "11_adaptation_k": {"llm": 2 * 2 * 90},
        "09_chatbot": {"llm": 28 * 2 + 16 * 2 + int(p.get("chatbot_tickets_reels", 10)) * 2 + 13 + adapt * 2 * 2 * 2},
    }
    total_llm = sum(per[s]["llm"] for s in suites if s in per)
    seconds = sum(per[s].get("secondes", 0) for s in suites if s in per) + total_llm * 2.2 / min(w, 4)
    return {"suites": {s: per[s] for s in suites if s in per}, "appels_llm": total_llm, "secondes": seconds,
            "traces_generation": traces, "executions_pipeline_e2e": e2e_runs, "executions_charge": load_runs}


def print_plan(profile_name: str, suites: list[str], profile: dict) -> dict:
    cost = estimate(profile, load_grid(), suites)
    print(f"Profil : {profile_name} | workers={profile.get('workers')} | suites : {', '.join(suites)}")
    for suite in suites:
        info = cost["suites"].get(suite, {})
        print(f"  {suite:<14} appels LLM ≈ {info.get('llm', 0)}")
    print(f"Traces de génération : {cost['traces_generation']} | exécutions E2E du pipeline : "
          f"{cost['executions_pipeline_e2e']} | exécutions de charge : {cost['executions_charge']}")
    print(f"Total ≈ {cost['appels_llm']} appels LLM, durée ≈ {cost['secondes'] / 3600:.1f} h "
          "(ordre de grandeur, sans cache ; une relance réutilise traces, jugements et embeddings)")
    return cost


# --------------------------------------------------------------------------- #
# Prévol
# --------------------------------------------------------------------------- #
def preflight_service(name: str, services: Services | None = None) -> tuple[bool, str]:
    import requests

    services = services or Services.from_env()
    try:
        if name == "glpi":
            import tempfile

            import pipeline_glpi
            with tempfile.TemporaryDirectory(prefix="banc-glpi-") as directory:
                client = pipeline_glpi.GLPIClient(db_path=str(Path(directory) / "p.sqlite3"))
                try:
                    version = client.ouvrir()
                finally:
                    client.fermer()
            return True, f"API GLPI OK (version {version})"
        if name == "qdrant":
            r = requests.get(services.qdrant_url + "/collections", timeout=5)
        elif name == "embeddings":
            if not services.embed_url:
                return False, "EMBED_URL non configurée"
            r = requests.post(services.embed_url + "/v1/embeddings",
                              json={"model": services.embed_model, "input": "sonde"}, timeout=30)
        elif name == "reranker":
            if not services.rerank_url:
                return False, "RERANK_URL non configurée"
            r = requests.post(services.rerank_url, json={"model": services.rerank_model,
                                                         "pairs": [["sonde", "sonde"]], "top_n": 1}, timeout=30)
        else:
            base, model = {"generation_llm": (services.gen_base_url, services.gen_model),
                           "small_llm": (services.small_base_url, services.small_model),
                           "juge": (services.judge_base_url, services.judge_model)}[name]
            if not base:
                return False, "URL non configurée"
            r = requests.post(base + "/v1/chat/completions", json={
                "model": model, "messages": [{"role": "user", "content": "Réponds OK."}],
                "max_tokens": 5, "temperature": 0.0}, timeout=60)
        r.raise_for_status()
        return True, f"OK {r.status_code}"
    except Exception as exc:
        return False, f"KO {type(exc).__name__}: {str(exc)[:200]}"


def make_run_id(profile: str, simulate: bool = False) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"{stamp}-{'SIMULATION' if simulate else 'REEL'}-{profile}-{os.getpid()}"


def archive_suite_outputs(output: Path, suite: str) -> Path | None:
    """Déplace les fichiers d'une suite (NN_*, metriques/NN_*.json) avant de la relancer : ses CSV sont
    écrits en ajout, une relance sans archivage doublerait les lignes."""
    prefix = suite[:3]  # "05_"
    files = [p for p in output.glob(f"{prefix}*") if p.is_file()]
    files += [p for p in (output / "metriques").glob(f"{prefix}*.json")]
    if not files:
        return None
    target = output / f"precedent_{suite}_{time.strftime('%Y%m%d-%H%M%S')}"
    target.mkdir()
    for path in files:
        shutil.move(str(path), target / path.name)
    return target


# --------------------------------------------------------------------------- #
# Exécution
# --------------------------------------------------------------------------- #
def profil_du_run(run_id: str) -> str | None:
    """Profil d'origine d'un run (dans son identifiant, sinon dans config_snapshot.json)."""
    for name in ("quick", "standard", "full"):
        if f"-{name}-" in run_id:
            return name
    path = RESULTATS / run_id / "config_snapshot.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("profile")
        except ValueError:
            return None
    return None


def run(profile_name: str | None, suites: list[str] | None = None, max_hours: float | None = None,
        workers: int | None = None, resume: str | None = None, simulate: bool = False,
        yes: bool = False, no_cache: bool = False, allow_external_test_hosts: bool = False) -> str:
    from banc_test.datasets import build_datasets, datasets_up_to_date

    if resume:
        # une reprise garde le profil du run d'origine : sinon des suites « quick » remplaceraient
        # des résultats « full » dans le même dossier
        origine = profil_du_run(resume)
        if profile_name is None:
            profile_name = origine
        elif origine and profile_name != origine:
            raise ValueError(f"le run {resume} a été lancé avec le profil {origine}, pas {profile_name} : "
                             "omettre --profile pour reprendre avec le même profil.")
    profile_name = profile_name or "quick"
    profile = merge_profile(profile_name)
    if max_hours is not None:
        profile["max_hours"] = max_hours
    if workers is not None:
        profile["workers"] = workers
    selected = suites or profile["suites"]
    unknown = [s for s in selected if s not in SUITE_RUNNERS]
    if unknown:
        raise ValueError(f"Suite(s) inconnue(s) : {unknown}. Disponibles : {list(SUITE_RUNNERS)}")
    if not datasets_up_to_date(profile["seed"]):
        print("[datasets] anonymisation et découpage base/test du corpus")
        build_datasets(profile["seed"])
    cost = print_plan(profile_name, selected, profile)
    if not simulate and not yes:
        raise PermissionError("Exécution réelle interdite sans --yes après lecture du plan.")
    if os.getenv("BANC_TEST_GLPI_REEL") == "1":  # sinon 05/06/07 n'utilisent que la doublure GLPI
        validate_glpi_url(os.getenv("GLPI_URL", "http://localhost:8081/apirest.php"),
                          verbose_override=allow_external_test_hosts)

    run_id = resume or make_run_id(profile_name, simulate)
    os.environ["BANC_TEST_SIMULATION"] = "1" if simulate else "0"
    output = RESULTATS / run_id
    if resume and not output.is_dir():
        raise FileNotFoundError(f"Run à reprendre introuvable : {output}")
    output.mkdir(parents=True, exist_ok=True)
    previous = {}
    if resume and (output / "config_snapshot.json").exists():
        previous = json.loads((output / "config_snapshot.json").read_text(encoding="utf-8"))
    mock = None
    if simulate:
        from banc_test.mock_services import MockServices
        mock = MockServices().start()
        services = Services.from_mock(mock)
    else:
        services = Services.from_env()
    context = Context(run_id=run_id, output=output, profile=profile, root=ROOT, simulate=simulate,
                      no_cache=no_cache, services=services, mock=mock, params=load_grid())
    configure_modules(services)  # aucune suite ne doit joindre un service non prévu (ex. réel en simulation)
    snapshot = {
        "run_id": run_id, "profile": profile_name, "parameters": profile, "grille": context.params,
        "suites": selected, "seed": profile["seed"], "git_hash": git_hash(ROOT),
        "environment": env_snapshot(), "simulate": simulate, "estimation": cost,
        "services": {k: v for k, v in vars(services).items()},
        "juge_independant": services.judge_independent,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if previous:  # reprise : le rapport couvre toutes les suites du run d'origine
        snapshot["suites"] = [s for s in SUITE_RUNNERS
                              if s in previous.get("suites", []) or s in selected]
        snapshot["created_at"] = previous.get("created_at", snapshot["created_at"])
        snapshot["reprises"] = previous.get("reprises", []) + [
            {"le": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "suites": selected,
             "git_hash": snapshot["git_hash"]}]
    (output / "config_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    interrupted = [False]

    def on_interrupt(signum, frame):
        if interrupted[0]:
            raise KeyboardInterrupt
        interrupted[0] = True
        print("\nInterruption demandée : fin de la suite en cours puis rapport partiel "
              "(Ctrl-C à nouveau pour forcer).", flush=True)

    previous_handler = signal.signal(signal.SIGINT, on_interrupt)
    start = time.monotonic()
    deadline = start + float(profile["max_hours"]) * 3600
    stop_reason = "termine"
    statuses: dict[str, str] = dict(previous.get("etats_suites", {}))
    explicit = set(suites or ())
    try:
        for suite in selected:
            if interrupted[0]:
                stop_reason = "interruption"
                break
            if time.monotonic() >= deadline:
                stop_reason = "limite_max_hours"
                break
            metrics_path = output / "metriques" / f"{suite}.json"
            previous_state = None
            if resume and metrics_path.exists():
                previous_state = json.loads(metrics_path.read_text(encoding="utf-8")).get("etat", "executee")
                if previous_state not in ("ignoree", "erreur") and suite not in explicit:
                    print(f"[{suite}] déjà présente (reprise) : sautée", flush=True)
                    statuses.setdefault(suite, "executee")
                    continue
            needed = REQUIREMENTS.get(suite, ())
            if simulate:
                needed = tuple(n for n in needed if n == "qdrant")
            if suite == "01_preprocess" and not profile.get("pretraitement_llm", True):
                needed = ()
            failed = []
            for name in needed:
                ok, detail = preflight_service(name, services)
                if not ok:
                    failed.append(f"{name} : {detail}")
            if failed and previous_state not in (None, "ignoree", "erreur"):
                # reprise : on ne remplace pas un résultat valide par une suite ignorée
                print(f"[{suite}] non relancée — prévol KO, résultats précédents conservés : "
                      f"{'; '.join(failed)}", flush=True)
                statuses[suite] = previous_state
                continue
            if failed:
                print(f"[{suite}] ignorée — prévol KO : {'; '.join(failed)}", flush=True)
                statuses[suite] = "ignoree"
                write_metrics(context, suite, {"titre": suite, "etat": "ignoree",
                                               "alertes": [f"Suite non exécutée, service(s) indisponible(s) : "
                                                           f"{'; '.join(failed)}"]})
                continue
            if previous_state is not None:  # services OK : on archive seulement maintenant
                archived = archive_suite_outputs(output, suite)
                if archived:
                    print(f"[{suite}] relancée : anciens fichiers déplacés dans {archived.name}/", flush=True)
            print(f"[{suite}] lancement", flush=True)
            suite_started = time.monotonic()
            try:
                SUITE_RUNNERS[suite](context)
                statuses[suite] = "executee"
            except Exception as exc:
                statuses[suite] = "erreur"
                trace = traceback.format_exc()
                (output / f"{suite}_erreur.log").write_text(trace, encoding="utf-8")
                print(f"[{suite}] ERREUR : {type(exc).__name__}: {exc} (trace : {suite}_erreur.log)", flush=True)
                write_metrics(context, suite, {"titre": suite, "etat": "erreur",
                                               "alertes": [f"La suite a échoué : {type(exc).__name__}: {exc}. "
                                                           f"Trace complète dans {suite}_erreur.log."]})
            print(f"[{suite}] terminée en {time.monotonic() - suite_started:.0f} s", flush=True)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if mock is not None:
            mock.stop()
        for tmp in output.glob("tmp_*"):
            shutil.rmtree(tmp, ignore_errors=True)
    snapshot.update({"stop_reason": stop_reason, "elapsed_seconds": time.monotonic() - start,
                     "etats_suites": statuses})
    (output / "config_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    make_report(run_id, output, ROOT, snapshot)
    make_notebook(output)
    print(f"Rapport : {output / 'rapport.md'}")
    return run_id
