"""00_env : disponibilité, latence et cohérence de configuration des services."""
from __future__ import annotations

import os
import time

import requests

from banc_test.metrics import mean, percentiles
from banc_test.suites.common import append_long_csv, num, table, unit_row, write_metrics

SUITE = "00_env"


def _probe(name: str, func, repeats: int) -> tuple[list[float], list[str], object]:
    durations, errors, last = [], [], None
    for _ in range(repeats):
        started = time.perf_counter()
        try:
            last = func()
            durations.append(time.perf_counter() - started)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
    return durations, errors, last


def run(context) -> None:
    import pipeline_glpi

    from banc_test.services import chat

    s = context.services
    repeats = int(context.profile.get("sondes_env", 5))
    rows, lines, alerts = [], [], []
    info: dict = {}

    def emb():
        return pipeline_glpi.embed("sonde banc de test : imprimante hors ligne")

    def rr():
        class P:
            def __init__(self, t):
                self.payload = {"ticket": t}
        ranked = pipeline_glpi.reranker(
            "L'imprimante du bureau 12 n'imprime plus",
            [P("Imprimante hors ligne au bureau 12, impression impossible"),
             P("Demande de réservation d'une salle de réunion")],
        )
        return [score for _, score in ranked]

    probes = {
        "embeddings": emb,
        "reranker": rr,
        "llm_generation": lambda: chat(s.gen_base_url, s.gen_model, "Réponds OK.", "OK ?", max_tokens=5),
        "llm_petit": lambda: chat(s.small_base_url, s.small_model, "Réponds OK.", "OK ?", max_tokens=5),
    }
    if s.judge_independent:
        probes["juge"] = lambda: chat(s.judge_base_url, s.judge_model, "Réponds OK.", "OK ?", max_tokens=5)

    def qdrant():
        r = requests.get(s.qdrant_url + "/collections", timeout=5)
        r.raise_for_status()
        return [c["name"] for c in r.json()["result"]["collections"]]

    probes["qdrant"] = qdrant
    results = {}
    for name, func in probes.items():
        durations, errors, last = _probe(name, func, repeats)
        results[name] = (durations, errors, last)
        for i, d in enumerate(durations):
            rows.append(unit_row(context.run_id, SUITE, f"{name}-{i + 1}", {}, status="ok",
                                 durations={"sonde": d}, service=name))
        for e in errors:
            rows.append(unit_row(context.run_id, SUITE, f"{name}-erreur", {}, status="erreur",
                                 error=e, service=name))

    # GLPI réel : informatif seulement (les tests E2E utilisent une doublure GLPI).
    glpi_state = "non testé (simulation)"
    if not context.simulate:
        try:
            from banc_test.runner import preflight_service

            ok, detail = preflight_service("glpi")
            glpi_state = detail if ok else f"indisponible ({detail})"
        except Exception as exc:
            glpi_state = f"indisponible ({type(exc).__name__})"

    # ---- cohérence de configuration
    emb_vec = results["embeddings"][2]
    if isinstance(emb_vec, list):
        info["dimension_embedding"] = len(emb_vec)
        prod = os.getenv("QDRANT_COLLECTION", "tickets_resolus")
        try:
            r = requests.get(f"{s.qdrant_url}/collections/{prod}", timeout=5)
            if r.ok:
                size = r.json()["result"]["config"]["params"]["vectors"].get("size")
                count = r.json()["result"].get("points_count")
                info["collection_production"] = {"nom": prod, "dimension": size, "points": count}
                if size and size != len(emb_vec) and not context.simulate:
                    alerts.append(f"La collection {prod} a des vecteurs de taille {size} mais le "
                                  f"modèle d'embedding en produit {len(emb_vec)} : recherche impossible.")
                if count is not None and count < 20 and not context.simulate:
                    alerts.append(f"La mémoire de production {prod} ne contient que {count} ticket(s) : "
                                  "la réutilisation ne peut presque jamais se déclencher en production.")
        except Exception:
            pass
    scores = results["reranker"][2]
    if isinstance(scores, list) and len(scores) == 2:
        info["reranker_scores_sonde"] = {"pertinent": scores[0], "non_pertinent": scores[1]}
        seuil = float(os.getenv("SEUIL_RERANK", "0.75"))
        if (max(scores) > 1.0 or min(scores) < 0.0) and 0.0 <= seuil <= 1.0:
            alerts.append(f"Le reranker renvoie des scores bruts (logits, ici {scores[0]:.2f} / "
                          f"{scores[1]:.2f}) alors que SEUIL_RERANK={seuil} suppose une échelle 0..1 : "
                          "le seuil actuel laisse passer presque tout. Voir 03_routing.")
    collections = results["qdrant"][2]
    if isinstance(collections, list):
        orphans = [c for c in collections if c.startswith("test_")]
        info["collections_test_orphelines"] = len(orphans)
        if orphans:
            alerts.append(f"{len(orphans)} collection(s) de test orpheline(s) dans Qdrant : "
                          "`python -m banc_test clean`.")

    table_rows = []
    for name, (durations, errors, _) in results.items():
        p = percentiles(durations) if durations else {}
        table_rows.append([name, f"{len(durations)}/{repeats}", num(mean(durations), 3) if durations else "n/a",
                           num(p.get("p95"), 3) if durations else "n/a", errors[0] if errors else ""])
        if errors:
            alerts.append(f"Service {name} en erreur : {errors[0]}")
    lines.append(f"GLPI réel : {glpi_state}.")
    if "dimension_embedding" in info:
        lines.append(f"Dimension des embeddings : {info['dimension_embedding']}.")
    if "collection_production" in info:
        c = info["collection_production"]
        lines.append(f"Collection de production `{c['nom']}` : {c['points']} point(s), dimension {c['dimension']} "
                     "(lecture seule).")
    append_long_csv(context.output / f"{SUITE}.csv", rows)
    write_metrics(context, SUITE, {
        "titre": "Environnement et cohérence de configuration",
        "resume": lines,
        "tableaux": [table("Disponibilité et latence des services (s)",
                           ["service", "succès", "moyenne", "p95", "première erreur"], table_rows)],
        "alertes": alerts,
        "valeurs": {**info, "services_ko": [n for n, (_, e, _) in results.items() if e]},
    })
