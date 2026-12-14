"""06_memory : la boucle d'apprentissage du pipeline, de bout en bout.

Pour chaque paire (ticket X, paraphrase X') :
  1. X arrive dans GLPI (doublure) -> `once --ticket --live` -> réponse générée (branche 3)
     ou adaptée (branche 2) publiée, mise en file de validation (reponses_en_attente) ;
  2. un technicien valide : `valider <id> --oui --live` -> upsert dans Qdrant (collection
     de test) ; pour une paire témoin : `valider <id> --non` -> rien n'est ajouté ;
  3. X' arrive -> la solution validée de X doit être réutilisée : branche 1 (directe) ou 2
     (adaptée) avec le ticket X parmi les sources ; et ne doit PAS l'être pour la paire refusée.
La mémoire de départ est la base sans les tickets X, pour que seule la validation
puisse fournir la solution.
"""
from __future__ import annotations

import html
import sqlite3

from banc_test.metrics import wilson_ci
from banc_test.pipeline_exec import (DIRECT, GENERATIONS, REUTILISATION, current_config,
                                     run_pipeline, threshold_env)
from banc_test.suites.common import append_long_csv, ci, pct, table, unit_row, write_metrics

SUITE = "06_memory"


def run(context) -> None:
    from banc_test.datasets import index_rows, load_paraphrases, load_split
    from banc_test.mock_services import MockServices
    from banc_test.services import TestIndex, clean_text, configure_modules, parallel_map
    from banc_test.suites.s05_e2e import recommended_config

    configure_modules(context.services)
    base = load_split("base_random.csv")
    n_pairs = int(context.profile.get("memoire_paires", 4))
    paraphrases = load_paraphrases(context, base, max(n_pairs + 2, int(context.profile.get("paraphrases", 0))))
    pairs = [(row, paraphrases[row["ref"]]) for row in base if row["ref"] in paraphrases][:n_pairs]
    if not pairs:
        write_metrics(context, SUITE, {"titre": "Mémoire", "resume": ["Aucune paraphrase disponible."],
                                       "alertes": ["Suite non exécutée : aucune paraphrase."]})
        return
    excluded = {row["ref"] for row, _ in pairs}
    memory = [r for r in index_rows(base) if r["ref"] not in excluded]
    configs = {"actuelle": current_config()}
    rec = recommended_config(context)
    if rec:
        configs["recommandee"] = rec
    workdir = context.output / "tmp_memoire"
    rows, results = [], []
    context.log(SUITE, f"{len(pairs)} paire(s), configurations : {', '.join(configs)}")
    with MockServices() as glpi, TestIndex(context, "mem", memory) as index:
        base_env = {**context.services.pipeline_env(), **glpi.glpi_env(), "QDRANT_COLLECTION": index.name}

        def one(item):
            i, (row, para) = item
            decision_validation = "non" if i == len(pairs) - 1 and len(pairs) > 1 else "oui"
            db = workdir / f"paire-{i}.sqlite3"
            env = {**base_env, **threshold_env(configs.get("recommandee", configs["actuelle"]))}
            tid = 300000 + i
            text = clean_text(row["description"])
            glpi.add_ticket(tid, (row.get("titre") or "")[:60], "<p>" + html.escape(text) + "</p>")
            first = run_pipeline(context.root, ["once", "--ticket", str(tid), "--live", "--db", str(db)], env,
                                 workdir, ticket_id=str(tid), db_path=db, timeout=900)
            out = {"ref": row["ref"], "validation": decision_validation, "decision_x": first.decision,
                   "valide": False, "reutilise": {}, "detail": ""}
            pending = None
            if db.exists():
                with sqlite3.connect(db) as conn:
                    r = conn.execute("SELECT id, reponse FROM reponses_en_attente WHERE ticket_id=?",
                                     (str(tid),)).fetchone()
                    pending = (r[0], r[1]) if r else None
            if first.decision not in GENERATIONS | REUTILISATION or pending is None:
                out["detail"] = f"X non mis en file de validation (décision {first.decision})"
                return out
            flag = ["--oui", "--live"] if decision_validation == "oui" else ["--non"]
            validation = run_pipeline(context.root, ["valider", str(pending[0]), *flag, "--db", str(db)], env,
                                      workdir, db_path=db, timeout=300)
            out["valide"] = validation.exit_code == 0
            if not out["valide"]:
                out["detail"] = f"`valider` a échoué (code {validation.exit_code})"
                return out
            for name, config in configs.items():
                tid2 = 400000 + 1000 * list(configs).index(name) + i
                glpi.add_ticket(tid2, "", "<p>" + html.escape(para) + "</p>")
                env2 = {**base_env, **threshold_env(config)}
                second = run_pipeline(context.root, ["once", "--ticket", str(tid2), "--live"], env2,
                                      workdir / name, ticket_id=str(tid2), timeout=900)
                posted = [f for f in glpi.bot_followups(tid2) if not int(f.get("is_private", 0))]
                reused_x = bool(posted) and second.decision in REUTILISATION and str(tid) in second.sources
                out["reutilise"][name] = {"decision": second.decision, "solution_de_x": reused_x,
                                          "direct": reused_x and second.decision == DIRECT,
                                          "cosinus": second.cosine, "rerank": second.rerank,
                                          "duree": second.last_tour.get("duree_s")}
                glpi.remove_ticket(tid2)
            glpi.remove_ticket(tid)
            return out

        results = parallel_map(one, list(enumerate(pairs)), min(context.workers, 2))
    for res in results:
        for name, r in (res["reutilise"] or {"-": {}}).items():
            rows.append(unit_row(context.run_id, SUITE, f"{res['ref']}-{name}", {"configuration": name,
                                                                                  "validation": res["validation"]},
                                 ticket_ref=res["ref"], status="ok" if res["valide"] else "erreur",
                                 error=res["detail"], decision_x=res["decision_x"], valide=res["valide"],
                                 decision_paraphrase=r.get("decision"), reutilise_solution_x=r.get("solution_de_x"),
                                 cosinus=r.get("cosinus"), rerank=r.get("rerank")))
    append_long_csv(context.output / f"{SUITE}.csv", rows)

    accepted = [r for r in results if r["validation"] == "oui" and r["valide"]]
    refused = [r for r in results if r["validation"] == "non" and r["valide"]]
    table_rows, values = [], {}
    for name in configs:
        hits = sum(r["reutilise"].get(name, {}).get("solution_de_x", False) for r in accepted)
        direct = sum(r["reutilise"].get(name, {}).get("direct", False) for r in accepted)
        leaks = sum(r["reutilise"].get(name, {}).get("solution_de_x", False) for r in refused)
        values[name] = {"reutilisation_apres_validation": hits / len(accepted) if accepted else None,
                        "dont_directe": direct, "reutilisation_apres_refus": leaks}
        table_rows.append([name, f"{hits}/{len(accepted)}", f"{pct(hits / len(accepted) if accepted else None)} "
                           f"{ci(wilson_ci(hits, len(accepted)))}", f"{direct}/{hits}", f"{leaks}/{len(refused)}"])
    not_queued = [r for r in results if not r["valide"]]
    alerts = []
    if not_queued:
        alerts.append(f"{len(not_queued)} paire(s) n'ont pas pu aller jusqu'à la validation : "
                      + "; ".join(sorted({r['detail'] for r in not_queued})) + ".")
    for name, v in values.items():
        if v["reutilisation_apres_refus"]:
            alerts.append(f"[{name}] une réponse REFUSÉE a quand même été réutilisée.")
        if v["reutilisation_apres_validation"] is not None and v["reutilisation_apres_validation"] < 0.5:
            alerts.append(f"[{name}] la mémoire n'aide presque pas : une paraphrase d'un ticket validé ne "
                          f"réutilise la solution que dans {pct(v['reutilisation_apres_validation'])} des cas.")
    write_metrics(context, SUITE, {
        "titre": "Mémoire : validation humaine → Qdrant → réutilisation",
        "resume": [f"{len(pairs)} paire(s) testée(s) ; {len(accepted)} validation(s) acceptée(s), "
                   f"{len(refused)} refusée(s) (témoin)."],
        "tableaux": [table("Réutilisation de la solution validée par une paraphrase",
                           ["configuration", "réutilisée après --oui", "taux (IC95 Wilson)",
                            "dont branche 1 (directe)", "réutilisée après --non (doit être 0)"], table_rows)],
        "alertes": alerts, "valeurs": values,
    })
