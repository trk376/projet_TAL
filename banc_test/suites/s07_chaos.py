"""07_chaos : résilience du VRAI pipeline face à une panne de chaque dépendance.

Toutes les dépendances sont des doublures locales (LLM, embeddings, reranker, GLPI) sauf
Qdrant (local). On injecte une panne à la fois et on vérifie le comportement attendu :
  * embeddings / reranker / Qdrant en panne -> repli sur la génération (journal
    `recherche_fallback`), réponse produite, code retour 0 ;
  * LLM de génération en panne -> ESCALADE : message public « un technicien va prendre le
    relais » + note privée, code 0 (l'utilisateur n'est jamais laissé sans réponse) ;
  * petit LLM en panne -> l'anonymisation est impossible : échec CONTRÔLÉ (statut
    echec_non_rejouable, code 1, aucun suivi public : rien n'est envoyé sans anonymisation) ;
  * recherche internet en panne -> génération sans contexte web, réponse normale ;
  * GLPI en panne en lecture -> code 1, rien publié ; panne à l'ÉCRITURE du suivi ->
    pas de second envoi lors d'une nouvelle exécution (au plus une fois) ;
  * panne « lente » sous le délai -> comportement normal.
Indépendant des modèles : exécuté avec des doublures en mode réel comme en simulation.
"""
from __future__ import annotations

import html

from banc_test.metrics import mean
from banc_test.pipeline_exec import GENERATIONS, run_pipeline
from banc_test.suites.common import append_long_csv, num, pct, table, unit_row, write_metrics

SUITE = "07_chaos"
TEXTE = "L'imprimante HP du bureau 12 apparaît hors ligne depuis ce matin, erreur 0x6100004a."

FAUTES_RESEAU = ("connexion_refusee", "timeout", "500", "json_malformed", "vide")
DEPENDANCES = {
    "embeddings": ("embeddings", "repli"),
    "reranker": ("rerank", "repli"),
    "qdrant": ("qdrant", "repli"),
    "llm_generation": ("chat_generation", "escalade"),
    "llm_petit": ("chat_petit", "echec_controle"),
    "recherche_web": ("web", "normal"),
}


def run(context) -> None:
    from banc_test.datasets import index_rows, load_split
    from banc_test.mock_services import MockServices
    from banc_test.services import TestIndex

    # recherche + rerank toujours appelés, branches 1 et 2 désactivées : génération forcée
    timeouts = {"HTTP_TIMEOUT": "2", "LLM_TIMEOUT": "3", "EMBED_TIMEOUT": "3", "RERANK_TIMEOUT": "3",
                "HTTP_RETRIES": "2", "RETRY_DELAY": "0.1", "PREPROCESS_LLM_ENABLED": "1",
                "ROUTAGE_STRATEGIE": "rerank_toujours", "COS_PLANCHER": "-1", "SEUIL_DIRECT": "2",
                "SEUIL_ADAPTATION": "2", "WEB_TIMEOUT": "2", "LOG_LEVEL": "INFO"}
    rows, results = [], []
    workdir = context.output / "tmp_chaos"
    with MockServices() as mock, MockServices() as qdrant_fault:
        from banc_test.services import Services
        mock_services = Services.from_mock(mock)
        saved = context.services
        context.services = mock_services
        try:
            with TestIndex(context, "chaos", index_rows(load_split("base_random.csv"))[:20]) as index:
                base_env = {**mock_services.pipeline_env(), **mock.glpi_env(), **timeouts,
                            "QDRANT_COLLECTION": index.name}
                cases = [("aucune", "none", "normal")]
                for dep, (route, expected) in DEPENDANCES.items():
                    for fault in FAUTES_RESEAU:
                        cases.append((dep, fault, expected))
                    cases.append((dep, "lent", "normal"))
                cases += [("glpi_lecture", "500", "echec_controle"), ("glpi_lecture", "connexion_refusee", "echec_controle"),
                          ("glpi_ecriture", "500", "au_plus_une_fois"), ("glpi_ecriture", "timeout", "au_plus_une_fois")]
                for n, (dep, fault, expected) in enumerate(cases, start=1):
                    mock.clear_faults()
                    qdrant_fault.clear_faults()
                    env = dict(base_env)
                    if dep == "qdrant":
                        if fault == "lent":
                            env["QDRANT_URL"] = mock_services.qdrant_url  # Qdrant réel ; « lent » non simulable
                        else:
                            qdrant_fault.set_fault("tout", fault, delay=6.0)
                            env["QDRANT_URL"] = qdrant_fault.base
                    elif dep in DEPENDANCES:
                        mock.set_fault(DEPENDANCES[dep][0], fault, delay=6.0 if fault == "timeout" else 1.0)
                    tid = 700000 + n
                    mock.add_ticket(tid, "[BANC-TEST] chaos", f"<p>{html.escape(TEXTE)}</p>")
                    if dep == "glpi_lecture":
                        mock.set_fault("glpi", fault)
                    if dep == "glpi_ecriture":
                        mock.set_fault("glpi_post", fault, delay=4.0)
                    db = workdir / f"chaos-{n}.sqlite3"
                    run = run_pipeline(context.root, ["once", "--ticket", str(tid), "--live", "--db", str(db)], env,
                                       workdir, ticket_id=str(tid), db_path=db, timeout=240)
                    mock.clear_faults()
                    second = None
                    if dep == "glpi_ecriture":
                        second = run_pipeline(context.root, ["once", "--ticket", str(tid), "--live", "--db", str(db)],
                                              env, workdir, ticket_id=str(tid), db_path=db, timeout=240)
                    follow = mock.bot_followups(tid)
                    public = [f for f in follow if not int(f.get("is_private", 0))]
                    fallback = "fallback" in [s["statut"] for s in run.steps if s["etape"] == "recherche_fallback"]
                    checks = []
                    if run.traceback:
                        checks.append("traceback Python non maîtrisé")
                    if run.timeout:
                        checks.append("délai global dépassé")
                    if expected == "normal":
                        if run.exit_code != 0 or not public or run.branche_tentee not in GENERATIONS:
                            checks.append(f"traitement normal attendu (code {run.exit_code}, décision {run.decision})")
                        if fallback and dep != "aucune":
                            checks.append("repli inattendu")
                    elif expected == "repli":
                        if not fallback:
                            checks.append("pas de repli `recherche_fallback` journalisé")
                        if run.exit_code != 0 or not public:
                            checks.append(f"pas de réponse après repli (code {run.exit_code}, décision {run.decision})")
                    elif expected == "escalade":
                        if run.exit_code != 0 or run.decision != "escalade" or len(public) != 1:
                            checks.append(f"escalade attendue (code {run.exit_code}, décision {run.decision}, "
                                          f"{len(public)} suivi(s) public(s))")
                        if not any(s["etape"] == "avertissement" for s in run.steps):
                            checks.append("panne de génération non journalisée")
                    elif expected == "echec_controle":
                        if run.exit_code != 1 or run.status != "echec_non_rejouable" and dep != "glpi_lecture":
                            checks.append(f"échec contrôlé attendu (code {run.exit_code}, statut {run.status or '-'})")
                        if public:
                            checks.append("suivi public envoyé malgré la panne")
                    elif expected == "au_plus_une_fois":
                        if len(public) > 1:
                            checks.append(f"{len(public)} suivis publics : envoi répété")
                        if second is not None and second.decision not in {"erreur", "envoi_incertain"} and second.status not in {"envoi_incertain", "echec_non_rejouable"}:
                            checks.append(f"seconde exécution non bloquée ({second.status})")
                    ok = not checks
                    results.append({"dep": dep, "fault": fault, "expected": expected, "ok": ok,
                                    "duration": run.duration, "checks": checks})
                    rows.append(unit_row(context.run_id, SUITE, f"{dep}-{fault}", {"dependance": dep, "faute": fault},
                                         status="ok" if ok else "erreur", error="; ".join(checks),
                                         durations={"pipeline": run.duration}, attendu=expected,
                                         exit_code=run.exit_code, statut_pipeline=run.status,
                                         decision=run.decision, repli=fallback, suivis=len(follow),
                                         suivis_publics=len(public), conforme=ok,
                                         mode_execution="DOUBLURES_LOCALES"))
                    mock.remove_ticket(tid)
        finally:
            context.services = saved
    append_long_csv(context.output / f"{SUITE}.csv", rows)

    deps = list(dict.fromkeys(r["dep"] for r in results))
    faults = ["none", *FAUTES_RESEAU, "lent"]
    grid = []
    for dep in deps:
        line = [dep]
        for fault in faults:
            match = [r for r in results if r["dep"] == dep and r["fault"] == fault]
            line.append(("✔" if match[0]["ok"] else "✘") + f" {match[0]['duration']:.0f}s" if match else "—")
        grid.append(line)
    failures = [[r["dep"], r["fault"], r["expected"], "; ".join(r["checks"])] for r in results if not r["ok"]]
    conform = sum(r["ok"] for r in results)
    alerts = [f"{r['dep']} / {r['fault']} : {'; '.join(r['checks'])}" for r in results if not r["ok"]]
    slow = [r for r in results if r["duration"] > 60]
    if slow:
        alerts.append(f"{len(slow)} panne(s) font attendre plus d'une minute avant l'issue (retries × délais) : "
                      "un ticket bloque alors le polling pendant ce temps.")
    write_metrics(context, SUITE, {
        "titre": "Chaos : une panne à la fois, pipeline réel",
        "resume": [f"{conform}/{len(results)} scénarios conformes ({pct(conform / len(results))}). "
                   f"Durée moyenne jusqu'à l'issue : {num(mean(r['duration'] for r in results), 1)} s "
                   "(délais réduits : HTTP 2 s, LLM 3 s, 2 tentatives)."],
        "tableaux": [table("Conformité par dépendance et type de panne (✔ conforme, durée jusqu'à l'issue)",
                           ["dépendance", *faults], grid),
                     table("Scénarios non conformes", ["dépendance", "panne", "attendu", "constat"], failures)],
        "alertes": alerts, "valeurs": {"conformes": conform, "total": len(results)},
    })
