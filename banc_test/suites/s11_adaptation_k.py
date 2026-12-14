"""11_adaptation_k : combien de solutions proches donner au LLM qui adapte (branche 2) ?

Cas réalistes de branche 2, tirés de 02_observations.jsonl : pour chaque requête, on RETIRE le
ticket d'origine des candidats (le doublon exact n'est plus en mémoire), on garde les 3 premiers
voisins, on calcule leur probabilité avec la calibration de 03_routing, et on ne garde que les cas
qui tombent en branche 2 (au-dessus du seuil d'adaptation, pas en branche 1).

Pour k = 1, 2, 3 (ADAPTATION_SOURCES), le gros LLM adapte les k meilleures sources ; la réponse
(ou AUCUNE) est jugée contre la réponse du technicien. On mesure :
  - réponse correcte : adaptée ET validée par le juge ;
  - adaptée à tort : aucune des k sources n'était applicable, mais une réponse a été publiée ;
  - temps d'adaptation.
Si un cas n'a que 1 ou 2 sources au-dessus du seuil, les k plus grands donnent le même prompt :
la même réponse est réutilisée (pas d'appel en double).
"""
from __future__ import annotations

import json

import chatbot
from banc_test.metrics import percentiles, wilson_ci
from banc_test.suites.common import append_long_csv, ci, num, pct, table, unit_row, write_metrics

SUITE = "11_adaptation_k"
KS = (1, 2, 3)


def _config(context) -> chatbot.ConfigChatbot:
    """Seuils et calibration recommandés par 03_routing de ce run (sinon ceux du .env)."""
    path = context.output / "metriques" / "03_routing.json"
    rec = json.loads(path.read_text(encoding="utf-8")).get("recommandation", {}) if path.exists() else {}
    over = {k: rec[k] for k in ("seuil_direct", "seuil_direct_cos", "seuil_adaptation", "calib_a", "calib_b")
            if rec.get(k) is not None}
    return chatbot.ConfigChatbot.depuis_env(**over)


def selectionner(source, cfg, base: dict, test: dict) -> list[dict]:
    from banc_test.datasets import strip_author
    from banc_test.services import clean_text

    def reference(obs) -> str:
        if obs.get("source") in base:                         # paraphrase, (quasi-)doublon
            return strip_author(base[obs["source"]].get("reponses", "")).strip()
        ref = obs["id"].split("-", 1)[1] if obs["id"].startswith("REEL-") else ""
        return strip_author(test[ref].get("reponses", "")).strip() if ref in test else ""

    cas = []
    for line in source.read_text(encoding="utf-8").splitlines():
        obs = json.loads(line) if line.strip() else None
        if not obs or obs.get("erreur") or obs["type"] == "hors_domaine":
            continue
        cands = []
        for c in obs["candidats"]:
            if c["ref"] == obs.get("source") or c.get("rerank") is None or c["ref"] not in base:
                continue
            if c["rang_vecteur"] > 3 + (1 if obs.get("source") else 0):
                continue
            row = base[c["ref"]]
            solution = strip_author(row.get("reponses", "")).strip()
            if solution:
                cands.append({**c, "proba": cfg.proba(c["rerank"]), "solution": solution,
                              "ticket": clean_text(row.get("description", ""))})
        cands = sorted(cands, key=lambda c: -c["proba"])[:3]
        if not cands:
            continue
        top = cands[0]
        if top["proba"] >= cfg.seuil_direct and top["cosinus"] >= cfg.seuil_direct_cos:
            continue                                          # branche 1 : pas d'adaptation
        sources = [c for c in cands if c["proba"] >= cfg.seuil_adaptation]
        ref_txt = reference(obs)
        if sources and ref_txt:
            cas.append({"obs": obs, "sources": sources, "reference": ref_txt,
                        "acceptables": set(obs.get("acceptables") or []) - {obs.get("source")}})
    return cas


def run(context) -> None:
    from banc_test.datasets import load_split, strip_author
    from banc_test.quality import judge_answer
    from banc_test.services import chatbot_services, clean_text, configure_modules, parallel_map

    configure_modules(context.services)
    source = context.output / "02_observations.jsonl"
    if not source.exists():
        raise FileNotFoundError("02_observations.jsonl absent : lancer d'abord 02_similarity sur ce run.")
    cfg = _config(context)
    base = {r["ref"]: r for r in load_split("base_random.csv")}
    test = {r["ref"]: r for r in load_split("test_random.csv")}

    cas = selectionner(source, cfg, base, test)
    n_max = int(context.profile.get("adaptation_k_cas", 0) or 0)
    if n_max:
        cas = cas[:n_max]
    # étiquettes « cette source s'applique-t-elle ? » : même juge et même cache que 02/10
    from banc_test.datasets import adjudicate
    paires = [(c["obs"], {"ref": src["ref"], "texte": src["ticket"], "solution": src["solution"]})
              for c in cas for src in c["sources"]]
    etiquettes = adjudicate(context, paires) if paires else {}
    for c in cas:
        for src in c["sources"]:
            lab = etiquettes.get((c["obs"]["id"], src["ref"]))
            if lab and lab.get("applicable"):
                c["acceptables"].add(src["ref"])
    context.log(SUITE, f"{len(cas)} cas de branche 2 (ticket d'origine retiré), k ∈ {KS}, "
                       f"modèle d'adaptation {cfg.adaptation_modele}")
    services = chatbot_services(context, recherche_web=False)

    jobs = {}
    for i, c in enumerate(cas):
        for k in KS:
            refs = tuple(s["ref"] for s in c["sources"][:k])
            jobs.setdefault((i, refs), (i, refs))

    def adapter(job):
        i, refs = job
        c = cas[i]
        sources = [chatbot.Candidat(ref=s["ref"], ticket=s["ticket"], solution=s["solution"],
                                    cosinus=s["cosinus"], rang=n, rerank=s["rerank"], proba=s["proba"])
                   for n, s in enumerate(c["sources"], start=1) if s["ref"] in refs]
        texte = clean_text(c["obs"]["texte"]) or c["obs"]["texte"]
        import time
        t = time.perf_counter()
        try:
            reponse = chatbot.adapter(chatbot.Appels(services.llm), cfg, texte, sources)
            erreur = ""
        except Exception as exc:
            reponse, erreur = None, f"{type(exc).__name__}: {exc}"
        duree = time.perf_counter() - t
        verdict = ""
        if reponse:
            verdict = judge_answer(context, context.services.judge_base_url, context.services.judge_model,
                                   texte, reponse, c["reference"]).get("verdict", "erreur")
        return job, {"reponse": reponse, "verdict": verdict, "duree": duree, "erreur": erreur}

    sorties = dict(parallel_map(adapter, list(jobs.values()), context.workers))

    lignes_csv, par_k = [], {k: [] for k in KS}
    reponses = []
    for i, c in enumerate(cas):
        for k in KS:
            refs = tuple(s["ref"] for s in c["sources"][:k])
            r = sorties[(i, refs)]
            applicable = bool(set(refs) & c["acceptables"])
            item = {"cas": c["obs"]["id"], "type": c["obs"]["type"], "k": k, "sources": len(refs),
                    "applicable": applicable, "adaptee": bool(r["reponse"]) and not r["erreur"],
                    "correcte": r["verdict"] == "pass", "duree": r["duree"], "erreur": r["erreur"]}
            par_k[k].append(item)
            lignes_csv.append(unit_row(context.run_id, SUITE, f"k{k}:{c['obs']['id']}", {"ADAPTATION_SOURCES": k},
                                       status="erreur" if r["erreur"] else "ok", error=r["erreur"],
                                       durations={"total": r["duree"]}, type=c["obs"]["type"],
                                       sources=len(refs), source_applicable=applicable,
                                       adaptee=item["adaptee"], juge=r["verdict"]))
            if r["reponse"]:
                reponses.append({"cas": c["obs"]["id"], "k": k, "demande": c["obs"]["texte"],
                                 "reponse": r["reponse"], "reference": c["reference"], "juge": r["verdict"]})
    append_long_csv(context.output / f"{SUITE}.csv", lignes_csv)
    with (context.output / f"{SUITE}_reponses.jsonl").open("w", encoding="utf-8") as h:
        for r in reponses:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")

    lignes, valeurs, scores = [], {}, {}
    for k in KS:
        items = [x for x in par_k[k] if not x["erreur"]]
        n = len(items)
        if not n:
            continue
        bons = sum(x["correcte"] for x in items)
        sans = [x for x in items if not x["applicable"]]
        a_tort = sum(x["adaptee"] for x in sans)
        adaptees = sum(x["adaptee"] for x in items)
        lat = percentiles([x["duree"] for x in items])
        taux_bons, taux_tort = bons / n, (a_tort / len(sans) if sans else 0.0)
        scores[k] = (round(taux_bons - 2 * taux_tort, 3), -k)
        valeurs[k] = {"n": n, "correctes": taux_bons, "adaptees": adaptees / n, "a_tort": taux_tort,
                      "n_sans_source_applicable": len(sans), "latence": lat,
                      "sources_moyennes": sum(x["sources"] for x in items) / n}
        lignes.append([k, n, num(valeurs[k]["sources_moyennes"], 2), f"{adaptees}/{n}",
                       f"{bons}/{n} ({pct(taux_bons)}) {ci(wilson_ci(bons, n))}",
                       f"{a_tort}/{len(sans)} ({pct(taux_tort if sans else None)})",
                       num(lat["p50"], 1), num(lat["p95"], 1)])
    paires = []
    for k in KS:
        if k == 2 or k not in valeurs:
            continue
        a = {x["cas"]: x["correcte"] for x in par_k[k] if not x["erreur"]}
        b = {x["cas"]: x["correcte"] for x in par_k[2] if not x["erreur"]}
        commun = a.keys() & b.keys()
        paires.append([f"k={k} contre k=2", len(commun), sum(a[c] and not b[c] for c in commun),
                       sum(b[c] and not a[c] for c in commun)])
    best = max(scores, key=lambda k: scores[k]) if scores else None
    resume = [f"{len(cas)} cas de branche 2 réalistes (ticket d'origine retiré de la mémoire) ; seuils et "
              f"calibration de 03_routing ; adaptation par le LLM « {cfg.adaptation_modele} », jugée par "
              f"{context.services.judge_model} contre la réponse du technicien."]
    if best:
        resume.append(f"Meilleur nombre de sources (correctes − 2 × adaptées à tort, puis le plus petit k) : "
                      f"ADAPTATION_SOURCES={best}.")
    resume.append("Le juge est indulgent (cf. 04/juge Claude) : comparer les k entre eux, pas les taux absolus.")
    write_metrics(context, SUITE, {
        "titre": "Branche 2 : nombre de solutions données au LLM qui adapte",
        "resume": resume,
        "tableaux": [
            table("Adaptation selon le nombre de sources (k)",
                  ["k", "cas", "sources réellement données", "adaptées (pas AUCUNE)", "réponse correcte",
                   "adaptée à tort (aucune source applicable)", "latence p50 (s)", "p95 (s)"], lignes,
                  note="Une source n'est donnée que si sa probabilité dépasse le seuil d'adaptation : avec k=3, "
                       "un cas peut n'en recevoir que 1 ou 2."),
            table("Comparaison appariée avec k=2 (réglage actuel)",
                  ["comparaison", "cas", "correct seulement avec ce k", "correct seulement avec k=2"], paires),
        ],
        "alertes": [], "valeurs": {"par_k": valeurs, "meilleur": best},
        "recommandation": {"adaptation_sources": best} if best else {},
    })
