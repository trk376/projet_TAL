"""02_similarity : qualité de la recherche Qdrant + reranker sur des cas étiquetés.

Une ligne par cas (et non par case de grille). Pour chaque cas on enregistre les 10
voisins vectoriels, leur score de reranker et l'étiquette « solution applicable » de
chaque candidat susceptible d'être réutilisé, ce qui permet à 03_routing de rejouer
n'importe quelle combinaison (k, seuil cosinus, seuil reranker) sans nouvel appel.
"""
from __future__ import annotations

import json
import time

from banc_test.metrics import auc, bootstrap_statistic, mean, percentiles
from banc_test.suites.common import append_long_csv, num, pct, plt, table, unit_row, write_metrics

SUITE = "02_similarity"
K_MAX = 10


def candidates_for_k(candidates: list[dict], k: int) -> dict | None:
    """Candidat qu'utiliserait le pipeline avec VECTOR_CANDIDATES=k (meilleur rerank parmi les k)."""
    pool = [c for c in candidates if c["rang_vecteur"] <= k and c.get("rerank") is not None]
    return max(pool, key=lambda c: c["rerank"]) if pool else None


def observations_path(context):
    return context.output / "02_observations.jsonl"


def run(context) -> None:
    import pipeline_glpi

    from banc_test.datasets import adjudicate, index_rows, load_split, similarity_cases
    from banc_test.services import TestIndex, clean_text, configure_modules, embed, parallel_map

    configure_modules(context.services)
    base, test = load_split("base_random.csv"), load_split("test_random.csv")
    memory = index_rows(base)
    by_ref = {row["ref"]: row for row in memory}
    cases = similarity_cases(context, base, test)
    k_values = sorted({int(k) for k in context.params["recherche"]["k_candidats"]})
    context.log(SUITE, f"{len(cases)} cas, mémoire de {len(memory)} tickets, k ∈ {k_values}")

    import chatbot
    consigne = chatbot.CONSIGNE_EMBED if chatbot.ConfigChatbot.depuis_env().embed_consigne else ""
    context.log(SUITE, f"EMBED_CONSIGNE={int(bool(consigne))} (consigne devant la demande)")
    with TestIndex(context, "sim", memory) as index:
        def search(case):
            started = time.perf_counter()
            durations = {}
            try:
                t = time.perf_counter()
                query = clean_text(case["texte"]) or case["texte"]
                vector = embed(context, consigne + query)
                durations["embedding"] = time.perf_counter() - t
                t = time.perf_counter()
                points = index.search(vector, K_MAX)
                durations["recherche"] = time.perf_counter() - t
                t = time.perf_counter()
                ranked = pipeline_glpi.reranker(query, points) if points else []
                durations["rerank"] = time.perf_counter() - t
            except Exception as exc:
                return {**case, "erreur": f"{type(exc).__name__}: {exc}", "candidats": [],
                        "durees": durations}
            rerank_by_ref = {str(p.payload.get("ticket_id")): s for p, s in ranked}
            candidates = [{"ref": str(p.payload.get("ticket_id")), "rang_vecteur": i,
                           "cosinus": float(p.score),
                           "rerank": rerank_by_ref.get(str(p.payload.get("ticket_id")))}
                          for i, p in enumerate(points, start=1)]
            durations["total"] = time.perf_counter() - started
            return {**case, "erreur": "", "candidats": candidates, "durees": durations}

        observations = parallel_map(search, cases, context.workers)

    # ---- étiquettes : source par construction + adjudication des candidats réutilisables
    pairs = []
    for obs in observations:
        if obs["type"] == "hors_domaine" or obs["erreur"]:
            continue
        refs = {c["ref"] for c in obs["candidats"] if c["rang_vecteur"] == 1}
        for k in k_values:
            chosen = candidates_for_k(obs["candidats"], k)
            if chosen:
                refs.add(chosen["ref"])
        for ref in sorted(refs - {obs.get("source", "")}):
            if ref in by_ref:
                pairs.append((obs, by_ref[ref]))
    labels = adjudicate(context, pairs) if pairs else {}
    review = []
    for obs in observations:
        acceptable = {obs["source"]} if obs.get("source") else set()
        sources = set()
        for cand in obs["candidats"]:
            label = labels.get((obs["id"], cand["ref"]))
            if cand["ref"] == obs.get("source"):
                cand["applicable"], cand["etiquette"] = True, "construction"
            elif label is not None:
                cand["applicable"], cand["etiquette"] = label["applicable"], label["source"]
                sources.add(label["source"])
                if label["applicable"]:
                    acceptable.add(cand["ref"])
                if label["source"] == "llm" and obs["type"] != "hors_domaine":
                    review.append({"case_id": obs["id"], "candidate_ref": cand["ref"],
                                   "applicable_llm": "oui" if label["applicable"] else "non",
                                   "applicable": "", "ticket": obs["texte"][:500],
                                   "candidat": by_ref[cand["ref"]]["texte"][:500],
                                   "solution_candidat": by_ref[cand["ref"]]["solution"][:500]})
            else:
                cand["applicable"], cand["etiquette"] = None, ""
        obs["acceptables"] = sorted(acceptable)
        obs["positif"] = bool(acceptable)
        obs["sources_etiquette"] = sorted(sources)

    with observations_path(context).open("w", encoding="utf-8") as handle:
        for obs in observations:
            handle.write(json.dumps({k: v for k, v in obs.items() if k != "reference"},
                                    ensure_ascii=False) + "\n")
    if review:
        from banc_test.datasets import write_csv
        write_csv(context.output / "a_relire_similarite.csv", review)

    rows = []
    for obs in observations:
        top = obs["candidats"][0] if obs["candidats"] else {}
        values = {}
        for k in k_values:
            chosen = candidates_for_k(obs["candidats"], k)
            values[f"top1_k{k}"] = chosen["ref"] if chosen else ""
            values[f"rerank_top1_k{k}"] = chosen["rerank"] if chosen else None
            values[f"correct_k{k}"] = bool(chosen and chosen["ref"] in obs["acceptables"])
        first_ok = next((c["rang_vecteur"] for c in obs["candidats"] if c["ref"] in obs["acceptables"]), None)
        rows.append(unit_row(context.run_id, SUITE, obs["id"], {}, ticket_ref=obs.get("source", ""),
                             status="erreur" if obs["erreur"] else "ok", error=obs["erreur"],
                             durations=obs["durees"], type=obs["type"], label_source=obs["label_source"],
                             positif=obs["positif"], acceptables="|".join(obs["acceptables"]),
                             cosinus_top1=top.get("cosinus"), vector_top1=top.get("ref", ""),
                             rang_premier_acceptable=first_ok, **values))
    append_long_csv(context.output / f"{SUITE}.csv", rows)
    _metrics(context, observations, k_values)


def _metrics(context, observations: list[dict], k_values: list[int]) -> None:
    ok = [o for o in observations if not o["erreur"]]
    positives = [o for o in ok if o["positif"]]
    negatives = [o for o in ok if not o["positif"]]
    lines, alerts = [], []
    errors = len(observations) - len(ok)
    if errors:
        alerts.append(f"{errors} cas en erreur technique (embedding/recherche/rerank).")

    def first_rank(o):
        return next((c["rang_vecteur"] for c in o["candidats"] if c["ref"] in o["acceptables"]), None)

    retrieval_rows = []
    for subset_name, subset in (("tous les positifs", positives),
                                ("paraphrases LLM", [o for o in positives if o["type"] == "paraphrase_llm"]),
                                ("doublons exacts", [o for o in positives if o["type"] == "doublon_exact"]),
                                ("quasi-doublons", [o for o in positives if o["type"] == "quasi_doublon"]),
                                ("réels / synthétiques (adjudiqués)", [o for o in positives if o["type"] in {"reel_tenu_a_l_ecart", "it_synthetique"}])):
        if not subset:
            continue
        ranks = [first_rank(o) for o in subset]
        recall = {k: sum(r is not None and r <= k for r in ranks) / len(subset) for k in (1, 3, 5, 10)}
        mrr = mean([1 / r if r else 0.0 for r in ranks])
        rerank_top1 = {k: sum(bool((c := candidates_for_k(o["candidats"], k)) and c["ref"] in o["acceptables"])
                              for o in subset) / len(subset) for k in k_values}
        retrieval_rows.append([subset_name, len(subset)] + [pct(recall[k]) for k in (1, 3, 5, 10)]
                              + [num(mrr, 3)] + [pct(rerank_top1[k]) for k in k_values])

    def top_cos(o):
        return o["candidats"][0]["cosinus"] if o["candidats"] else None

    def top_rr(o, k):
        c = candidates_for_k(o["candidats"], k)
        return c["rerank"] if c else None

    auc_cos = auc([top_cos(o) for o in positives], [top_cos(o) for o in negatives])
    k_ref = max(k_values)
    auc_rr = auc([top_rr(o, k_ref) for o in positives], [top_rr(o, k_ref) for o in negatives])
    every = positives + negatives
    label = [o["positif"] for o in every]

    def auc_on(indices, getter):
        pos = [getter(every[i]) for i in indices if label[i]]
        neg = [getter(every[i]) for i in indices if not label[i]]
        return auc(pos, neg)

    ci_cos = bootstrap_statistic(len(every), lambda idx: auc_on(idx, top_cos), seed=context.seed)
    ci_rr = bootstrap_statistic(len(every), lambda idx: auc_on(idx, lambda o: top_rr(o, k_ref)), seed=context.seed)

    type_rows = []
    for t in sorted({o["type"] for o in ok}):
        sub = [o for o in ok if o["type"] == t]
        cos = [top_cos(o) for o in sub if top_cos(o) is not None]
        rr = [top_rr(o, k_ref) for o in sub if top_rr(o, k_ref) is not None]
        type_rows.append([t, len(sub), sum(o["positif"] for o in sub), num(mean(cos), 3),
                          num(min(cos), 3) if cos else "n/a", num(max(cos), 3) if cos else "n/a",
                          num(mean(rr), 2), sub[0]["label_source"]])
    all_rr = [c["rerank"] for o in ok for c in o["candidats"] if c.get("rerank") is not None]
    scale = (min(all_rr), max(all_rr)) if all_rr else (None, None)
    if all_rr and (scale[0] < 0 or scale[1] > 1):
        lines.append(f"Scores du reranker sur une échelle brute non bornée : de {scale[0]:.2f} à {scale[1]:.2f}. "
                     "Un seuil SEUIL_RERANK pensé pour 0..1 n'a pas de sens sur cette échelle.")
    adjudicated = sum(1 for o in ok for c in o["candidats"] if c.get("etiquette") == "llm")
    human = sum(1 for o in ok for c in o["candidats"] if c.get("etiquette") == "humain")
    lines.append(f"{len(ok)} cas : {len(positives)} avec au moins une solution applicable dans la mémoire, "
                 f"{len(negatives)} sans. Étiquettes : construction pour les paraphrases, quasi-doublons et "
                 f"hors domaine ; {adjudicated} paire(s) adjudiquée(s) par LLM, {human} par un humain.")
    lines.append(f"Séparation positifs/négatifs (AUC) : cosinus top-1 = {num(auc_cos, 3)} "
                 f"IC95 [{num(ci_cos[0], 3)} ; {num(ci_cos[1], 3)}], reranker (k={k_ref}) = {num(auc_rr, 3)} "
                 f"IC95 [{num(ci_rr[0], 3)} ; {num(ci_rr[1], 3)}].")
    if adjudicated:
        alerts.append(f"{adjudicated} étiquette(s) viennent d'un LLM (même famille que le générateur) : "
                      "relire `a_relire_similarite.csv`, remplir la colonne `applicable` (oui/non) et "
                      "la copier dans data_test/similarite_labels_humains.csv.")
    latency_rows, latency = [], {}
    for step in ("embedding", "recherche", "rerank", "total"):
        values = [o["durees"][step] for o in ok if step in o.get("durees", {})]
        if values:
            p = percentiles(values)
            latency[step] = {"moyenne": mean(values), **p}
            latency_rows.append([step, len(values), num(mean(values), 3), num(p["p50"], 3), num(p["p95"], 3)])
    if latency.get("rerank"):
        lines.append(f"Le reranker coûte {num(latency['rerank']['p50'], 2)} s en médiane par ticket (p95 "
                     f"{num(latency['rerank']['p95'], 2)} s) pour {K_MAX} candidats : c'est le prix de la "
                     "stratégie « reranker toujours » (voir 03_routing).")
    figures = _figures(context, positives, negatives, k_ref)
    write_metrics(context, SUITE, {
        "titre": "Recherche et reranking (mémoire = 75 % du corpus, requêtes jamais indexées)",
        "resume": lines,
        "tableaux": [
            table("Rappel de la recherche (part des cas dont une solution applicable est trouvée)",
                  ["sous-ensemble", "n", "R@1 vect.", "R@3", "R@5", "R@10", "MRR"]
                  + [f"top-1 rerank k={k}" for k in k_values], retrieval_rows,
                  note="R@k : solution applicable parmi les k premiers voisins vectoriels. "
                       "« top-1 rerank k » : le candidat que le pipeline réutiliserait est applicable."),
            table("Scores par type de cas", ["type", "n", "positifs", "cosinus moyen", "min", "max",
                                            f"rerank moyen (k={k_ref})", "étiquette"], type_rows),
            table("Latence de la recherche (s)", ["étape", "n", "moyenne", "p50", "p95"], latency_rows,
                  note=f"Mesurée avec {K_MAX} candidats envoyés au reranker ; le pipeline en envoie k."),
        ],
        "figures": figures, "alertes": alerts,
        "valeurs": {"embed_consigne": int(__import__("chatbot").ConfigChatbot.depuis_env().embed_consigne),
                    "auc_cosinus": auc_cos, "auc_rerank": auc_rr, "n_positifs": len(positives),
                    "n_negatifs": len(negatives), "echelle_rerank": scale, "latence": latency},
    })


def _figures(context, positives, negatives, k_ref) -> list[str]:
    try:
        pyplot = plt()
    except Exception:
        return []
    fig, axes = pyplot.subplots(1, 2, figsize=(11, 4))
    cos_p = [o["candidats"][0]["cosinus"] for o in positives if o["candidats"]]
    cos_n = [o["candidats"][0]["cosinus"] for o in negatives if o["candidats"]]
    rr_p = [c["rerank"] for o in positives if (c := candidates_for_k(o["candidats"], k_ref))]
    rr_n = [c["rerank"] for o in negatives if (c := candidates_for_k(o["candidats"], k_ref))]
    for ax, (p, n, title) in zip(axes, ((cos_p, cos_n, "Cosinus du 1er voisin"),
                                        (rr_p, rr_n, f"Score reranker retenu (k={k_ref})"))):
        bins = 20
        ax.hist(p, bins=bins, alpha=0.6, label=f"solution applicable (n={len(p)})", color="#2a9d8f")
        ax.hist(n, bins=bins, alpha=0.6, label=f"aucune (n={len(n)})", color="#e76f51")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    name = "02_distributions_scores.png"
    fig.savefig(context.output / name, dpi=120)
    pyplot.close(fig)
    return [name]
