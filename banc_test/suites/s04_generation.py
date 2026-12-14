"""04_generation : branche 3.1 — quelle stratégie de génération, avec quels paramètres ?

Stratégies comparées (chatbot.py, mêmes prompts que le pipeline) :
  simple      1 génération, aucune vérification (le plus rapide) ;
  boucle      génération ∥ critères (petit LLM), puis vérification → correction (max_iter) ;
  best_of_n   n générations en parallèle puis un sélecteur (petit ou gros LLM) choisit et dit
              si la réponse est fiable.

Une seule « trace » par (ticket, température, répétition) alimente toutes les variantes :
la boucle est un préfixe (max_iter=1..M reconstruits exactement), la génération initiale
sert de réponse « simple » et de 1er échantillon du best-of-n, les échantillons
supplémentaires et les sélections sont mis en cache. Les variantes sont donc appariées
(IC par grappe de tickets).

Ce que vit l'utilisateur : réponse jugée fiable -> PUBLIQUE ; sinon escalade au technicien.
Et s'il n'a rien reçu au bout de ~15 s il appelle le technicien : une réponse correcte mais
trop lente est un échec. Indicateurs :
  public_correct_a_temps = fiable ET juge « pass » ET durée ≤ budget de génération
  public_incorrect       = fiable ET juge « fail »   (le risque à minimiser)
  utilité = public_correct_a_temps − poids × public_incorrect
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import bench_boucle
import chatbot

from banc_test.metrics import (bootstrap_ci_clustered, cohen_kappa, mcnemar_exact, mean,
                               percentiles)
from banc_test.pipeline_exec import current_config
from banc_test.quality import (DIMENSIONS, clean_reference, controles, judge_answer,
                               reference_similarity, rouge)
from banc_test.suites.common import (append_long_csv, ci, num, pct, plt, table, unit_row,
                                     write_csv, write_metrics)

SUITE = "04_generation"


def _prompt_hash() -> str:
    text = "".join((bench_boucle.SYSTEM_GENERATION, bench_boucle.SYSTEM_CREATION_VERIFS,
                    bench_boucle.SYSTEM_VERIFICATION, bench_boucle.SYSTEM_CORRECTION,
                    chatbot.SYSTEM_SELECTION))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_tickets(context, limit: int) -> list[dict]:
    from banc_test.datasets import load_split
    from banc_test.services import clean_text

    rows = load_split("dataset_anonymise.csv")
    tickets = []
    for row in rows:
        reference = clean_reference(row.get("reponses", ""))
        text = clean_text("\n\n".join(p for p in (row.get("titre", ""), row.get("description", "")) if p))
        if text and len(reference) >= 15:
            tickets.append({"ref": row["ref"], "texte": text, "reference": reference})
    random.Random(context.seed).shuffle(tickets)
    return tickets[:limit]


def _label(v: dict) -> str:
    if v["strategie"] == "boucle":
        return f"boucle max_iter={v['max_iter']}"
    if v["strategie"] == "best_of_n":
        return f"best_of_n n={v['n']} sélection={v['selection']}"
    if v["strategie"] == "guidee":
        return "guidee + vérif" if v["max_iter"] else "guidee"
    return "simple"


def _trace(context, services, ticket: dict, temperature: float, rep: int, max_iter: int,
           n_max: int, selectors: list[str]) -> dict:
    """Boucle complète (max_iter=M) + échantillons supplémentaires + sélections, en cache."""
    s = context.services
    payload = {"v": 4, "ticket": ticket["texte"], "t": temperature, "rep": rep, "M": max_iter,
               "n": n_max, "sel": sorted(selectors),
               "gen": [s.gen_base_url, s.gen_model], "small": [s.small_base_url, s.small_model],
               "prompts": _prompt_hash()}
    cached = context.cache.get("trace_chatbot", payload)
    if cached is not None:
        return {**cached, "cache": True}
    cfg = chatbot.ConfigChatbot.depuis_env(temperature=temperature, max_iter=max_iter)
    started = time.perf_counter()
    try:
        appels = chatbot.Appels(services.llm)
        trace: list[dict] = []
        extra: list[dict] = []

        def sample(i):
            t = time.perf_counter()
            a = chatbot.Appels(services.llm)
            texte = chatbot._generer_une(a, cfg, ticket["texte"], "", temperature, None, f"generation_{i}")
            return {"reponse": texte, "duree_s": time.perf_counter() - t,
                    "completion_tokens": sum(c["completion_tokens"] for c in a.items)}

        with ThreadPoolExecutor(max_workers=max(1, n_max)) as executor:
            futures = [executor.submit(sample, i) for i in range(1, n_max)]
            chatbot.generer_boucle(appels, cfg, ticket["texte"], trace=trace, max_iter=max_iter)
            extra = [f.result() for f in futures]
        gen0 = next(e for e in trace if e["type"] == "generation")
        samples = [{"reponse": gen0["reponse"], "duree_s": gen0["duree_s"]}] + extra
        selections = {}
        for n in range(2, n_max + 1):
            for selector in selectors:
                a = chatbot.Appels(services.llm)
                t = time.perf_counter()
                idx, ok = chatbot.selectionner(a, chatbot.ConfigChatbot.depuis_env(selection_modele=selector),
                                               ticket["texte"], [x["reponse"] for x in samples[:n]])
                selections[f"{n}|{selector}"] = {"index": idx, "acceptable": ok, "duree_s": time.perf_counter() - t,
                                                 "appels": len(a.items)}
        result = {"trace": trace, "calls": appels.items, "samples": samples, "selections": selections,
                  "erreur": "", "duree_reelle": time.perf_counter() - started}
        context.cache.put("trace_chatbot", payload, result)
    except Exception as exc:
        result = {"trace": [], "calls": [], "samples": [], "selections": {},
                  "erreur": f"{type(exc).__name__}: {exc}", "duree_reelle": time.perf_counter() - started}
    return {**result, "cache": False}


def _trace_guidee(context, services, ticket: dict, temperature: float, rep: int, result: dict) -> dict | None:
    """Stratégie « guidée » : réponse du gros LLM avec, dans son prompt, les points essentiels écrits
    par le petit (les MÊMES que ceux de la trace de la boucle : comparaison appariée), puis une
    vérification sur ces points. Cache séparé : les traces existantes restent réutilisables."""
    verif = next((e for e in result.get("trace", []) if e.get("type") == "verification"), None)
    crit = next((e for e in result.get("trace", []) if e.get("type") == "verifs"), None)
    if not verif or not crit:
        return None
    points = [str(r["point"]) for r in verif.get("resultats", [])]
    s = context.services
    payload = {"v": 1, "ticket": ticket["texte"], "t": temperature, "rep": rep, "points": points,
               "gen": [s.gen_base_url, s.gen_model], "small": [s.small_base_url, s.small_model],
               "prompts": _prompt_hash()}
    cached = context.cache.get("trace_guidee", payload)
    if cached is not None:
        return cached
    cfg = chatbot.ConfigChatbot.depuis_env(temperature=temperature)
    try:
        appels = chatbot.Appels(services.llm)
        t = time.perf_counter()
        reponse = chatbot._generer_une(appels, cfg, ticket["texte"], chatbot.prompt_points(points),
                                       temperature, None)
        d_gen = time.perf_counter() - t
        t = time.perf_counter()
        ok, _ = chatbot.verifier(appels, ticket["texte"], reponse, points, 1)
        d_verif = time.perf_counter() - t
        out = {"reponse": reponse, "ok": ok, "duree_points": float(crit.get("duree_s", 0.0)),
               "duree_generation": d_gen, "duree_verification": d_verif,
               "tokens": sum(c["completion_tokens"] for c in appels.items if c["etape"] == "generation"),
               "appels_verif": sum(1 for c in appels.items if c["etape"].startswith("verification"))}
    except Exception as exc:
        return {"erreur": f"{type(exc).__name__}: {exc}"}
    context.cache.put("trace_guidee", payload, out)
    return out


def _boucle_calls(calls: list[dict], n_verifs: int) -> list[dict]:
    kept = []
    for call in calls:
        step = call["etape"]
        if step in {"generation", "verifs"}:
            kept.append(call)
        elif step.startswith("verification_") and int(step.split("_")[1]) <= n_verifs:
            kept.append(call)
        elif step.startswith("correction_") and int(step.split("_")[1]) < n_verifs:
            kept.append(call)
    return kept


def build_variants(ticket, temp, rep, result, max_iter, n_values, selectors) -> list[dict]:
    """Toutes les variantes (stratégie × paramètres) d'une trace."""
    base = {"ticket": ticket, "temperature": temp, "rep": rep, "source_trace": "cache" if result.get("cache") else "appel_reel"}
    if result["erreur"]:
        return [{**base, "strategie": "simple", "max_iter": 0, "n": 1, "selection": "", "erreur": result["erreur"],
                 "reponse": ""}]
    out = []
    trace, calls = result["trace"], result["calls"]
    gen0 = next(e for e in trace if e["type"] == "generation")
    gen_call = [c for c in calls if c["etape"] == "generation"]
    out.append({**base, "strategie": "simple", "max_iter": 0, "n": 1, "selection": "", "erreur": "",
                "reponse": gen0["reponse"], "converge": bool(gen0["reponse"]), "duree": float(gen0["duree_s"]),
                "appels_llm": 1, "tokens_completion": sum(c["completion_tokens"] for c in gen_call)})
    for m in range(1, max_iter + 1):
        answer, converged, n_verifs = bench_boucle.deriver_resultat_trace(trace, m)
        kept = _boucle_calls(calls, n_verifs)
        out.append({**base, "strategie": "boucle", "max_iter": m, "n": 1, "selection": "", "erreur": "",
                    "reponse": answer, "converge": bool(converged), "nb_verifications": n_verifs,
                    "duree": chatbot.duree_trace(trace, m), "appels_llm": len(kept),
                    "tokens_completion": sum(c["completion_tokens"] for c in kept)})
    samples = result["samples"]
    for n in n_values:
        if n > len(samples):
            continue
        for selector in selectors:
            sel = result["selections"].get(f"{n}|{selector}")
            if not sel:
                continue
            out.append({**base, "strategie": "best_of_n", "max_iter": 0, "n": n, "selection": selector, "erreur": "",
                        "reponse": samples[sel["index"]]["reponse"], "converge": bool(sel["acceptable"]),
                        "duree": max(float(x["duree_s"]) for x in samples[:n]) + float(sel["duree_s"]),
                        "appels_llm": n + int(sel["appels"]),
                        "tokens_completion": sum(int(x.get("completion_tokens", 0)) for x in samples[1:n])
                                             + sum(c["completion_tokens"] for c in gen_call)})
    g = result.get("guidee")
    if g and (g.get("erreur") or not g.get("reponse")):
        # échec de la génération guidée (non mis en cache : une relance la refait) -> ligne en erreur
        for m in (0, 1):
            out.append({**base, "strategie": "guidee", "max_iter": m, "n": 1, "selection": "",
                        "erreur": g.get("erreur") or "réponse vide", "reponse": ""})
    elif g:
        n_points_calls = sum(1 for c in calls if c["etape"] == "verifs")
        sans = g["duree_points"] + g["duree_generation"]      # points PUIS génération (séquentiel)
        out.append({**base, "strategie": "guidee", "max_iter": 0, "n": 1, "selection": "", "erreur": "",
                    "reponse": g["reponse"], "converge": True, "duree": sans,
                    "appels_llm": n_points_calls + 1, "tokens_completion": g["tokens"]})
        out.append({**base, "strategie": "guidee", "max_iter": 1, "n": 1, "selection": "", "erreur": "",
                    "reponse": g["reponse"], "converge": bool(g["ok"]), "nb_verifications": 1,
                    "duree": sans + g["duree_verification"],
                    "appels_llm": n_points_calls + 1 + g["appels_verif"], "tokens_completion": g["tokens"]})
    return out


def run(context) -> None:
    from banc_test.services import chatbot_services, parallel_map

    services = chatbot_services(context, recherche_web=False)
    gp = context.params["generation"]
    temperatures = [float(t) for t in context.profile.get("temperatures", gp["temperature"])]
    max_iter = int(context.profile.get("max_iter_max", gp["max_iter_max"]))
    strategies = [x for x in gp.get("strategies", chatbot.STRATEGIES_GENERATION) if x in chatbot.STRATEGIES_GENERATION]
    n_values = sorted({int(n) for n in gp.get("best_of_n", [3])}) if "best_of_n" in strategies else []
    selectors = [x for x in gp.get("selection_modele", ["petit"]) if x in {"petit", "gros"}] if n_values else []
    n_max = max(n_values, default=1)
    if "boucle" not in strategies:
        max_iter = 1
    reps = int(context.profile.get("repetitions", 1))
    tickets = load_tickets(context, int(context.profile.get("tickets_generation", 20)))
    jobs = [(t, temp, rep) for temp in temperatures for rep in range(reps) for t in tickets]
    context.log(SUITE, f"{len(tickets)} tickets × {len(temperatures)} températures × {reps} répétition(s) "
                       f"= {len(jobs)} traces (boucle max_iter={max_iter}, best_of_n {n_values or '—'}, "
                       f"sélecteurs {selectors or '—'})")
    done = {"n": 0}
    started = time.monotonic()

    def run_job(job):
        ticket, temp, rep = job
        result = _trace(context, services, ticket, temp, rep, max_iter, n_max, selectors)
        done["n"] += 1
        if done["n"] % max(1, len(jobs) // 10) == 0:
            elapsed = time.monotonic() - started
            context.log(SUITE, f"traces {done['n']}/{len(jobs)} (≈{elapsed / done['n'] * (len(jobs) - done['n']):.0f}s restantes)")
        return job, result

    traces = parallel_map(run_job, jobs, context.workers)
    if "guidee" in strategies:
        context.log(SUITE, f"stratégie guidée : {len(traces)} générations avec les points du petit LLM")

        def run_guided(item):
            (ticket, temp, rep), result = item
            if not result.get("erreur"):
                result = {**result, "guidee": _trace_guidee(context, services, ticket, temp, rep, result)}
            return (ticket, temp, rep), result

        traces = parallel_map(run_guided, traces, context.workers)
        failed = [r["guidee"]["erreur"] for _, r in traces if (r.get("guidee") or {}).get("erreur")]
        if failed:
            context.log(SUITE, f"stratégie guidée : {len(failed)}/{len(traces)} génération(s) en erreur "
                               f"(première : {failed[0][:160]})")
    variants = []
    for (ticket, temp, rep), result in traces:
        for v in build_variants(ticket, temp, rep, result, max_iter, n_values, selectors):
            if v["strategie"] in strategies or v.get("erreur"):
                variants.append(v)

    # ---- jugement des réponses distinctes + témoins négatifs
    s = context.services
    use_judge2 = gp.get("juge_secondaire", "petit") != "aucun"
    unique = {}
    for v in variants:
        if v["reponse"]:
            unique[(v["ticket"]["ref"], v["reponse"])] = v["ticket"]
    mid_temp = temperatures[len(temperatures) // 2]
    own = {v["ticket"]["ref"]: v["reponse"] for v in variants
           if v["temperature"] == mid_temp and v["rep"] == 0 and v["strategie"] == "simple" and v["reponse"]}
    refs = [t["ref"] for t in tickets if t["ref"] in own]
    control_items = []
    for i, ref in enumerate(refs):
        ticket = next(t for t in tickets if t["ref"] == ref)
        other = own[refs[(i + 1) % len(refs)]] if len(refs) > 1 else bench_boucle.SYSTEM_GENERATION
        for kind, answer in controles(own[ref], other).items():
            control_items.append((kind, ticket, answer))
    judge_jobs = [("j1", t, a) for (_, a), t in unique.items()] + [("j1", t, a) for _, t, a in control_items]
    if use_judge2:
        judge_jobs += [("j2", t, a) for (_, a), t in unique.items()] + [("j2", t, a) for _, t, a in control_items]
    context.log(SUITE, f"jugement : {len(unique)} réponses distinctes + {len(control_items)} témoins, "
                       f"{'2 juges' if use_judge2 else '1 juge'} ({len(judge_jobs)} évaluations, cache compris)")

    def judge(job):
        which, ticket, answer = job
        base, model = ((s.judge_base_url, s.judge_model) if which == "j1"
                       else (s.judge2_base_url, s.judge2_model))
        return (which, ticket["ref"], answer), judge_answer(context, base, model, ticket["texte"],
                                                            answer, ticket["reference"])

    verdicts = dict(parallel_map(judge, judge_jobs, context.workers))
    similarities = dict(parallel_map(
        lambda item: (item[0], (reference_similarity(context, item[0][1], item[1]["reference"]),
                                rouge(item[0][1], item[1]["reference"]))),
        list(unique.items()), context.workers))

    budget = generation_budget(context)
    rows = []
    for v in variants:
        key = (v["ticket"]["ref"], v["reponse"])
        j1 = verdicts.get(("j1",) + key, {}) if v["reponse"] else {}
        j2 = verdicts.get(("j2",) + key, {}) if v["reponse"] else {}
        sim, rg = similarities.get(key, (None, None))
        v.update({"juge1": j1.get("verdict", "non_evalue"), "juge2": j2.get("verdict", "non_evalue"),
                  "score1": j1.get("score_moyen"), "scores1": j1.get("scores", {}),
                  "sim_reference": sim, "rouge_l": rg, "config": _label(v)})
        passed = v["juge1"] == "pass"
        judged = v["juge1"] in {"pass", "fail"}
        in_time = v.get("duree") is not None and v["duree"] <= budget
        rows.append(unit_row(
            context.run_id, SUITE, f"{v['ticket']['ref']}-t{v['temperature']:g}-r{v['rep']}-{v['config']}",
            {"strategie": v["strategie"], "temperature": v["temperature"], "LLM_MAX_ITER": v["max_iter"],
             "BEST_OF_N": v["n"], "SELECTION_MODELE": v["selection"], "repetition": v["rep"]},
            ticket_ref=v["ticket"]["ref"], status="erreur" if v["erreur"] else "ok", error=v["erreur"],
            durations={"generation": v.get("duree")}, converge=v.get("converge"),
            nb_verifications=v.get("nb_verifications"), appels_llm=v.get("appels_llm"),
            tokens_completion=v.get("tokens_completion"),
            juge1_verdict=v["juge1"], juge1_score=v["score1"], juge2_verdict=v["juge2"],
            **{f"juge1_{d}": v["scores1"].get(d) for d in DIMENSIONS},
            sim_reference=sim, rouge_l=rg, dans_budget=in_time if not v["erreur"] else None,
            public_correct=bool(v.get("converge") and passed) if judged else None,
            public_incorrect=bool(v.get("converge") and not passed) if judged else None,
            escalade=not v.get("converge") if not v["erreur"] else None,
            source_trace=v.get("source_trace", ""), modele_juge1=s.judge_model,
            juge_independant=s.judge_independent))
    append_long_csv(context.output / f"{SUITE}.csv", rows)
    _export_annotation(context, variants)
    _export_reponses(context, variants)
    _metrics(context, variants, verdicts, control_items, temperatures, max_iter, use_judge2, budget)


def generation_budget(context) -> float:
    """Temps laissé à la génération : budget total − (prétraitement + recherche) mesurés ou estimés."""
    gp = context.params["generation"]
    total = float(gp.get("budget_s", 15))
    overhead = float(gp.get("surcout_hors_generation_s", 3.0))
    path = context.output / "metriques" / "02_similarity.json"
    if path.exists():
        lat = json.loads(path.read_text(encoding="utf-8")).get("valeurs", {}).get("latence", {}).get("total")
        if lat and lat.get("p50") is not None:
            overhead = max(overhead, float(lat["p50"]) + 1.5)  # + prétraitement petit LLM
    return max(1.0, total - overhead)


def _export_annotation(context, variants) -> None:
    pool = {}
    for v in variants:
        if v["reponse"]:
            pool[(v["ticket"]["ref"], v["reponse"])] = v
    items = list(pool.values())
    random.Random(context.seed).shuffle(items)
    rows, key = [], {}
    for i, v in enumerate(items[:50], start=1):
        rid = f"REP{i:03d}"
        rows.append({"reponse_id": rid, "ticket": v["ticket"]["texte"], "reference_technicien": v["ticket"]["reference"],
                     "reponse": v["reponse"], "bon_mauvais": "", "problemes": "", "annotateur": "", "date": ""})
        key[rid] = {"ticket_ref": v["ticket"]["ref"], "juge1": v["juge1"], "juge2": v["juge2"]}
    if rows:
        write_csv(context.output / "a_annoter_generation.csv", rows)
        (context.output / "a_annoter_generation_cle.json").write_text(
            json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")


def _export_reponses(context, variants) -> None:
    """Toutes les réponses distinctes jugées, avec leurs configurations : matière du jugement par
    Claude Code (`python -m banc_test juge-claude-preparer <run_id>`). Contient des extraits de
    tickets : reste dans resultats/ (jamais publié)."""
    pool: dict[tuple, dict] = {}
    for v in variants:
        if not v["reponse"] or v.get("erreur"):
            continue
        key = (v["ticket"]["ref"], v["reponse"])
        item = pool.setdefault(key, {"ticket_ref": v["ticket"]["ref"], "ticket": v["ticket"]["texte"],
                                     "reference": v["ticket"]["reference"], "reponse": v["reponse"],
                                     "juge1": v.get("juge1"), "juge2": v.get("juge2"), "configs": []})
        item["configs"].append({"config": v.get("config") or _label(v), "temperature": v["temperature"],
                                "rep": v["rep"], "publiee": bool(v.get("converge"))})
    path = context.output / "04_reponses.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for item in pool.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def _rate(items, predicate, cluster=lambda v: v["ticket"]["ref"], seed=20260314):
    groups: dict[str, list[float]] = {}
    for v in items:
        value = predicate(v)
        if value is None:
            continue
        groups.setdefault(cluster(v), []).append(1.0 if value else 0.0)
    values = [x for g in groups.values() for x in g]
    return (mean(values) if values else float("nan"), bootstrap_ci_clustered(groups, seed=seed), len(values))


def _metrics(context, variants, verdicts, control_items, temperatures, max_iter, use_judge2, budget) -> None:
    ok = [v for v in variants if not v["erreur"]]
    judged = [v for v in ok if v["juge1"] in {"pass", "fail"}]
    errors = len({(v["ticket"]["ref"], v["temperature"], v["rep"]) for v in variants
                  if v["erreur"] and v["strategie"] != "guidee"})
    guided_errors = len({(v["ticket"]["ref"], v["temperature"], v["rep"]) for v in variants
                         if v["erreur"] and v["strategie"] == "guidee"})
    judge_errors = len({(v["ticket"]["ref"], v["reponse"]) for v in ok if v["juge1"] == "erreur"})
    weight = float(context.params["generation"].get("poids_reponse_publique_incorrecte", 2.0))
    seed = context.seed
    config_rows, configs = [], []
    labels = sorted({v["config"] for v in judged},
                    key=lambda c: (c.split()[0], c))
    for temp in temperatures:
        for label in labels:
            sub = [v for v in judged if v["temperature"] == temp and v["config"] == label]
            if not sub:
                continue
            v0 = sub[0]
            conv = _rate(sub, lambda v: v["converge"], seed=seed)
            p1 = _rate(sub, lambda v: v["juge1"] == "pass", seed=seed)
            pc = _rate(sub, lambda v: v["converge"] and v["juge1"] == "pass" and v["duree"] <= budget, seed=seed)
            pi = _rate(sub, lambda v: v["converge"] and v["juge1"] == "fail", seed=seed)
            p2 = _rate(sub, lambda v: v["juge2"] == "pass" if v["juge2"] in {"pass", "fail"} else None, seed=seed)
            sims = [v["sim_reference"] for v in sub if v["sim_reference"] is not None]
            durs = [v["duree"] for v in sub]
            in_time = mean(float(d <= budget) for d in durs)
            util = pc[0] - weight * pi[0]
            configs.append({"config": label, "generation_strategie": v0["strategie"], "temperature": temp,
                            "max_iter": v0["max_iter"], "best_of_n": v0["n"], "selection_modele": v0["selection"],
                            "utilite": util, "public_correct_a_temps": pc[0], "public_incorrect": pi[0],
                            "pass": p1[0], "confiance": conv[0], "duree": mean(durs),
                            "p95": percentiles(durs)["p95"], "dans_budget": in_time,
                            "appels": mean(v["appels_llm"] for v in sub)})
            config_rows.append([label, f"{temp:g}", len(sub), pct(conv[0]),
                                f"{pct(p1[0])} {ci(p1[1])}", pct(p2[0]) if use_judge2 else "—",
                                f"{pct(pc[0])} {ci(pc[1])}", f"{pct(pi[0])} {ci(pi[1])}",
                                num(mean(sims), 3), num(mean(durs), 1), num(percentiles(durs)["p95"], 1),
                                pct(in_time), num(mean(v["appels_llm"] for v in sub), 1),
                                num(mean(v["tokens_completion"] for v in sub), 0), num(util, 3)])
    best = max(configs, key=lambda c: (round(c["utilite"], 3), -c["duree"])) if configs else None
    best_by_strategy = {}
    for c in configs:
        cur = best_by_strategy.get(c["generation_strategie"])
        if cur is None or (round(c["utilite"], 3), -c["duree"]) > (round(cur["utilite"], 3), -cur["duree"]):
            best_by_strategy[c["generation_strategie"]] = c

    # ---- boucle : effet d'une itération supplémentaire (paires appariées par trace)
    iter_rows = []
    by_trace: dict[tuple, dict[int, dict]] = {}
    for v in judged:
        if v["strategie"] == "boucle":
            by_trace.setdefault((v["ticket"]["ref"], v["temperature"], v["rep"]), {})[v["max_iter"]] = v
    for m in range(2, max_iter + 1):
        pairs = [p for p in by_trace.values() if m in p and m - 1 in p]
        if not pairs:
            continue
        b = sum(p[m - 1]["juge1"] == "pass" and p[m]["juge1"] != "pass" for p in pairs)
        c = sum(p[m]["juge1"] == "pass" and p[m - 1]["juge1"] != "pass" for p in pairs)
        same_answer = sum(p[m]["reponse"] == p[m - 1]["reponse"] for p in pairs)
        conv_gain = mean(float(p[m]["converge"]) - float(p[m - 1]["converge"]) for p in pairs)
        extra_time = mean(p[m]["duree"] - p[m - 1]["duree"] for p in pairs)
        iter_rows.append([f"{m - 1} → {m}", len(pairs), same_answer, pct(conv_gain), c, b,
                          num(mcnemar_exact(b, c), 3), num(extra_time, 1)])

    # ---- les signaux de confiance (vérificateur de la boucle, sélecteur best-of-n) prédisent-ils le juge ?
    signal_rows = []
    for label in labels:
        sub = [v for v in judged if v["config"] == label and v["strategie"] != "simple"]
        if not sub:
            continue
        tp = sum(v["converge"] and v["juge1"] == "pass" for v in sub)
        fp = sum(v["converge"] and v["juge1"] == "fail" for v in sub)
        tn = sum(not v["converge"] and v["juge1"] == "fail" for v in sub)
        fn = sum(not v["converge"] and v["juge1"] == "pass" for v in sub)
        signal_rows.append([label, f"{tp}/{tp + fp}", pct(tp / (tp + fp) if tp + fp else float("nan")),
                            f"{tn}/{tn + fn}", pct(tn / (tn + fn) if tn + fn else float("nan"))])

    judge_rows = []
    for which, label in (("j1", f"juge principal ({context.services.judge_model})"),
                         ("j2", f"juge secondaire ({context.services.judge2_model})")):
        if which == "j2" and not use_judge2:
            continue
        cells = [label]
        for kind in ("autre_ticket", "generique", "tronquee"):
            res = [verdicts.get((which, t["ref"], a), {}).get("verdict") for k, t, a in control_items if k == kind]
            res = [r for r in res if r in {"pass", "fail"}]
            cells.append(f"{sum(r == 'fail' for r in res)}/{len(res)} ({pct(sum(r == 'fail' for r in res) / len(res)) if res else 'n/a'})")
        judge_rows.append(cells)
    kappa = agreement = float("nan")
    if use_judge2:
        uniq = {}
        for v in judged:
            if v["juge2"] in {"pass", "fail"}:
                uniq[(v["ticket"]["ref"], v["reponse"])] = (v["juge1"], v["juge2"])
        pairs = list(uniq.values())
        kappa = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
        agreement = mean(float(a == b) for a, b in pairs) if pairs else float("nan")
    dim_rows = []
    for d in DIMENSIONS:
        vals = [v["scores1"].get(d) for v in judged if v["scores1"].get(d) is not None]
        dim_rows.append([d, num(mean(vals), 2), sum(x <= 3 for x in vals), len(vals)])

    lines = [f"{len({v['ticket']['ref'] for v in ok})} tickets, {len(judged)} variantes jugées "
             f"({len({(v['ticket']['ref'], v['reponse']) for v in judged})} réponses distinctes). "
             f"Juge principal : {context.services.judge_model} "
             f"({'indépendant du générateur' if context.services.judge_independent else 'MÊME modèle que le générateur : biais d auto-préférence possible'}).",
             f"Budget de génération : {num(budget, 1)} s (budget total {context.params['generation'].get('budget_s', 15)} s "
             "moins prétraitement et recherche). Une réponse plus lente compte comme un échec : l'utilisateur "
             "aura déjà appelé le technicien."]
    if best:
        lines.append(f"Meilleur compromis (utilité = public correct à temps − {weight:g} × public incorrect) : "
                     f"{best['config']}, température {best['temperature']:g} → public correct à temps "
                     f"{pct(best['public_correct_a_temps'])}, public incorrect {pct(best['public_incorrect'])}, "
                     f"{num(best['duree'], 1)} s en moyenne (p95 {num(best['p95'], 1)} s), "
                     f"{num(best['appels'], 1)} appels LLM.")
    for strat, c in sorted(best_by_strategy.items()):
        if best and c is not best:
            lines.append(f"Meilleure variante « {strat} » : {c['config']}, T={c['temperature']:g} — utilité "
                         f"{num(c['utilite'], 3)}, {num(c['duree'], 1)} s, {pct(c['dans_budget'])} dans le budget.")
    if use_judge2:
        lines.append(f"Accord entre juges sur les réponses distinctes : {pct(agreement)}, kappa de Cohen = "
                     f"{num(kappa, 2)}" + (" : accord faible, le verdict d'un seul juge est fragile."
                                           if kappa == kappa and kappa < 0.4 else "."))
    alerts = []
    if errors:
        alerts.append(f"{errors} trace(s) en erreur (exception dans la génération).")
    if guided_errors:
        alerts.append(f"Stratégie guidée : {guided_errors} génération(s) en erreur (serveur indisponible ?) : "
                      "absentes des tableaux ; relancer 04_generation (traces et jugements en cache).")
    if judge_errors:
        alerts.append(f"Juge principal en erreur sur {judge_errors} réponse(s) distincte(s) : absentes des taux ; "
                      "relancer 04_generation (seules ces réponses seront rejugées).")
    if best and best["dans_budget"] < 0.9:
        alerts.append(f"La configuration recommandée ne tient le budget que dans {pct(best['dans_budget'])} des cas : "
                      "envisager une stratégie plus courte ou réduire GENERATION_MAX_TOKENS.")
    if not context.services.judge_independent:
        alerts.append("Le juge principal est le générateur : les taux « pass » sont probablement optimistes. "
                      "Se fier d'abord aux témoins négatifs, à l'accord inter-juges et à l'annotation humaine "
                      "(`a_annoter_generation.csv`, puis `python -m banc_test annotation-score <run_id>`).")
    for cells in judge_rows:
        for cell in cells[1:]:
            try:
                ratio = int(cell.split("/")[0]) / max(1, int(cell.split("/")[1].split(" ")[0]))
            except ValueError:
                continue
            if ratio < 0.8:
                alerts.append(f"{cells[0]} accepte trop de réponses volontairement mauvaises ({cell}) : "
                              "ses verdicts « pass » ne sont pas fiables.")
                break
    current = current_config()
    recommendation = {}
    if best:
        recommendation = {"generation_strategie": best["generation_strategie"], "temperature": best["temperature"]}
        if best["generation_strategie"] == "boucle":
            recommendation["max_iter"] = best["max_iter"]
        if best["generation_strategie"] == "best_of_n":
            recommendation.update({"best_of_n": best["best_of_n"], "selection_modele": best["selection_modele"]})
        if best["generation_strategie"] == "guidee":
            recommendation["guidee_verification"] = 1 if best["max_iter"] else 0
    write_metrics(context, SUITE, {
        "titre": "Génération (branche 3.1) : stratégies, qualité jugée, latence",
        "resume": lines,
        "tableaux": [
            table("Résultats par stratégie et paramètres (IC95 par grappes de tickets)",
                  ["configuration", "temp.", "n", "jugée fiable", "pass juge 1", "pass juge 2",
                   "public correct à temps", "public INCORRECT", "sim. référence", "durée moy. (s)", "p95 (s)",
                   "dans le budget", "appels LLM", "tokens générés", "utilité"], config_rows,
                  note=f"Configuration actuelle : {current['generation_strategie']}, température "
                       f"{current['temperature']:g}, max_iter {current['max_iter']}, best_of_n {current['best_of_n']} "
                       f"({current['selection_modele']}). « jugée fiable » = vérification réussie (boucle, "
                       "guidee + vérif) ou sélecteur « acceptable » (best_of_n) ; simple et guidee = toujours "
                       "publiées. guidee : le petit LLM écrit d'abord les points essentiels, le gros les reçoit "
                       "dans son prompt (mêmes points que la boucle de la même trace). Référence : ne jamais "
                       "publier de réponse générée (tout escalader) donne une utilité de 0."),
            table("Boucle : effet d'une itération supplémentaire (paires appariées)",
                  ["passage", "paires", "réponse inchangée", "gain de fiabilité", "fail→pass", "pass→fail",
                   "p McNemar", "temps ajouté (s)"], iter_rows,
                  note="Une correction n'est utile que si fail→pass dépasse nettement pass→fail."),
            table("Le signal de confiance (vérificateur / sélecteur) prédit-il le verdict du juge ?",
                  ["configuration", "pass | fiable", "taux", "fail | non fiable", "taux"], signal_rows,
                  note="Un bon signal publie surtout des réponses « pass » et escalade surtout des « fail »."),
            table("Témoins négatifs : réponses volontairement mauvaises rejetées par le juge",
                  ["juge", "réponse d'un autre ticket", "réponse générique", "réponse tronquée"], judge_rows,
                  note="Un bon juge rejette ≈100 % de ces réponses ; sinon ses « pass » ne valent pas grand-chose."),
            table("Notes moyennes du juge principal par dimension", ["dimension", "moyenne", "notes ≤ 3", "n"], dim_rows),
        ],
        "figures": _figures(context, configs, budget), "alertes": alerts,
        "valeurs": {"meilleure": best, "meilleures_par_strategie": best_by_strategy, "kappa_juges": kappa,
                    "budget_generation_s": budget, "configurations": configs},
        "recommandation": recommendation,
    })


def _figures(context, configs, budget) -> list[str]:
    if not configs:
        return []
    try:
        pyplot = plt()
    except Exception:
        return []
    colors = {"simple": "#e76f51", "boucle": "#264653", "best_of_n": "#2a9d8f", "guidee": "#e9c46a"}
    fig, ax = pyplot.subplots(figsize=(7, 4.5))
    for c in configs:
        ax.scatter(c["duree"], c["utilite"], color=colors.get(c["generation_strategie"], "#888"), s=30)
        ax.annotate(f"{c['config'].replace('sélection=', '')} T={c['temperature']:g}", (c["duree"], c["utilite"]),
                    fontsize=6, alpha=0.8, xytext=(3, 2), textcoords="offset points")
    for name, color in colors.items():
        ax.scatter([], [], color=color, label=name)
    ax.axhline(0, color="#c00", linestyle=":", linewidth=1, label="tout escalader (utilité 0)")
    ax.axvline(budget, color="#999", linestyle="--", linewidth=1, label="budget génération")
    ax.set_xlabel("durée moyenne de génération (s)")
    ax.set_ylabel("utilité")
    ax.set_title("Qualité utile vs latence par stratégie")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(context.output / "04_strategies.png", dpi=120)
    pyplot.close(fig)
    return ["04_strategies.png"]
