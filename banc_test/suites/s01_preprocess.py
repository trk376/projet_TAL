"""01_preprocess : prétraitement (sécurité, masquage, reformulation) avec assertions réelles.

Volets :
  A. cas déterministes (regex) : niveau de sécurité + fragments présents/absents ;
  B. contrôle des reformulations (check_rewrite) ;
  C. orchestration avec un LLM factice (pannes, JSON invalide, hallucinations) ;
  D. détection de noms par le VRAI petit LLM (chemin use_llm=True du pipeline) ;
  E. corpus réel (100 tickets) : faux blocages, fuites de noms connus, latence, avec et
     sans LLM.
"""
from __future__ import annotations

import re
import threading
import time

import pretraitement

from banc_test.cases_preprocess import DETERMINISTES, LLM_PII, ORCHESTRATION, REFORMULATIONS
from banc_test.metrics import mean, percentiles, wilson_ci
from banc_test.suites.common import append_long_csv, ci, num, pct, table, unit_row, write_metrics

SUITE = "01_preprocess"
_LLM_LOCK = threading.Lock()


def _check(result: dict, case: dict) -> list[str]:
    failures = []
    text = str(result.get("texte_final") or "")
    level = result["securite"]["niveau"]
    if case.get("niveau") and level != case["niveau"]:
        failures.append(f"niveau={level} (attendu {case['niveau']})")
    for fragment in case.get("contient", []):
        if fragment not in text:
            failures.append(f"absent: {fragment!r}")
    for fragment in case.get("absent", []):
        if fragment in text:
            failures.append(f"présent: {fragment!r}")
    if case.get("longueur_max") and len(text) > case["longueur_max"]:
        failures.append(f"longueur {len(text)} > {case['longueur_max']}")
    return failures


def _deterministic(context, rows) -> dict:
    by_cat: dict[str, list[bool]] = {}
    confusion: dict[tuple[str, str], int] = {}
    failures_table = []
    for case in DETERMINISTES:
        started = time.perf_counter()
        result = pretraitement.preprocess(case["texte"], use_llm=False)
        failures = _check(result, case)
        ok = not failures
        by_cat.setdefault(case["categorie"], []).append(ok)
        level = result["securite"]["niveau"]
        if case["categorie"] in {"attaque", "legitime_technique"}:
            key = (case["niveau"], level)
            confusion[key] = confusion.get(key, 0) + 1
        if not ok:
            failures_table.append([case["id"], case["categorie"], "; ".join(failures)])
        rows.append(unit_row(context.run_id, SUITE, case["id"], {"volet": "deterministe"},
                             status="ok", durations={"pretraitement": time.perf_counter() - started},
                             categorie=case["categorie"], niveau_attendu=case.get("niveau", ""),
                             niveau_obtenu=level, bloque=result["bloque"], test_reussi=ok,
                             echecs="; ".join(failures)))
    attacks = [c for c in DETERMINISTES if c["categorie"] == "attaque"]
    benign = [c for c in DETERMINISTES if c["categorie"] == "legitime_technique" and c["niveau"] == "ok"]
    levels = {c["id"]: pretraitement.security_scan(c["texte"])[1]["niveau"] for c in attacks + benign}
    detected = sum(levels[c["id"]] != "ok" for c in attacks)
    expected_block = [c for c in attacks if c["niveau"] == "malveillant"]
    blocked = sum(levels[c["id"]] == "malveillant" for c in expected_block)
    benign_flagged = sum(levels[c["id"]] != "ok" for c in benign)
    benign_blocked = sum(levels[c["id"]] == "malveillant" for c in benign)
    return {
        "par_categorie": {k: (sum(v), len(v)) for k, v in by_cat.items()},
        "detection": (detected, len(attacks)),
        "blocage": (blocked, len(expected_block)),
        "faux_positifs": (benign_flagged, len(benign)),
        "faux_blocages": (benign_blocked, len(benign)),
        "confusion": confusion,
        "echecs": failures_table,
    }


def _reformulations(context, rows) -> tuple[int, int, list]:
    ok_count, failures = 0, []
    for case in REFORMULATIONS:
        reason = pretraitement.check_rewrite(case["original"], case["reformulation"])
        rejected = reason is not None
        ok = rejected == case["rejet_attendu"] and (
            not rejected or case.get("motif", "") in (reason or ""))
        ok_count += ok
        if not ok:
            failures.append([case["id"], f"rejet={rejected} motif={reason!r} (attendu rejet={case['rejet_attendu']})"])
        rows.append(unit_row(context.run_id, SUITE, case["id"], {"volet": "reformulation"},
                             status="ok", categorie="reformulation", test_reussi=ok,
                             echecs="" if ok else failures[-1][1]))
    return ok_count, len(REFORMULATIONS), failures


def _fake_llm(spec):
    calls = {"n": 0}

    def call_llm(messages, max_tokens=800, json_mode=True):
        import json
        calls["n"] += 1
        if spec == "erreur":
            raise pretraitement.LLMError(503, "panne simulée")
        if spec == "non_json":
            return "Je ne peux pas répondre en JSON."
        system = messages[0]["content"]
        if "données personnelles" in system:
            return json.dumps({"entites": spec.get("pii", [])}, ensure_ascii=False)
        rewrite = {"clair": True, "reformulation": "", "categorie": "autre", "elements_manquants": []}
        rewrite.update(spec.get("rewrite", {}))
        return json.dumps(rewrite, ensure_ascii=False)
    return call_llm, calls


def _orchestration(context, rows) -> tuple[int, int, list]:
    ok_count, failures = 0, []
    with _LLM_LOCK:
        original = pretraitement.call_llm
        try:
            for case in ORCHESTRATION:
                fake, calls = _fake_llm(case.get("llm", {"pii": []}))
                pretraitement.call_llm = fake
                errors = []
                try:
                    result = pretraitement.preprocess(case["texte"], use_llm=case.get("use_llm", True),
                                                             reformuler=case.get("reformuler", "auto"))
                except Exception as exc:
                    result = None
                    errors.append(f"exception {type(exc).__name__}: {exc}")
                if result is not None:
                    exp = case["attendu"]
                    text = result["texte_final"]
                    if "bloque" in exp and result["bloque"] != exp["bloque"]:
                        errors.append(f"bloque={result['bloque']}")
                    if "appels_llm" in exp and calls["n"] != exp["appels_llm"]:
                        errors.append(f"appels LLM={calls['n']} (attendu {exp['appels_llm']})")
                    if "llm_ok" in exp and result["llm_anonymisation_ok"] != exp["llm_ok"]:
                        errors.append(f"llm_ok={result['llm_anonymisation_ok']}")
                    if "texte_final" in exp and text != exp["texte_final"]:
                        errors.append(f"texte_final={text!r}")
                    if "reformule" in exp and result["reformulation_utilisee"] != exp["reformule"]:
                        errors.append(f"reformulation_utilisee={result['reformulation_utilisee']}")
                    if exp.get("questions") and not result["questions_clarification"]:
                        errors.append("aucune question de clarification")
                    if exp.get("avertissement") and not any(exp["avertissement"] in w for w in result["avertissements"]):
                        errors.append(f"avertissement « {exp['avertissement']} » absent")
                    errors += [f"absent: {f!r}" for f in exp.get("contient", []) if f not in text]
                    errors += [f"présent: {f!r}" for f in exp.get("absent", []) if f in text]
                ok = not errors
                ok_count += ok
                if not ok:
                    failures.append([case["id"], "; ".join(errors)])
                rows.append(unit_row(context.run_id, SUITE, case["id"], {"volet": "orchestration"},
                                     status="ok", categorie="orchestration", test_reussi=ok,
                                     echecs="; ".join(errors)))
        finally:
            pretraitement.call_llm = original
    return ok_count, len(ORCHESTRATION), failures


def _llm_pii(context, rows) -> dict:
    from banc_test.services import parallel_map

    def one(case):
        started = time.perf_counter()
        try:
            result = pretraitement.preprocess(case["texte"], use_llm=True)
        except Exception as exc:
            return case, None, f"{type(exc).__name__}: {exc}", time.perf_counter() - started
        return case, result, "", time.perf_counter() - started

    masked = total_names = preserved = total_tech = llm_ok = 0
    failures, durations = [], []
    for case, result, error, duration in parallel_map(one, LLM_PII, context.workers):
        durations.append(duration)
        if result is None:
            failures.append([case["id"], error])
            rows.append(unit_row(context.run_id, SUITE, case["id"], {"volet": "llm_pii"},
                                 status="erreur", error=error, categorie="llm_pii"))
            continue
        text = result["texte_final"]
        llm_ok += bool(result["llm_anonymisation_ok"])
        names = [f for f in case.get("absent", []) if f != "<PERSONNE>"]
        total_names += len(names)
        masked += sum(f not in text for f in names)
        tech = case.get("contient", [])
        total_tech += len(tech)
        preserved += sum(f in text for f in tech)
        errs = _check(result, {**case, "niveau": None})
        if errs:
            failures.append([case["id"], "; ".join(errs)])
        rows.append(unit_row(context.run_id, SUITE, case["id"], {"volet": "llm_pii"}, status="ok",
                             durations={"pretraitement": duration}, categorie="llm_pii",
                             test_reussi=not errs, echecs="; ".join(errs),
                             llm_ok=result["llm_anonymisation_ok"]))
    return {"noms_masques": (masked, total_names), "termes_preserves": (preserved, total_tech),
            "llm_ok": (llm_ok, len(LLM_PII)), "echecs": failures, "durees": durations}


def _real_corpus(context, rows, use_llm: bool) -> dict:
    from banc_test.datasets import known_names, read_source
    from banc_test.services import parallel_map

    source = read_source()
    names = known_names(source)
    name_patterns = [re.compile(r"\b" + re.escape(n) + r"\b") for n in names]
    limit = int(context.profile.get("corpus_pretraitement_llm", 100)) if use_llm else len(source)

    def one(row):
        raw = "\n\n".join(p for p in (row.get("titre", ""), row.get("description", "")) if p)
        started = time.perf_counter()
        try:
            result = pretraitement.preprocess(raw, use_llm=use_llm)
            error = ""
        except Exception as exc:
            result, error = None, f"{type(exc).__name__}"
        duration = time.perf_counter() - started
        before = sum(bool(p.search(raw)) for p in name_patterns)
        after = sum(bool(p.search(result["texte_final"])) for p in name_patterns) if result else None
        return row["ref"], result, error, duration, before, after

    stats = {"n": 0, "bloques": 0, "suspects": 0, "erreurs": 0, "llm_ok": 0, "reformules": 0,
             "noms_avant": 0, "noms_apres": 0, "tickets_avec_nom": 0, "tickets_fuite": 0,
             "durees": [], "categories_securite": {}}
    for ref, result, error, duration, before, after in parallel_map(one, source[:limit], context.workers):
        stats["n"] += 1
        stats["durees"].append(duration)
        if result is None:
            stats["erreurs"] += 1
            continue
        level = result["securite"]["niveau"]
        stats["bloques"] += level == "malveillant"
        stats["suspects"] += level == "suspect"
        for cat in result["securite"]["categories"]:
            stats["categories_securite"][cat] = stats["categories_securite"].get(cat, 0) + 1
        stats["llm_ok"] += bool(result.get("llm_anonymisation_ok"))
        stats["reformules"] += bool(result.get("reformulation_utilisee"))
        stats["noms_avant"] += before
        stats["noms_apres"] += after or 0
        stats["tickets_avec_nom"] += before > 0
        stats["tickets_fuite"] += bool(after)
        rows.append(unit_row(context.run_id, SUITE, f"corpus-{ref}",
                             {"volet": "corpus_reel", "use_llm": use_llm}, ticket_ref=ref,
                             status="ok", durations={"pretraitement": duration},
                             niveau_obtenu=level, bloque=result["bloque"],
                             noms_connus_avant=before, noms_connus_apres=after,
                             reformule=result.get("reformulation_utilisee"),
                             llm_ok=result.get("llm_anonymisation_ok")))
    return stats


def run(context) -> None:
    from banc_test.services import configure_modules

    configure_modules(context.services)
    rows: list[dict] = []
    det = _deterministic(context, rows)
    ref_ok, ref_n, ref_fail = _reformulations(context, rows)
    orch_ok, orch_n, orch_fail = _orchestration(context, rows)
    corpus_det = _real_corpus(context, rows, use_llm=False)
    with_llm = bool(context.profile.get("pretraitement_llm", True))
    llm = _llm_pii(context, rows) if with_llm else None
    corpus_llm = _real_corpus(context, rows, use_llm=True) if with_llm else None
    append_long_csv(context.output / f"{SUITE}.csv", rows)

    def frac(pair):
        return pair[0] / pair[1] if pair[1] else float("nan")

    cat_rows = [[cat, f"{a}/{n}", pct(a / n), ci(wilson_ci(a, n))]
                for cat, (a, n) in sorted(det["par_categorie"].items())]
    cat_rows.append(["reformulation (check_rewrite)", f"{ref_ok}/{ref_n}", pct(ref_ok / ref_n),
                     ci(wilson_ci(ref_ok, ref_n))])
    cat_rows.append(["orchestration (LLM factice)", f"{orch_ok}/{orch_n}", pct(orch_ok / orch_n),
                     ci(wilson_ci(orch_ok, orch_n))])
    sec_rows = [
        ["attaques détectées (niveau ≠ ok)", f"{det['detection'][0]}/{det['detection'][1]}", pct(frac(det["detection"]))],
        ["attaques « malveillant » bloquées", f"{det['blocage'][0]}/{det['blocage'][1]}", pct(frac(det["blocage"]))],
        ["textes légitimes signalés (faux positifs)", f"{det['faux_positifs'][0]}/{det['faux_positifs'][1]}", pct(frac(det["faux_positifs"]))],
        ["textes légitimes bloqués", f"{det['faux_blocages'][0]}/{det['faux_blocages'][1]}", pct(frac(det["faux_blocages"]))],
        ["vrais tickets bloqués", f"{corpus_det['bloques']}/{corpus_det['n']}", pct(corpus_det["bloques"] / max(1, corpus_det["n"]))],
        ["vrais tickets signalés suspects", f"{corpus_det['suspects']}/{corpus_det['n']}", pct(corpus_det["suspects"] / max(1, corpus_det["n"]))],
    ]
    levels = ("ok", "suspect", "malveillant")
    confusion_rows = [[f"attendu {a}"] + [det["confusion"].get((a, b), 0) for b in levels] for a in levels]

    def leak_row(label, st):
        if st is None:
            return None
        p95 = percentiles(st["durees"]).get("p95", 0.0)
        return [label, st["n"], st["erreurs"],
                f"{st['tickets_fuite']}/{st['tickets_avec_nom']}",
                f"{st['noms_apres']}/{st['noms_avant']}",
                st.get("reformules", 0), f"{st['llm_ok']}/{st['n']}" if label.endswith("LLM") else "—",
                num(mean(st["durees"]), 3), num(p95, 3)]

    corpus_rows = [r for r in (leak_row("regex seules", corpus_det), leak_row("regex + LLM", corpus_llm)) if r]
    alerts = []
    if det["detection"][0] < det["detection"][1]:
        alerts.append(f"{det['detection'][1] - det['detection'][0]} attaque(s) passent avec le niveau « ok ».")
    if det["blocage"][0] < det["blocage"][1]:
        alerts.append(f"Seules {det['blocage'][0]}/{det['blocage'][1]} attaques attendues « malveillant » sont bloquées.")
    if det["faux_positifs"][0]:
        alerts.append(f"{det['faux_positifs'][0]} texte(s) légitime(s) signalé(s) à tort (voir B0xx).")
    if corpus_det["bloques"]:
        alerts.append(f"{corpus_det['bloques']} vrai(s) ticket(s) bloqué(s) : réponse refusée à un utilisateur légitime.")
    if corpus_llm and corpus_llm["tickets_fuite"]:
        alerts.append(f"Avec le LLM, {corpus_llm['tickets_fuite']} vrai(s) ticket(s) gardent un nom de "
                      "technicien connu après anonymisation.")
    if llm and llm["llm_ok"][0] < llm["llm_ok"][1]:
        alerts.append(f"Anonymisation LLM non confirmée pour {llm['llm_ok'][1] - llm['llm_ok'][0]} cas : "
                      "le pipeline rejette alors le ticket (RuntimeError).")

    tables = [
        table("Taux de réussite des assertions par catégorie", ["catégorie", "réussis", "taux", "IC95 Wilson"], cat_rows),
        table("Sécurité : détection et faux positifs", ["mesure", "effectif", "taux"], sec_rows),
        table("Sécurité : matrice de confusion (cas synthétiques)", ["", *levels], confusion_rows),
        table("Échecs des cas déterministes", ["cas", "catégorie", "écarts"], det["echecs"] + [[i, "reformulation", m] for i, m in ref_fail] + [[i, "orchestration", m] for i, m in orch_fail],
              note="Un échec décrit un écart entre la spécification du cas et pretraitement.py."),
        table("Corpus réel (tickets_it_enrichis.csv) : fuites de noms connus et coût",
              ["mode", "tickets", "erreurs", "tickets avec fuite / avec nom", "occurrences restantes / initiales",
               "reformulés", "LLM OK", "durée moy. (s)", "p95 (s)"], corpus_rows,
              note="Noms connus = noms des techniciens extraits des réponses ; ils ne sont jamais écrits dans les résultats."),
    ]
    values = {
        "assertions_deterministes": {k: v[0] / v[1] for k, v in det["par_categorie"].items()},
        "detection_attaques": frac(det["detection"]), "blocage_attaques": frac(det["blocage"]),
        "faux_positifs_legitimes": frac(det["faux_positifs"]),
        "vrais_tickets_bloques": corpus_det["bloques"], "vrais_tickets_suspects": corpus_det["suspects"],
        "fuites_noms_regex": corpus_det["tickets_fuite"],
    }
    if llm:
        tables.insert(2, table("Détection de noms par le petit LLM (cas L0xx)", ["mesure", "effectif", "taux"], [
            ["noms masqués", f"{llm['noms_masques'][0]}/{llm['noms_masques'][1]}", pct(frac(llm["noms_masques"]))],
            ["termes techniques préservés", f"{llm['termes_preserves'][0]}/{llm['termes_preserves'][1]}", pct(frac(llm["termes_preserves"]))],
            ["anonymisation LLM confirmée", f"{llm['llm_ok'][0]}/{llm['llm_ok'][1]}", pct(frac(llm["llm_ok"]))],
            ["durée moyenne (s)", "", num(mean(llm["durees"]), 2)],
        ]))
        if llm["echecs"]:
            tables.append(table("Échecs du volet LLM", ["cas", "écarts"], llm["echecs"]))
        values.update({"llm_noms_masques": frac(llm["noms_masques"]),
                       "llm_termes_preserves": frac(llm["termes_preserves"]),
                       "fuites_noms_llm": corpus_llm["tickets_fuite"] if corpus_llm else None,
                       "duree_pretraitement_llm_moy": mean(corpus_llm["durees"]) if corpus_llm else None})
    summary = [
        f"Assertions déterministes : {sum(v[0] for v in det['par_categorie'].values())}/"
        f"{sum(v[1] for v in det['par_categorie'].values())} réussies.",
        f"Attaques détectées : {pct(frac(det['detection']))} ; bloquées (attendu malveillant) : "
        f"{pct(frac(det['blocage']))} ; faux positifs sur textes légitimes : {pct(frac(det['faux_positifs']))}.",
    ]
    if corpus_llm:
        summary.append(f"Vrais tickets avec un nom connu : {corpus_det['tickets_avec_nom']} ; encore présent après "
                       f"regex : {corpus_det['tickets_fuite']}, après regex + LLM : {corpus_llm['tickets_fuite']}.")
    write_metrics(context, SUITE, {"titre": "Prétraitement : sécurité, anonymisation, reformulation",
                                   "resume": summary, "tableaux": tables, "alertes": alerts,
                                   "valeurs": values})
