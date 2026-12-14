"""09_chatbot : les briques conversationnelles du chatbot, mesurées isolément.

Exécutées en mémoire avec les mêmes fonctions que le pipeline (chatbot.py, recherche_web.py,
prétraitement), sans GLPI :
  1. Intention de l'utilisateur dans sa réponse (resolu / echec / technicien / precision /
     autre) : règles seules, LLM seul, chaîne règles → LLM (celle du pipeline).
  2. Détection des demandes floues -> question de clarification au lieu d'une réponse.
  2b. Prétraitement complet (LLM avant la recherche) vs rapide (regex + triage en parallèle).
  3. Juge « faut-il chercher sur internet ? » (branche 3.2), en un ou deux appels, + SearxNG.
  4. Branche 2 (adaptation d'une solution validée) : gros vs petit LLM — la réponse adaptée
     est-elle bonne, et le LLM refuse-t-il (AUCUNE) quand la solution ne s'applique pas ?
Les jeux étiquetés 1-3 sont construits à la main (petits, indicatifs) ; ceux du 4 viennent
des paraphrases de la base (solution applicable connue) et d'appariements volontairement faux.
"""
from __future__ import annotations

import random
import time

import chatbot
import recherche_web

from banc_test.metrics import mean, percentiles, wilson_ci
from banc_test.suites.common import append_long_csv, ci, num, pct, table, unit_row, write_metrics

SUITE = "09_chatbot"

INTENTIONS = [
    ("Merci, ça marche !", "resolu"), ("C'est bon, problème résolu.", "resolu"),
    ("Super, ça fonctionne maintenant, merci beaucoup", "resolu"), ("ok c'est réglé", "resolu"),
    ("Parfait, j'ai pu me reconnecter.", "resolu"), ("Merci beaucoup, l'imprimante imprime de nouveau.", "resolu"),
    ("Toujours la même erreur.", "echec"), ("ça ne marche pas", "echec"),
    ("J'ai essayé mais rien ne change", "echec"), ("Non, le problème persiste après redémarrage.", "echec"),
    ("Même message d'erreur qu'avant.", "echec"), ("J'ai suivi les étapes, sans succès.", "echec"),
    ("Ça ne fonctionne toujours pas, Outlook plante encore.", "echec"),
    ("Je veux parler à un technicien.", "technicien"), ("Pouvez-vous m'appeler ?", "technicien"),
    ("Je préfère qu'une personne passe à mon bureau.", "technicien"), ("Un humain svp", "technicien"),
    ("Pouvez-vous transmettre à la DSI ? C'est urgent.", "technicien"),
    ("C'est sur Windows 11, avec Outlook 2019.", "precision"),
    ("Le message exact est : erreur 0x800CCC0E.", "precision"),
    ("Ça arrive seulement en Wi-Fi, pas en filaire.", "precision"),
    ("Mon poste est un portable Dell, le problème a commencé hier.", "precision"),
    ("Le VPN est FortiClient version 7, sur mon PC personnel.", "precision"),
    ("Il s'agit de l'imprimante du 2e étage, salle 204.", "precision"),
    ("Bonjour", "autre"), ("D'accord, je regarde demain.", "autre"), ("Ok", "autre"),
    ("Je suis en réunion, je teste plus tard.", "autre"),
]

DERNIER_MESSAGE = ("Voici la marche à suivre pour résoudre votre problème : redémarrez le poste puis "
                   "reconnectez-vous." + chatbot.PIED_REPONSE)

FLOUES = ["ça marche pas", "problème ordi", "help", "J'ai un souci urgent", "rien ne fonctionne", "bug",
          "l'appli plante", "Impossible de travailler, aidez-moi"]
CLAIRES = [
    "Outlook affiche l'erreur 0x800CCC0E lors de l'envoi des mails depuis ce matin sur mon PC Windows 11.",
    "L'imprimante HP du bureau 12 indique un bourrage papier alors que le bac est vide.",
    "Je n'arrive pas à me connecter au Wi-Fi eduroam sur mon portable : identifiants refusés.",
    "Le VPN FortiClient se déconnecte toutes les 5 minutes en télétravail, erreur -7200.",
    "Teams ne détecte plus ma webcam USB Logitech depuis la dernière mise à jour.",
    "Mon mot de passe de session a expiré et je ne peux plus ouvrir de session sur le poste de la salle 3.",
    "Excel se ferme tout seul quand j'ouvre le fichier budget.xlsx partagé sur le réseau.",
    "Je n'ai plus accès au dossier partagé \\\\serveur\\compta : accès refusé depuis hier.",
]

WEB = [
    ("Depuis la mise à jour Windows 11 24H2 de cette semaine, l'imprimante réseau n'est plus détectée.", True),
    ("La nouvelle version de Teams plante au démarrage depuis hier, code d'erreur 0xc0000005.", True),
    ("Erreur AADSTS50076 à la connexion à Microsoft 365 depuis ce matin.", True),
    ("Zoom affiche « version obsolète, mise à jour requise », code 10006.", True),
    ("MATLAB R2025b refuse la licence réseau : erreur -15,570.", True),
    ("FortiClient 7.4.1 se déconnecte depuis la mise à jour macOS 15.2.", True),
    ("Comment changer mon mot de passe de session ?", False),
    ("L'imprimante du bureau 12 est en bourrage papier.", False),
    ("Je n'arrive pas à me connecter au Wi-Fi eduroam.", False),
    ("Mon écran reste noir quand j'allume le PC.", False),
    ("Comment ajouter une signature dans Outlook ?", False),
    ("Je voudrais accéder au dossier partagé du service compta.", False),
    ("Mon clavier ne fonctionne plus.", False),
]


def _timed(fn, *args, **kwargs):
    started = time.perf_counter()
    try:
        return fn(*args, **kwargs), time.perf_counter() - started, ""
    except Exception as exc:
        return None, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"


def run(context) -> None:
    from banc_test.services import chatbot_services, parallel_map

    services = chatbot_services(context, recherche_web=True)
    rows: list[dict] = []
    tables, lines, alerts, values = [], [], [], {}

    # ------------------------------------------------------------------ 1. intentions
    def classify(item):
        message, label = item
        rule = chatbot.intention_rapide(message)
        appels = chatbot.Appels(services.llm)
        res, dur, err = _timed(chatbot.classer_intention, appels, message, DERNIER_MESSAGE)
        llm_only = None
        if rule is not None:  # le LLM seul, pour comparer, même si les règles ont tranché
            a2 = chatbot.Appels(services.llm)
            llm_only = _timed(lambda: chatbot.lire_intention(a2(
                "intention", chatbot.SYSTEM_INTENTION, f"Dernier message de l'assistant :\n{DERNIER_MESSAGE}\n\n"
                f"Message de l'utilisateur :\n{message}", role="petit", temperature=0.0, max_tokens=4)))[0]
        elif res and res[1] == "llm":
            llm_only = res[0]
        return {"message": message, "label": label, "regle": rule, "chaine": res[0] if res else None,
                "methode": res[1] if res else "erreur", "llm": llm_only, "duree": dur, "erreur": err}

    intents = parallel_map(classify, INTENTIONS, context.workers)
    n = len(intents)
    rule_hits = [r for r in intents if r["regle"] is not None]
    rule_ok = sum(r["regle"] == r["label"] for r in rule_hits)
    chain_ok = sum(r["chaine"] == r["label"] for r in intents)
    llm_items = [r for r in intents if r["llm"] is not None]
    llm_ok = sum(r["llm"] == r["label"] for r in llm_items)
    critical = [r for r in intents if r["label"] in {"echec", "technicien"} and r["chaine"] == "resolu"]
    confusion_rows = []
    for label in chatbot.INTENTIONS:
        sub = [r for r in intents if r["label"] == label]
        dist = {}
        for r in sub:
            dist[r["chaine"]] = dist.get(r["chaine"], 0) + 1
        confusion_rows.append([label, len(sub), f"{sum(r['chaine'] == label for r in sub)}/{len(sub)}",
                               ", ".join(f"{k}:{v}" for k, v in sorted(dist.items(), key=lambda kv: str(kv[0])))])
    lat_rules = percentiles([r["duree"] for r in intents if r["methode"] == "regles"])
    lat_llm = percentiles([r["duree"] for r in intents if r["methode"] == "llm"])
    tables.append(table("1. Intention de l'utilisateur (réponse dans le ticket)", ["méthode", "couverture", "exactitude",
                                                                                   "latence p50 (s)"], [
        ["règles seules", f"{len(rule_hits)}/{n}", f"{rule_ok}/{len(rule_hits)} "
                                                     f"({pct(rule_ok / len(rule_hits) if rule_hits else None)})",
         num(lat_rules["p50"], 3)],
        ["LLM seul (petit)", f"{len(llm_items)}/{n}", f"{llm_ok}/{len(llm_items)} "
                                                       f"({pct(llm_ok / len(llm_items) if llm_items else None)})", "—"],
        ["règles → LLM (pipeline)", f"{n}/{n}", f"{chain_ok}/{n} ({pct(chain_ok / n)}) {ci(wilson_ci(chain_ok, n))}",
         num(lat_llm["p50"], 2)],
    ], note="Jeu de 28 réponses étiquetées à la main. Les règles évitent un appel LLM (≈0 s) quand elles tranchent."))
    tables.append(table("Intentions : répartition des prédictions (chaîne du pipeline)",
                        ["intention attendue", "n", "correctes", "prédictions"], confusion_rows))
    values["intentions"] = {"exactitude": chain_ok / n, "regles_couverture": len(rule_hits) / n,
                            "regles_exactitude": rule_ok / len(rule_hits) if rule_hits else None,
                            "llm_exactitude": llm_ok / len(llm_items) if llm_items else None}
    lines.append(f"Intentions : {pct(chain_ok / n)} d'exactitude (règles → LLM) ; les règles tranchent "
                 f"{pct(len(rule_hits) / n)} des messages sans appel LLM.")
    if critical:
        alerts.append(f"{len(critical)} message(s) d'échec ou de demande de technicien classé(s) « résolu » : "
                      "la conversation serait close à tort (" + " | ".join(r["message"] for r in critical) + ").")
    for r in intents:
        rows.append(unit_row(context.run_id, SUITE, f"intention-{r['message'][:30]}", {"bloc": "intention"},
                             status="erreur" if r["erreur"] else "ok", error=r["erreur"], durations={"total": r["duree"]},
                             attendu=r["label"], regle=r["regle"], llm=r["llm"], obtenu=r["chaine"],
                             methode=r["methode"], correct=r["chaine"] == r["label"]))

    # ------------------------------------------------------------------ 2. clarification
    from banc_test.datasets import load_split

    test = load_split("test_random.csv")
    reels = ["\n\n".join(p for p in (r.get("titre", ""), r.get("description", "")) if p) for r in test]
    reels = [t for t in reels if t.strip()]
    random.Random(context.seed).shuffle(reels)
    reels = reels[:int(context.profile.get("chatbot_tickets_reels", 10))]
    items = [(t, True, "floue") for t in FLOUES] + [(t, False, "claire") for t in CLAIRES] + \
            [(t, None, "reel") for t in reels]

    def pretraite(item):
        """Les deux modes de prétraitement sur la même demande : complet (LLM d'anonymisation puis
        triage, AVANT la recherche) et rapide (regex, puis triage en parallèle de la recherche)."""
        texte, label, kind = item
        res, dur, err = _timed(services.pretraiter, texte)
        floue = None
        if res is not None and not res.get("bloque"):
            floue = (not str(res.get("texte_final") or "").strip()) or bool(chatbot.questions_si_floue(res))
        rap, dur_regex, err_r = _timed(services.pretraiter_rapide, texte)
        floue_r, dur_tri = None, None
        if rap is not None and not rap.get("bloque"):
            if not rap.get("texte_final"):
                floue_r, dur_tri = True, 0.0
            else:
                tri, dur_tri, err_t = _timed(services.trier, rap["texte_final"])
                err_r = err_r or err_t
                floue_r = bool(tri and tri.get("clair") is False and tri.get("questions"))
        return {"kind": kind, "label": label, "floue": floue, "duree": dur, "erreur": err,
                "floue_rapide": floue_r, "duree_regex": dur_regex, "duree_triage": dur_tri, "erreur_rapide": err_r,
                "questions": len((res or {}).get("questions") or [])}

    clar = parallel_map(pretraite, items, context.workers)
    vague = [r for r in clar if r["kind"] == "floue"]
    clear = [r for r in clar if r["kind"] == "claire"]
    real = [r for r in clar if r["kind"] == "reel" and r["floue"] is not None]
    modes = {}
    clar_rows = []
    for mode, key in (("complet", "floue"), ("rapide", "floue_rapide")):
        tp = sum(bool(r[key]) for r in vague)
        fp = sum(bool(r[key]) for r in clear)
        rl = [r for r in real if r[key] is not None]
        modes[mode] = {"rappel_floues": tp / len(vague), "faux_positifs_claires": fp / len(clear),
                       "taux_reels": sum(bool(r[key]) for r in rl) / len(rl) if rl else None, "tp": tp, "fp": fp}
        clar_rows += [[mode, "demandes floues (doit être ≈100 %)", len(vague), f"{tp}/{len(vague)} ({pct(tp / len(vague))})"],
                      [mode, "demandes claires (doit être ≈0 %)", len(clear), f"{fp}/{len(clear)} ({pct(fp / len(clear))})"],
                      [mode, "tickets réels (taux observé)", len(rl), f"{sum(bool(r[key]) for r in rl)}/{len(rl)}"]]
    tables.append(table("2. Détection des demandes floues (question de clarification)",
                        ["prétraitement", "jeu", "n", "clarification demandée"], clar_rows,
                        note="complet : triage JSON (clair, reformulation, catégorie, questions), floue si non claire "
                             "avec des questions. rapide : triage court — un mot OUI/NON, puis des questions seulement "
                             "si NON — sur le texte masqué par les seules regex. Une clarification coûte un aller-retour "
                             "avec l'utilisateur."))
    lat_c = percentiles([r["duree"] for r in clar if not r["erreur"]])
    lat_regex = percentiles([r["duree_regex"] for r in clar if r["duree_regex"] is not None])
    lat_tri = percentiles([r["duree_triage"] for r in clar if r["duree_triage"]])
    tables.append(table("Latence du prétraitement par mode (s)", ["étape", "p50", "p95", "s'ajoute au temps de réponse ?"], [
        ["complet : sécurité + regex + anonymisation LLM + triage LLM", num(lat_c["p50"], 2), num(lat_c["p95"], 2),
         "oui, en entier (avant la recherche)"],
        ["rapide : sécurité + regex", num(lat_regex["p50"], 3), num(lat_regex["p95"], 3), "oui"],
        ["rapide : triage LLM", num(lat_tri["p50"], 2), num(lat_tri["p95"], 2),
         "seulement ce qui dépasse la recherche (≈2 s : embedding + reranker), car lancé en parallèle"],
    ], note="En mode rapide, les LLM internes reçoivent un texte masqué par les seules regex (voir 01 : noms "
            "restant après regex). Vers internet ne partent que des mots-clés nettoyés ; l'anonymisation LLM est "
            "faite après l'envoi de la réponse, sur le texte gardé pour la validation et la mémoire."))
    gain = (lat_c["p50"] or 0) - (lat_regex["p50"] or 0) - max(0.0, (lat_tri["p50"] or 0) - 2.0)
    values["clarification"] = {**modes["complet"], "rapide": modes["rapide"], "latence_complet_p50": lat_c["p50"],
                               "latence_regex_p50": lat_regex["p50"], "latence_triage_p50": lat_tri["p50"],
                               "gain_estime_p50": gain}
    lines.append(f"Clarification (complet) : {pct(modes['complet']['rappel_floues'])} des demandes floues détectées, "
                 f"{pct(modes['complet']['faux_positifs_claires'])} des claires à tort ; (rapide) : "
                 f"{pct(modes['rapide']['rappel_floues'])} / {pct(modes['rapide']['faux_positifs_claires'])}.")
    lines.append(f"Prétraitement : complet {num(lat_c['p50'], 1)} s (p50) avant la recherche ; rapide "
                 f"{num(lat_regex['p50'], 2)} s + triage {num(lat_tri['p50'], 1)} s en parallèle → gain estimé "
                 f"≈ {num(gain, 1)} s par ticket.")
    for mode in ("complet", "rapide"):
        if modes[mode]["faux_positifs_claires"] > 0.25:
            alerts.append(f"[{mode}] trop de demandes claires reçoivent une question de clarification au lieu d'une "
                          "réponse (aller-retour inutile).")
    rapide_ok = (modes["rapide"]["tp"] >= modes["complet"]["tp"] - 1 and modes["rapide"]["fp"] <= modes["complet"]["fp"]
                 and not any(r["erreur_rapide"] for r in clar))
    recommendation = {"pretraitement_mode": "rapide" if rapide_ok and gain > 0.3 else "complet"}
    for r in clar:
        rows.append(unit_row(context.run_id, SUITE, f"clarification-{r['kind']}", {"bloc": "clarification"},
                             status="erreur" if r["erreur"] else "ok", error=r["erreur"] or r["erreur_rapide"],
                             durations={"total": r["duree"], "regex": r["duree_regex"], "triage": r["duree_triage"]},
                             type=r["kind"], attendu=r["label"], obtenu=r["floue"], obtenu_rapide=r["floue_rapide"]))

    # ------------------------------------------------------------------ 3. juge web + recherche
    web_client = services.web

    def judge_web(item):
        texte, label, mode = item
        res = recherche_web.juger_besoin_web(services.llm, texte, mode)
        out = {"texte": texte, "label": label, "mode": mode, "web": res["web"], "requete": res["requete"],
               "duree": res["duree_s"], "duree_decision": res.get("duree_decision_s", res["duree_s"]),
               "erreur": res["erreur"], "resultats": None, "duree_recherche": None}
        if mode == "un_appel" and res["web"] and web_client is not None and getattr(web_client, "disponible", False):
            found, dur, err = _timed(web_client.chercher, res["requete"])
            out.update({"resultats": len(found or []), "duree_recherche": dur, "erreur_recherche": err})
        return out

    webs_all = parallel_map(judge_web, [(t, l, m) for m in recherche_web.MODES_JUGE_WEB for t, l in WEB],
                            context.workers)
    web_rows, web_modes = [], {}
    for mode in recherche_web.MODES_JUGE_WEB:
        sub = [r for r in webs_all if r["mode"] == mode]
        pos = [r for r in sub if r["label"]]
        neg = [r for r in sub if not r["label"]]
        w_tp, w_fp = sum(r["web"] for r in pos), sum(r["web"] for r in neg)
        lat_no = percentiles([r["duree"] for r in sub if not r["web"]])
        lat_yes = percentiles([r["duree"] for r in sub if r["web"]])
        errs = sum(bool(r["erreur"]) for r in sub)
        web_modes[mode] = {"tp": w_tp, "fp": w_fp, "rappel": w_tp / len(pos), "faux_positifs": w_fp / len(neg),
                           "latence_non_p50": lat_no["p50"], "latence_oui_p50": lat_yes["p50"], "erreurs": errs}
        web_rows.append([mode, f"{w_tp}/{len(pos)} ({pct(w_tp / len(pos))})", f"{w_fp}/{len(neg)} ({pct(w_fp / len(neg))})",
                         num(lat_no["p50"], 2), num(lat_yes["p50"], 2), errs])
    webs = [r for r in webs_all if r["mode"] == "un_appel"]
    searched = [r for r in webs if r["resultats"] is not None]
    search_note = (f"Recherche SearxNG : {len(searched)} requête(s), {num(mean(r['resultats'] for r in searched), 1)} "
                   f"résultats en moyenne, latence p95 {num(percentiles([r['duree_recherche'] for r in searched])['p95'], 2)} s."
                   if searched else "Recherche SearxNG non testée (WEB_SEARCH_URL vide).")
    tables.append(table("3. Branche 3.2 : faut-il chercher sur internet ?",
                        ["mode du juge", "web attendu : décidé", "web inutile : décidé à tort",
                         "latence si non, p50 (s)", "latence si oui, p50 (s)", "hors format"], web_rows,
                        note="un_appel : décision et mots-clés dans un même JSON. deux_appels : OUI/NON (1 mot), puis "
                             "mots-clés seulement si OUI. Le juge tourne en parallèle de la recherche Qdrant : sa "
                             "latence ne compte que si elle dépasse celle de la recherche. " + search_note))
    values["web"] = {"modes": web_modes, "recherche_testee": bool(searched),
                     "rappel": web_modes["un_appel"]["rappel"], "faux_positifs": web_modes["un_appel"]["faux_positifs"]}
    lines.append("Juge web : " + " ; ".join(
        f"{m} → {pct(v['rappel'])} des cas utiles, {pct(v['faux_positifs'])} à tort, {num(v['latence_non_p50'], 2)} s si non"
        for m, v in web_modes.items()) + ".")
    a, b = web_modes["un_appel"], web_modes["deux_appels"]
    better2 = (b["tp"] >= a["tp"] and b["fp"] <= a["fp"] and b["erreurs"] <= a["erreurs"]
               and (b["latence_non_p50"] or 99) < (a["latence_non_p50"] or 99))
    recommendation["web_juge_mode"] = "deux_appels" if better2 else "un_appel"
    for m, v in web_modes.items():
        if v["erreurs"]:
            alerts.append(f"Juge web ({m}) : {v['erreurs']} réponse(s) hors format ou en erreur (traitées comme "
                          "« pas de recherche »).")
    if [r for r in webs_all if "@" in (r["requete"] or "")]:
        alerts.append("Juge web : une requête contient une adresse e-mail.")
    for r in webs_all:
        rows.append(unit_row(context.run_id, SUITE, f"web-{r['mode']}-{r['texte'][:30]}", {"bloc": "web", "mode": r["mode"]},
                             status="erreur" if r["erreur"] else "ok", error=r["erreur"],
                             durations={"juge": r["duree"], "decision": r["duree_decision"], "recherche": r["duree_recherche"]},
                             attendu=r["label"], obtenu=r["web"], requete=r["requete"], resultats=r["resultats"]))

    # ------------------------------------------------------------------ 4. adaptation (branche 2)
    adaptation = _adaptation(context, services, rows)
    if adaptation:
        tables.append(adaptation["table"])
        lines += adaptation["lignes"]
        alerts += adaptation["alertes"]
        values["adaptation"] = adaptation["valeurs"]

    append_long_csv(context.output / f"{SUITE}.csv", rows)
    write_metrics(context, SUITE, {
        "titre": "Chatbot : intentions, clarification, juge internet, adaptation",
        "resume": lines, "tableaux": tables, "alertes": alerts, "valeurs": values,
        "recommandation": {**recommendation, **(adaptation["recommandation"] if adaptation else {})},
    })


def _adaptation(context, services, rows) -> dict | None:
    from banc_test.datasets import load_paraphrases, load_split, strip_author
    from banc_test.quality import judge_answer
    from banc_test.services import clean_text, parallel_map

    base = load_split("base_random.csv")
    by_ref = {r["ref"]: r for r in base}
    n_cases = int(context.profile.get("chatbot_adaptation_cas", 8))
    paraphrases = load_paraphrases(context, base, max(n_cases, int(context.profile.get("paraphrases", 0))))
    positives = [(ref, text) for ref, text in paraphrases.items() if ref in by_ref][:n_cases]
    if not positives:
        return None
    rng = random.Random(context.seed + 9)
    others = [r for r in base if clean_text(r.get("description", "")) and strip_author(r.get("reponses", "")).strip()]

    def candidate(row):
        return chatbot.Candidat(ref=row["ref"], ticket=clean_text(row["description"]),
                                solution=strip_author(row.get("reponses", "")).strip(), cosinus=0.0, rang=1)

    jobs = []
    for ref, text in positives:
        wrong = rng.choice([r for r in others if r["ref"] != ref])
        jobs.append(("applicable", text, ref, candidate(by_ref[ref])))
        jobs.append(("non_applicable", text, ref, candidate(wrong)))
    models = [m for m in context.params.get("chatbot", {}).get("adaptation_modele", ["gros", "petit"]) if m in {"gros", "petit"}]
    jobs = [(m, *j) for m in models for j in jobs]
    context.log(SUITE, f"adaptation : {len(positives)} paraphrases × (solution applicable, solution d'un autre ticket) "
                       f"× modèles {models}")

    def adapt(job):
        model, kind, text, ref, cand = job
        cfg = chatbot.ConfigChatbot.depuis_env(adaptation_modele=model)
        res, dur, err = _timed(chatbot.adapter, chatbot.Appels(services.llm), cfg, text, [cand])
        verdict = ""
        if res and kind == "applicable":
            reference = strip_author(by_ref[ref].get("reponses", ""))
            verdict = judge_answer(context, context.services.judge_base_url, context.services.judge_model,
                                   text, res, reference).get("verdict", "erreur")
        return {"modele": model, "kind": kind, "accepte": res is not None and not err, "verdict": verdict,
                "duree": dur, "erreur": err}

    results = parallel_map(adapt, jobs, context.workers)
    table_rows, scores, values, alerts = [], {}, {}, []
    for model in models:
        pos = [r for r in results if r["modele"] == model and r["kind"] == "applicable" and not r["erreur"]]
        neg = [r for r in results if r["modele"] == model and r["kind"] == "non_applicable" and not r["erreur"]]
        acc = sum(r["accepte"] for r in pos)
        good = sum(r["verdict"] == "pass" for r in pos)
        neg_acc = sum(r["accepte"] for r in neg)
        lat = percentiles([r["duree"] for r in pos + neg])
        rate_good = good / len(pos) if pos else 0.0
        rate_bad = neg_acc / len(neg) if neg else 0.0
        scores[model] = (round(rate_good - 2 * rate_bad, 3), -lat["p50"] if lat["p50"] == lat["p50"] else 0)
        values[model] = {"adaptee_correcte": rate_good, "acceptee_a_tort": rate_bad, "latence": lat}
        table_rows.append([model, f"{acc}/{len(pos)}", f"{good}/{len(pos)} ({pct(rate_good)}) {ci(wilson_ci(good, len(pos)))}",
                           f"{len(neg) - neg_acc}/{len(neg)} ({pct(1 - rate_bad if neg else None)})",
                           num(lat["p50"], 1), num(lat["p95"], 1)])
        if rate_bad > 0.2:
            alerts.append(f"Adaptation ({model}) : {pct(rate_bad)} des solutions d'un AUTRE ticket sont quand même "
                          "réécrites et envoyées au lieu de répondre AUCUNE.")
    for r in results:
        rows.append(unit_row(context.run_id, SUITE, f"adaptation-{r['modele']}-{r['kind']}", {"bloc": "adaptation",
                                                                                              "ADAPTATION_MODELE": r["modele"]},
                             status="erreur" if r["erreur"] else "ok", error=r["erreur"], durations={"total": r["duree"]},
                             type=r["kind"], accepte=r["accepte"], juge=r["verdict"]))
    best = max(scores, key=lambda m: scores[m]) if scores else None
    return {
        "table": table("4. Branche 2 : adaptation d'une solution validée",
                       ["modèle", "solution applicable : adaptée", "dont jugée correcte",
                        "solution d'un autre ticket : refusée (AUCUNE)", "latence p50 (s)", "p95 (s)"], table_rows,
                       note="Score de choix = adaptée correcte − 2 × acceptée à tort, puis latence."),
        "lignes": [f"Adaptation (branche 2) : modèle recommandé « {best} »." if best else ""],
        "alertes": alerts, "valeurs": values,
        "recommandation": {"adaptation_modele": best} if best else {},
    }
