"""chatbot.py et recherche_web.py avec des services factices (aucun réseau)."""
import json
from types import SimpleNamespace

import bench_boucle
import pytest

import chatbot
import recherche_web


# --------------------------------------------------------------------------- #
# Doublures
# --------------------------------------------------------------------------- #
class FakeLLM:
    """Répond selon le prompt système ; `verifs` = suite de verdicts de vérification."""

    def __init__(self, verifs=(True,), web=False, adaptation="Solution adaptée.", selection=(1, True),
                 generation_error=False, intention="precision"):
        self.verifs = list(verifs)
        self.web, self.adaptation, self.selection = web, adaptation, selection
        self.generation_error, self.intention = generation_error, intention
        self.calls = []

    def __call__(self, system, user, *, role="gros", temperature=0.7, max_tokens=800, timeout=None):
        self.calls.append(system)
        usage = {"prompt_tokens": 10, "completion_tokens": 5}
        if system == bench_boucle.SYSTEM_GENERATION:
            if self.generation_error:
                raise RuntimeError("LLM indisponible")
            return f"Réponse générée n°{len(self.calls)}", usage, 0.01
        if system == bench_boucle.SYSTEM_CREATION_VERIFS:
            return json.dumps({"points": ["a", "b"]}), usage, 0.01
        if system == bench_boucle.SYSTEM_VERIFICATION:
            ok = self.verifs.pop(0) if self.verifs else True
            return json.dumps({"ok": [ok, ok]}), usage, 0.01
        if system == bench_boucle.SYSTEM_CORRECTION:
            return "Réponse corrigée", usage, 0.01
        if system == chatbot.SYSTEM_SELECTION:
            return json.dumps({"meilleure": self.selection[0], "acceptable": self.selection[1]}), usage, 0.01
        if system == chatbot.SYSTEM_INTENTION:
            return self.intention, usage, 0.01
        if system == chatbot.SYSTEM_ADAPTATION:
            return self.adaptation, usage, 0.01
        if system == recherche_web.SYSTEM_JUGE_WEB:
            return json.dumps({"web": self.web, "requete": "teams 0xc0000005" if self.web else ""}), usage, 0.01
        if system == recherche_web.SYSTEM_JUGE_WEB_OUINON:
            return ("OUI" if self.web else "NON"), usage, 0.01
        if system == recherche_web.SYSTEM_REQUETE_WEB:
            return "teams <PERSONNE> 0xc0000005 a.b@univ.fr", usage, 0.01
        raise AssertionError(f"prompt inattendu : {system[:60]}")


def _point(ref, cos, solution="Redémarrez le service."):
    return SimpleNamespace(id=ref, score=cos, payload={"ticket_id": ref, "ticket": f"ticket {ref}",
                                                       "solution": solution})


def _services(llm, points=(), rerank=None, vague=False, web=None):
    def pretraiter(texte):
        floue = vague and len(texte.split()) < 4
        return {"bloque": "UNION SELECT" in texte, "texte_final": texte.strip(), "niveau_securite": "ok",
                "questions": ["Quel logiciel est concerné ?"] if floue else [], "reformulation_utilisee": False}
    pts = list(points)
    return chatbot.ServicesIA(
        pretraiter=pretraiter, llm=llm, embed=lambda t: [0.0],
        chercher=lambda v, k: pts[:k],
        reranker=(lambda t, ps: [(p, rerank[p.id]) for p in ps]) if rerank else None, web=web)


def _cfg(**kw):
    base = dict(strategie_routage="rerank_toujours", k=3, cos_plancher=0.3, seuil_direct=0.95,
                seuil_direct_cos=0.9, seuil_adaptation=0.6, calib_a=1.0, calib_b=0.0, generation_strategie="boucle",
                max_iter=3, budget_s=30, web_actif=True, clarification_max=1, max_tentatives=2,
                non_converge="escalader")
    base.update(kw)
    return chatbot.ConfigChatbot(**base)


def _cand(ref, cos, proba, solution="sol"):
    return chatbot.Candidat(ref=ref, ticket="t", solution=solution, cosinus=cos, rang=1, rerank=0.0, proba=proba)


# --------------------------------------------------------------------------- #
# Routage
# --------------------------------------------------------------------------- #
def test_proba_calibration():
    cfg = _cfg(calib_a=0.5, calib_b=-1.0)
    assert cfg.proba(2.0) == pytest.approx(0.5)
    assert cfg.proba(None) is None
    assert _cfg(rerank_sortie="proba").proba(1.7) == 1.0


def test_decider_three_branches_and_exclusion():
    cfg = _cfg()
    assert chatbot.decider(cfg, [_cand("A", 0.95, 0.99)], True).branche == chatbot.BRANCHE_DIRECT
    # proba haute mais cosinus sous le garde-fou de la branche 1 -> adaptation
    assert chatbot.decider(cfg, [_cand("A", 0.85, 0.99)], True).branche == chatbot.BRANCHE_ADAPTATION
    r = chatbot.decider(cfg, [_cand("A", 0.8, 0.7), _cand("B", 0.8, 0.65), _cand("C", 0.8, 0.2)], True)
    assert r.branche == chatbot.BRANCHE_ADAPTATION and [s.ref for s in r.sources] == ["A", "B"]
    assert chatbot.decider(cfg, [_cand("A", 0.8, 0.3)], True).branche == chatbot.BRANCHE_GENERATION
    assert chatbot.decider(cfg, [_cand("A", 0.95, 0.99)], False).branche == chatbot.BRANCHE_GENERATION
    # après un échec, la solution déjà proposée est exclue
    assert chatbot.decider(cfg, [_cand("A", 0.95, 0.99)], True, {"A"}).branche == chatbot.BRANCHE_GENERATION
    # cosinus seul : la décision porte sur le cosinus
    assert chatbot.decider(_cfg(strategie_routage="cosinus_seul"), [_cand("A", 0.96, None)],
                           False).branche == chatbot.BRANCHE_DIRECT


def test_rechercher_gate():
    services = _services(FakeLLM(), [_point("A", 0.5)], rerank={"A": 9.0})
    cands, called = chatbot.rechercher(services, _cfg(strategie_routage="cosinus_puis_rerank", seuil_haut=0.8), "x", {})
    assert not called and cands[0].rerank is None
    cands, called = chatbot.rechercher(services, _cfg(), "x", {})
    assert called and cands[0].proba > 0.99


# --------------------------------------------------------------------------- #
# Génération
# --------------------------------------------------------------------------- #
def test_boucle_corrects_then_validates_and_trace_is_compatible():
    llm = FakeLLM(verifs=[False, True])
    trace = []
    gen = chatbot.generer_boucle(chatbot.Appels(llm), _cfg(), "pb", trace=trace)
    assert gen.confiance and gen.reponse == "Réponse corrigée" and gen.details["nb_verifications"] == 2
    assert bench_boucle.deriver_resultat_trace(trace, 1)[1] is False
    assert bench_boucle.deriver_resultat_trace(trace, 2) == ("Réponse corrigée", True, 2)
    assert chatbot.duree_trace(trace, 2) >= chatbot.duree_trace(trace, 1)


def test_boucle_not_confident_when_never_validated():
    gen = chatbot.generer_boucle(chatbot.Appels(FakeLLM(verifs=[False] * 5)), _cfg(max_iter=2), "pb")
    assert not gen.confiance and gen.details["nb_verifications"] == 2


def test_best_of_n_uses_selector():
    llm = FakeLLM(selection=(2, True))
    gen = chatbot.generer_best_of_n(chatbot.Appels(llm), _cfg(), "pb", n=3, echantillons=["r1", "r2", "r3"])
    assert gen.reponse == "r2" and gen.confiance
    gen = chatbot.generer_best_of_n(chatbot.Appels(FakeLLM(selection=(1, False))), _cfg(), "pb", n=2,
                                    echantillons=["r1", "r2"])
    assert not gen.confiance


# --------------------------------------------------------------------------- #
# Intentions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("message,attendu", [
    ("Merci, ça marche !", "resolu"), ("C'est bon, problème résolu.", "resolu"),
    ("Toujours la même erreur.", "echec"), ("ça ne marche pas", "echec"),
    ("Je veux parler à un technicien.", "technicien"), ("Pouvez-vous m'appeler ?", "technicien"),
    ("Merci, je teste demain", None), ("je n'arrive pas à passer un appel Teams", None),
    ("ça marche plus", None), ("C'est sur Windows 11.", None),
])
def test_intention_rapide(message, attendu):
    assert chatbot.intention_rapide(message) == attendu


def test_classer_intention_falls_back_to_llm():
    appels = chatbot.Appels(FakeLLM(intention="autre"))
    assert chatbot.classer_intention(appels, "Je suis en réunion.") == ("autre", "llm")
    assert chatbot.classer_intention(appels, "Merci, ça marche !") == ("resolu", "regles")


# --------------------------------------------------------------------------- #
# Conversation
# --------------------------------------------------------------------------- #
def test_conversation_clarify_answer_close():
    llm = FakeLLM()
    assistant = chatbot.Assistant(_services(llm, [_point("A", 0.97)], rerank={"A": 9.0}, vague=True), _cfg())
    tour, etat = assistant.premier_message("ça marche pas")
    assert tour.branche == chatbot.BRANCHE_CLARIFICATION and "préciser" in tour.texte_public
    etat = chatbot.EtatConversation.from_json(etat.to_json())       # persistance entre deux exécutions
    tour, etat = assistant.message_suivant(etat, "Outlook refuse d'envoyer mes mails, erreur 0x800CCC0E")
    assert tour.branche == chatbot.BRANCHE_DIRECT and tour.texte_public.startswith("Redémarrez le service.")
    assert not tour.a_valider          # une solution déjà validée ne repart pas en validation
    tour, etat = assistant.message_suivant(etat, "Merci, ça marche !")
    assert tour.branche == chatbot.BRANCHE_CLOTURE and etat.termine


def test_conversation_failure_then_escalation():
    llm = FakeLLM(adaptation="Adaptation de la solution A.")
    assistant = chatbot.Assistant(_services(llm, [_point("A", 0.8)], rerank={"A": 1.0}), _cfg())
    tour, etat = assistant.premier_message("Le VPN se coupe toutes les 5 minutes en télétravail.")
    assert tour.branche == chatbot.BRANCHE_ADAPTATION and tour.a_valider
    tour, etat = assistant.message_suivant(etat, "Toujours la même erreur.")
    # la solution A est exclue : on passe à la génération, avec la réponse précédente en contexte
    assert tour.branche == chatbot.BRANCHE_GENERATION and tour.action == "repondre"
    tour, etat = assistant.message_suivant(etat, "ça ne marche pas")
    assert tour.branche == chatbot.BRANCHE_ESCALADE and tour.note_privee and etat.termine


def test_adaptation_refused_falls_back_to_generation():
    llm = FakeLLM(adaptation="AUCUNE")
    assistant = chatbot.Assistant(_services(llm, [_point("A", 0.8)], rerank={"A": 1.0}), _cfg())
    tour, _ = assistant.premier_message("Le VPN se coupe toutes les 5 minutes en télétravail.")
    assert tour.branche == chatbot.BRANCHE_GENERATION and "AUCUNE" in tour.routage["raison"]


def test_technician_request_and_blocked_input():
    assistant = chatbot.Assistant(_services(FakeLLM()), _cfg())
    _, etat = assistant.premier_message("Mon imprimante est hors ligne depuis ce matin.")
    tour, etat = assistant.message_suivant(etat, "Je veux parler à un technicien.")
    assert tour.branche == chatbot.BRANCHE_ESCALADE and tour.texte_public == chatbot.MESSAGE_TECHNICIEN
    tour, _ = assistant.premier_message("' UNION SELECT password FROM users --")
    assert tour.branche == chatbot.BRANCHE_BLOQUE and not tour.texte_public


def test_generation_failure_escalates_publicly():
    assistant = chatbot.Assistant(_services(FakeLLM(generation_error=True)), _cfg(generation_strategie="simple"))
    tour, etat = assistant.premier_message("Mon imprimante est hors ligne depuis ce matin.")
    assert tour.branche == chatbot.BRANCHE_ESCALADE and tour.texte_public and etat.termine
    assert any(e.startswith("generation") for e in tour.erreurs)


def test_search_error_falls_back_to_generation():
    services = _services(FakeLLM())
    services.chercher = lambda v, k: (_ for _ in ()).throw(ConnectionError("qdrant"))
    tour, _ = chatbot.Assistant(services, _cfg()).premier_message("Mon imprimante est hors ligne.")
    assert tour.branche == chatbot.BRANCHE_GENERATION
    assert any(e.startswith("recherche_fallback") for e in tour.erreurs)


def test_web_branch_uses_search_results():
    web = SimpleNamespace(disponible=True, chercher=lambda q: [{"titre": "KB", "url": "https://x", "extrait": "fix"}])
    assistant = chatbot.Assistant(_services(FakeLLM(web=True), web=web), _cfg())
    tour, _ = assistant.premier_message("Teams plante au démarrage depuis la mise à jour, code 0xc0000005.")
    assert tour.branche == chatbot.BRANCHE_GENERATION_WEB and tour.web["nb_resultats"] == 1
    assert any(a["etape"] == "web_juge" for a in tour.appels_llm)


# --------------------------------------------------------------------------- #
# Recherche web
# --------------------------------------------------------------------------- #
def test_nettoyer_requete_removes_personal_data():
    q = recherche_web.nettoyer_requete("Outlook <PERSONNE> jean@univ.fr 10.0.0.12 https://intranet/x erreur 0x800CCC0E")
    assert "@" not in q and "10.0.0.12" not in q and "PERSONNE" not in q and "intranet" not in q
    assert "0x800CCC0E" in q and q.startswith("Outlook")
    assert len(recherche_web.nettoyer_requete("mot " * 100, 30)) <= 30


def test_juger_besoin_web_errors_mean_no_search():
    def broken(*a, **k):
        raise TimeoutError
    assert recherche_web.juger_besoin_web(broken, "x")["web"] is False
    assert recherche_web.juger_besoin_web(lambda *a, **k: ("pas du json", {}, 0.0), "x")["web"] is False



# --------------------------------------------------------------------------- #
# Prétraitement rapide, recherche sur le texte non reformulé, stratégie guidée, juge web
# --------------------------------------------------------------------------- #
class FakeWeb:
    disponible = True

    def __init__(self):
        self.requetes = []

    def chercher(self, requete):
        self.requetes.append(requete)
        return [{"titre": "t", "url": "https://x", "extrait": "e"}]


def _services_rapides(llm, tri, points=(), web=None, recherche=None):
    pts = list(points)
    embeds = recherche if recherche is not None else []

    def embed(texte):
        embeds.append(texte)
        return [0.0]

    return chatbot.ServicesIA(
        pretraiter=lambda t: (_ for _ in ()).throw(AssertionError("prétraitement complet appelé")),
        pretraiter_rapide=lambda t: {"bloque": False, "texte_final": t.strip(), "texte_anonymise": t.strip(),
                                     "niveau_securite": "ok"},
        trier=lambda t: dict(tri),
        llm=llm, embed=embed, chercher=lambda v, k: pts[:k], web=web)


def test_rapide_triage_flou_donne_une_clarification():
    services = _services_rapides(FakeLLM(), {"clair": False, "questions": ["Quel logiciel ?"], "reformulation": ""})
    tour, etat = chatbot.Assistant(services, _cfg(pretraitement_mode="rapide")).premier_message("ça bug")
    assert tour.branche == chatbot.BRANCHE_CLARIFICATION and etat.nb_clarifications == 1


def test_rapide_recherche_sur_texte_original_et_generation_sur_reformulation():
    recherche = []
    llm = FakeLLM()
    services = _services_rapides(llm, {"clair": False, "questions": [], "reformulation": "Outlook ne démarre plus."},
                                 recherche=recherche)
    tour, etat = chatbot.Assistant(services, _cfg(pretraitement_mode="rapide")).premier_message("outlook marche plus")
    assert recherche == ["outlook marche plus"]               # même texte que la mémoire
    assert etat.probleme == "Outlook ne démarre plus." and tour.probleme == "outlook marche plus"


def test_complet_recherche_sur_texte_anonymise_non_reformule():
    recherche = []
    services = chatbot.ServicesIA(
        pretraiter=lambda t: {"bloque": False, "texte_final": "Reformulé.", "texte_anonymise": "original",
                              "clair": False, "questions": [], "reformulation_utilisee": True},
        llm=FakeLLM(), embed=lambda t: recherche.append(t) or [0.0], chercher=lambda v, k: [])
    chatbot.Assistant(services, _cfg()).premier_message("original")
    assert recherche == ["original"]


def test_questions_si_floue_meme_avec_reformulation():
    assert chatbot.questions_si_floue({"clair": False, "questions": ["q"], "reformulation_utilisee": True}) == ["q"]
    assert chatbot.questions_si_floue({"clair": True, "questions": ["q"]}) is None
    assert chatbot.questions_si_floue({"questions": ["q"], "reformulation_utilisee": True}) is None  # ancien format


def test_requete_web_reduite_a_des_mots_cles_nettoyes():
    web = FakeWeb()
    services = _services_rapides(FakeLLM(web=True), {"clair": True, "questions": [], "reformulation": ""}, web=web)
    chatbot.Assistant(services, _cfg(pretraitement_mode="rapide", web_juge_mode="deux_appels")).premier_message(
        "Teams plante, erreur 0xc0000005 chez <PERSONNE>")
    assert web.requetes == ["teams 0xc0000005"]                  # masques et e-mail retirés


def test_lire_intention_mot_ou_ancien_json():
    assert chatbot.lire_intention("echec") == "echec"
    assert chatbot.lire_intention(" Résolu.") == "resolu"
    assert chatbot.lire_intention('{"intention": "technicien"}') == "technicien"
    assert chatbot.lire_intention("peut-être") is None


def test_triage_court_un_mot_puis_questions(monkeypatch):
    import pretraitement

    reponses = []

    def fake_call(messages, max_tokens=800, json_mode=True):
        reponses.append(max_tokens)
        if messages[0]["content"] == pretraitement.SYSTEM_TRIAGE:
            return "OUI" if "Outlook" in messages[-1]["content"] else "NON."
        return "1. Quel logiciel ?\n- Quel message d'erreur ?"

    monkeypatch.setattr(pretraitement, "call_llm", fake_call)
    assert pretraitement.trier("Outlook plante, erreur 0x1")["clair"] is True and reponses == [3]
    tri = pretraitement.trier("ça bug")
    assert tri["clair"] is False and tri["questions"] == ["Quel logiciel ?", "Quel message d'erreur ?"]


def test_juge_web_deux_appels_ne_demande_les_mots_cles_que_si_oui():
    llm = FakeLLM(web=False)
    res = recherche_web.juger_besoin_web(llm, "mot de passe oublié", "deux_appels")
    assert res["web"] is False and llm.calls == [recherche_web.SYSTEM_JUGE_WEB_OUINON]
    llm = FakeLLM(web=True)
    res = recherche_web.juger_besoin_web(llm, "Teams 0xc0000005", "deux_appels")
    assert res["web"] and len(llm.calls) == 2


def test_generation_guidee_points_dans_le_prompt_et_filtre():
    vus = []

    def llm(system, user, **kw):
        vus.append((system, user))
        return FakeLLM(verifs=(False,))(system, user, **kw)

    gen = chatbot.generer_guidee(chatbot.Appels(llm), _cfg(generation_strategie="guidee"), "problème")
    gen_user = next(u for sy, u in vus if sy == bench_boucle.SYSTEM_GENERATION)
    assert "Points essentiels" in gen_user and "- a" in gen_user
    assert gen.confiance is False                                    # vérification échouée -> non fiable
    gen = chatbot.generer_guidee(chatbot.Appels(FakeLLM(verifs=(False,))), _cfg(guidee_verification=False), "p")
    assert gen.confiance is True and "nb_verifications" not in gen.details


def test_reponse_incertaine_devient_une_question():
    services = _services(FakeLLM(verifs=(False, False, False)))
    tour, etat = chatbot.Assistant(services, _cfg(incertain="clarifier", max_iter=1)).premier_message(
        "Outlook affiche une erreur au démarrage depuis ce matin")
    assert tour.branche == chatbot.BRANCHE_CLARIFICATION and "Brouillon" in tour.note_privee


def test_rapide_pas_de_clarification_si_la_memoire_a_la_reponse():
    services = _services_rapides(FakeLLM(), {"clair": False, "questions": ["Quel logiciel ?"], "reformulation": ""},
                                 points=[_point("A", 0.97)])
    services.reranker = lambda t, ps: [(p, 9.0) for p in ps]
    tour, etat = chatbot.Assistant(services, _cfg(pretraitement_mode="rapide")).premier_message("vpn ne marche plus")
    assert tour.branche == chatbot.BRANCHE_DIRECT and etat.nb_clarifications == 0


def test_reponse_non_fiable_etiquetee_escalade_avec_branche_tentee():
    services = _services(FakeLLM(verifs=[False] * 5))
    tour, _ = chatbot.Assistant(services, _cfg(max_iter=2)).premier_message(
        "Outlook affiche une erreur au démarrage depuis ce matin")
    assert tour.action == "escalader" and tour.branche == chatbot.BRANCHE_ESCALADE
    assert tour.generation["branche_tentee"] == chatbot.BRANCHE_GENERATION


def test_boucle_ne_corrige_pas_sans_budget_pour_une_correction():
    import time

    class Lent(FakeLLM):
        def __call__(self, system, user, **kw):
            if system == bench_boucle.SYSTEM_GENERATION:
                time.sleep(0.3)
            return super().__call__(system, user, **kw)

    llm = Lent(verifs=[False] * 5)
    gen = chatbot.generer_boucle(chatbot.Appels(llm), _cfg(max_iter=3), "pb",
                                 deadline=time.perf_counter() + 0.8)   # reste < durée génération + 1 s
    assert gen.details["budget_epuise"] and bench_boucle.SYSTEM_CORRECTION not in llm.calls


@pytest.mark.parametrize("texte,vide", [("ça marche pas", True), ("Bonjour, ça ne fonctionne plus depuis ce matin", True),
                                        ("Outlook plante", False), ("imprimante bloquée", False)])
def test_demande_sans_contenu(texte, vide):
    assert chatbot.demande_sans_contenu(texte) is vide


def test_complet_pas_de_question_si_la_memoire_reconnait_la_demande():
    services = chatbot.ServicesIA(
        pretraiter=lambda t: {"bloque": False, "texte_final": t, "texte_anonymise": t, "niveau_securite": "ok",
                              "clair": False, "questions": ["Quel logiciel ?"]},
        llm=FakeLLM(), embed=lambda t: [0.0], chercher=lambda v, k: [_point("A", 0.97)][:k],
        reranker=lambda t, ps: [(p, 9.0) for p in ps])
    tour, _ = chatbot.Assistant(services, _cfg()).premier_message("Outlook refuse d'envoyer mes mails, erreur 0x800CCC0E")
    assert tour.branche == chatbot.BRANCHE_DIRECT


def test_demande_vide_clarifiee_meme_si_le_triage_la_juge_claire():
    services = _services_rapides(FakeLLM(), {"clair": True, "questions": [], "reformulation": ""})
    tour, _ = chatbot.Assistant(services, _cfg(pretraitement_mode="rapide")).premier_message("ça marche pas")
    assert tour.branche == chatbot.BRANCHE_CLARIFICATION

