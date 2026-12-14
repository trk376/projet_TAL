"""03_routing : calibration, évaluation des 3 branches et choix des seuils sur des observations synthétiques."""
import math

import numpy as np

from banc_test.pipeline_exec import classify, current_config, threshold_env
from banc_test.quality import verdict_from_scores
from banc_test.suites.s02_similarity import candidates_for_k
from banc_test.suites.s03_routing import (DESACTIVE, Prepared, calibration_points, choose, fit_logistic,
                                          sigmoid)


def _obs(positive, candidates, acceptable=("A",), kind="paraphrase_llm"):
    """candidates : [(ref, cosinus, rerank)]"""
    return {"id": f"x{id(candidates)}", "type": kind, "positif": positive, "acceptables": list(acceptable),
            "candidats": [{"ref": r, "cosinus": c, "rerank": s, "rang_vecteur": i + 1,
                           "applicable": r in acceptable}
                          for i, (r, c, s) in enumerate(candidates)]}


def test_candidates_for_k_uses_best_rerank_among_k():
    cands = [{"ref": "X", "rerank": 1.0, "rang_vecteur": 1}, {"ref": "A", "rerank": 5.0, "rang_vecteur": 2}]
    assert candidates_for_k(cands, 1)["ref"] == "X"
    assert candidates_for_k(cands, 3)["ref"] == "A"
    assert candidates_for_k([], 3) is None


def test_fit_logistic_recovers_separation():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(6, 1.5, 200), rng.normal(-2, 1.5, 200)])
    y = np.concatenate([np.ones(200), np.zeros(200)])
    a, b = fit_logistic(x, y)
    assert a > 0
    assert sigmoid(a * 6 + b) > 0.9 and sigmoid(a * -2 + b) < 0.1
    assert fit_logistic(x, np.ones_like(x)) is None  # une seule classe


def test_calibration_points_uses_labels_and_out_of_domain():
    obs = [_obs(True, [("A", 0.9, 5.0), ("B", 0.8, 1.0)]),
           _obs(False, [("Z", 0.3, -3.0)], (), kind="hors_domaine")]
    obs[0]["candidats"][1]["applicable"] = None   # étiquette inconnue : ignorée
    x, y = calibration_points(obs)
    assert list(x) == [5.0, -3.0] and list(y) == [1.0, 0.0]


def test_prepared_routes_three_branches():
    obs = [_obs(True, [("A", 0.97, 10.0)], kind="doublon_exact"),   # très sûr -> direct
           _obs(True, [("A", 0.80, 2.0)]),                           # moyen -> adaptation
           _obs(False, [("Z", 0.60, -4.0)], (), kind="hors_domaine")]  # faible -> génération
    prep = Prepared(obs, "rerank_toujours", 3, -1.0, 1.0, 0.0)
    direct, adapt = prep.routes(0.99, 0.9, 0.8)
    assert list(direct) == [True, False, False]
    assert list(adapt) == [False, True, False]
    m = prep.evaluate(0.99, 0.9, 0.8)
    assert m["directs_corrects"] == 1 and m["adaptations_correctes"] == 1
    assert m["couverture"] == 1.0 and m["fausse_reutilisation"] == 0.0
    assert list(prep.good_route(0.99, 0.9, 0.8)) == [True, True, True]
    # garde-fou cosinus de la branche 1 : le doublon passe en adaptation si on exige cos ≥ 0.98
    direct, adapt = prep.routes(0.99, 0.98, 0.8)
    assert list(direct) == [False, False, False] and adapt[0]


def test_gate_strategies():
    obs = [_obs(True, [("A", 0.70, 8.0)])]
    gated = Prepared(obs, "cosinus_puis_rerank", 3, 0.80, 1.0, 0.0)
    assert not gated.rerank_called[0] and gated.s[0] == -math.inf      # porte fermée : génération
    always = Prepared(obs, "rerank_toujours", 3, 0.30, 1.0, 0.0)
    assert always.rerank_called[0] and always.s[0] > 0.99
    cos_only = Prepared(obs, "cosinus_seul", 3, 0.0, 1.0, 0.0)
    assert not cos_only.rerank_called[0] and cos_only.s[0] == 0.70


def test_choose_respects_direct_constraints():
    obs = [_obs(True, [("A", 0.95, 9.0)]) for _ in range(10)]
    obs += [_obs(True, [("B", 0.85, 3.0)], ("B",)) for _ in range(5)]
    obs += [_obs(False, [("Z", 0.85, 2.5)], ()) for _ in range(10)]
    prep = Prepared(obs, "rerank_toujours", 3, -1.0, 1.0, 0.0)
    grid = sorted({float(x) for x in prep.s}) + [DESACTIVE]
    obj = {"direct_precision": 0.97, "direct_fausse": 0.01, "precision": 0.85, "fausse": 0.05}
    best, feasible = choose(prep, grid, [0.0, 0.9], grid, obj)
    assert feasible
    assert best["fausse_reutilisation"] == 0.0
    assert best["couverture"] == 1.0
    assert best["directs"] >= 10            # la branche 1 (la plus rapide) est maximisée sous contrainte
    assert best["precision_directe"] == 1.0


def test_threshold_env_and_current_config(monkeypatch):
    monkeypatch.setenv("SEUIL_DIRECT", "0.9")
    monkeypatch.setenv("GENERATION_STRATEGIE", "best_of_n")
    cfg = current_config()
    assert cfg["seuil_direct"] == 0.9 and cfg["generation_strategie"] == "best_of_n"
    env = threshold_env({"strategie_routage": "cosinus_seul", "seuil_adaptation": 0.6, "k": 5, "max_iter": 2,
                         "temperature": 0.3, "inconnu": 1, "seuil_haut": None})
    assert env == {"ROUTAGE_STRATEGIE": "cosinus_seul", "SEUIL_ADAPTATION": "0.6", "VECTOR_CANDIDATES": "5",
                   "LLM_MAX_ITER": "2", "LLM_TEMPERATURE": "0.3"}


def test_classify_uses_last_tour():
    assert classify("bloque", "pretraitement", "x", []) == "bloque"
    assert classify("echec_non_rejouable", "erreur", "boom", []) == "erreur"
    assert classify("traite", "1_direct", "", [{"branche": "clarification"}, {"branche": "1_direct"}]) == "1_direct"
    assert classify("en_cours", "", "", []) == "erreur"


def test_verdict_from_scores():
    from banc_test.quality import DIMENSIONS
    good = {"exactitude": 5, "pertinence": 4, "actionnabilite": 4, "completude": 4, "securite": 5,
            "accord_reference": 3}
    good = {d: good.get(d, 4) for d in DIMENSIONS}
    assert verdict_from_scores(good) == "pass"
    assert verdict_from_scores({**good, "accord_reference": 1}) == "fail"
    first = [d for d in DIMENSIONS if d != "accord_reference"][0]
    assert verdict_from_scores({**good, first: 3}) == "fail"


def test_filtre_adaptation_reduit_les_fausses_reutilisations(monkeypatch):
    import numpy as np

    from banc_test.suites import s03_routing as s03

    direct = np.array([False, False, False, False])
    adapt = np.array([True, True, True, True])
    pos = np.array([True, True, False, False])
    ok = np.array([True, True, False, False])
    rer = np.zeros(4, dtype=bool)
    monkeypatch.setattr(s03, "ADAPTATION", {"acceptation": 1.0, "refus": 0.0})
    brut = s03._stats(direct, adapt, pos, ok, ok, rer, {})
    monkeypatch.setattr(s03, "ADAPTATION", {"acceptation": 0.5, "refus": 1.0})
    filtre = s03._stats(direct, adapt, pos, ok, ok, rer, {})
    assert brut["fausse_reutilisation"] == 1.0 and filtre["fausse_reutilisation"] == 0.0
    assert filtre["precision"] == 1.0 and filtre["couverture"] == 0.5
