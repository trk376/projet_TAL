"""Rapport assemblé depuis metriques/*.json, commandes compare et annotation-score."""
import csv
import json

import pytest

import banc_test.__main__ as cli
from banc_test import report


def _fake_run(root, run_id, cos=0.6):
    out = root / run_id
    (out / "metriques").mkdir(parents=True)
    (out / "metriques" / "03_routing.json").write_text(json.dumps({
        "titre": "Routage", "resume": ["ok"], "alertes": ["seuil trop bas"],
        "tableaux": [{"titre": "T", "colonnes": ["a", "b"], "lignes": [[1, "x|y"]]}],
        "valeurs": {"oof": {"precision": 0.9}},
        "recommandation": {"strategie_routage": "cosinus_puis_rerank", "k": 3, "seuil_haut": cos,
                           "seuil_direct": 0.97, "seuil_adaptation": 0.5, "calib_a": 0.8, "calib_b": -2.0,
                           "contraintes_satisfaites": True}}))
    (out / "metriques" / "04_generation.json").write_text(json.dumps({
        "titre": "Génération", "recommandation": {"generation_strategie": "boucle", "temperature": 0.3,
                                                   "max_iter": 2}}))
    (out / "metriques" / "09_chatbot.json").write_text(json.dumps({
        "titre": "Chatbot", "recommandation": {"adaptation_modele": "petit"}}))
    return out


def test_make_report_writes_env_and_html(tmp_path):
    out = _fake_run(tmp_path, "r1")
    report.make_report("r1", out, tmp_path, {"simulate": True,
                                              "suites": ["03_routing", "04_generation", "09_chatbot"]})
    env = (out / "parametres_recommandes.env").read_text()
    for line in ("ROUTAGE_STRATEGIE=cosinus_puis_rerank", "SEUIL_HAUT=0.6", "VECTOR_CANDIDATES=3",
                 "SEUIL_DIRECT=0.97", "SEUIL_ADAPTATION=0.5", "RERANK_CALIB_A=0.8", "RERANK_CALIB_B=-2.0",
                 "GENERATION_STRATEGIE=boucle", "LLM_TEMPERATURE=0.3", "LLM_MAX_ITER=2", "ADAPTATION_MODELE=petit"):
        assert line in env
    assert "_contraintes" not in env
    md = (out / "rapport.md").read_text()
    assert "SIMULATION" in md and "seuil trop bas" in md
    html = (out / "rapport.html").read_text()
    assert "<table>" in html and "x|y" in html
    rows = list(csv.DictReader((out / "summary.csv").open()))
    assert {r["suite"] for r in rows} == {"03_routing", "04_generation", "09_chatbot"}


def test_compare(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RESULTATS", tmp_path)
    _fake_run(tmp_path, "a", 0.6)
    _fake_run(tmp_path, "b", 0.7)
    assert cli.main(["compare", "a", "b"]) == 0
    rows = {r["valeur"]: r for r in csv.DictReader((tmp_path / "compare-a-b.csv").open())}
    assert float(rows["03_routing.recommandation.seuil_haut"]["difference"]) == pytest.approx(0.1)


def test_annotation_score(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTATS", tmp_path)
    out = tmp_path / "r"
    out.mkdir()
    rows = [("REP001", "bon", "pass"), ("REP002", "mauvais", "fail"), ("REP003", "mauvais", "pass"),
            ("REP004", "", "pass")]
    with (out / "a_annoter_generation.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=["reponse_id", "bon_mauvais"])
        w.writeheader()
        w.writerows({"reponse_id": r, "bon_mauvais": h} for r, h, _ in rows)
    (out / "a_annoter_generation_cle.json").write_text(json.dumps(
        {r: {"juge1": j, "juge2": "fail"} for r, _, j in rows}))
    assert cli.main(["annotation-score", "r"]) == 0
    result = json.loads((out / "accord_humain_juges.json").read_text())
    assert result["n_annotations"] == 3
    assert result["juge1"]["faux_pass"] == 1
    assert result["juge1"]["accord"] == pytest.approx(2 / 3)
