"""Jugement par Claude Code : préparation des lots, lecture des notes ; classement des tours."""
import json

from banc_test import juge_claude
from banc_test.pipeline_exec import PipelineRun, classify, route_du_tour


def _reponses(tmp_path, n=12):
    with (tmp_path / "04_reponses.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(n):
            handle.write(json.dumps({
                "ticket_ref": f"TKT-{i:03d}", "ticket": f"Demande {i}", "reference": f"Référence {i}",
                "reponse": f"Réponse {i}", "juge1": "pass" if i % 2 else "fail", "juge2": "pass",
                "configs": [{"config": "simple", "temperature": 0.3, "rep": 0, "publiee": True}]},
                ensure_ascii=False) + "\n")


def test_preparer_puis_noter(tmp_path):
    _reponses(tmp_path)
    dossier = juge_claude.preparer(tmp_path, "RUN", n=10, taille_lot=4)
    cle = json.loads((dossier / "cle.json").read_text(encoding="utf-8"))
    assert len(cle) == 12                                   # 10 réponses + 2 témoins
    lots = sorted((dossier / "lots").glob("lot_*.txt"))
    assert len(lots) == 3
    texte = lots[0].read_text(encoding="utf-8")
    assert "C001" in texte and "pass" not in texte          # ni verdicts ni stratégie montrés à Claude
    assert "__RUN_ID__" not in (dossier / "lancer.sh").read_text(encoding="utf-8")

    # Claude met 5 partout sauf aux témoins ; un lot avec du bruit autour des lignes JSON
    (dossier / "notes").mkdir()
    for k, lot in enumerate(lots, start=1):
        ids = sorted(e for e in cle if e in lot.read_text(encoding="utf-8"))
        lignes = ["Voici les notes :"]
        for e in ids:
            note = 1 if cle[e]["temoin"] else 5
            lignes.append(json.dumps({"id": e, "scores": {d: note for d in juge_claude.DIMENSIONS},
                                      "problemes": []}))
        (dossier / "notes" / f"lot_{k:02d}.jsonl").write_text("\n".join(lignes), encoding="utf-8")
    assert juge_claude.noter(tmp_path) == 0
    res = json.loads((dossier / "resultat.json").read_text(encoding="utf-8"))
    assert res["notes"] == 12 and not res["manquantes"]
    assert res["temoins_rejetes"] == res["temoins"] == 2
    assert res["taux_pass_claude"] == 1.0
    fails_juge1 = sum(c["juge1"] == "fail" for c in cle.values() if not c["temoin"])
    assert res["accord_juge1"]["n"] == 10 and res["accord_juge1"]["claude_pass_autre_fail"] == fails_juge1
    assert res["par_config"]["simple"]["n"] == 10


def test_escalade_apres_generation_non_fiable_comptee_comme_escalade():
    tour = {"action": "escalader", "branche": "3_generation", "details": {"generation": {"strategie": "boucle"}}}
    assert route_du_tour(tour) == "escalade"
    assert classify("traite", "3_generation", "", [tour]) == "escalade"
    run = PipelineRun(exit_code=0, duration=1.0, decision="escalade", tours=[{**tour, "tour": 1}])
    assert run.branche_tentee == "3_generation"


def test_panne_de_service_detectee():
    steps = [{"etape": "recherche_fallback", "duree_s": 0.0, "statut": "fallback",
              "raison": "recherche_fallback: ConnectionError"},
             {"etape": "avertissement", "duree_s": 0.0, "statut": "fallback", "raison": "triage: ReadTimeout"}]
    run = PipelineRun(exit_code=0, duration=1.0, decision="escalade", steps=steps)
    assert run.service_ko and len(run.pannes) == 2
    triage_seul = PipelineRun(exit_code=0, duration=1.0, decision="3_generation", steps=steps[1:])
    assert not triage_seul.service_ko


def test_note_avec_deux_points_apres_id(tmp_path):
    from banc_test.juge_claude import _lire_notes
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "lot_01.jsonl").write_text(
        '{"id":"C019":"scores":{"pertinence":3,"exactitude":3,"completude":2,"faisabilite":2,"clarte":3,"accord_reference":2},"problemes":[]}\n',
        encoding="utf-8")
    assert _lire_notes(tmp_path)["C019"]["scores"]["clarte"] == 3
