"""Intégration hors ligne : le runner exécute de vraies suites contre les doublures.

Lent (quelques dizaines de secondes) ; nécessite un Qdrant local pour 07_chaos, sinon
seule la partie sans Qdrant est exécutée.
"""
import json
import os

import pytest
import requests

from banc_test import runner


def _qdrant_up() -> bool:
    try:
        return requests.get(os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/") + "/collections",
                            timeout=2).ok
    except Exception:
        return False


@pytest.mark.slow
def test_simulation_preprocess_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTATS", tmp_path)
    suites = ["00_env", "01_preprocess"] + (["07_chaos"] if _qdrant_up() else [])
    run_id = runner.run("quick", suites, simulate=True)
    out = tmp_path / run_id
    snapshot = json.loads((out / "config_snapshot.json").read_text())
    assert snapshot["etats_suites"]["01_preprocess"] == "executee", (out / "01_preprocess_erreur.log").read_text() \
        if (out / "01_preprocess_erreur.log").exists() else snapshot
    pre = json.loads((out / "metriques" / "01_preprocess.json").read_text())
    assert pre["tableaux"]
    assert (out / "rapport.html").exists()
    if "07_chaos" in suites:
        chaos = json.loads((out / "metriques" / "07_chaos.json").read_text())
        assert chaos["valeurs"]["total"] > 10
