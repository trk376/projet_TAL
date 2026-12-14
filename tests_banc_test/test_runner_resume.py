import json
import pytest

from banc_test import runner
from banc_test.suites.common import write_metrics


def _fake_suite(name, calls):
    def run(context):
        calls.append(name)
        with (context.output / f"{name}.csv").open("a", encoding="utf-8") as handle:
            handle.write("ligne\n")
        write_metrics(context, name, {"titre": name, "resume": ["ok"]})
    return run


def test_resume_reruns_ignored_and_explicit_suites(tmp_path, monkeypatch):
    calls = []
    names = ["05_e2e_glpi", "06_memory", "07_chaos"]
    monkeypatch.setattr(runner, "RESULTATS", tmp_path)
    monkeypatch.setattr(runner, "SUITE_RUNNERS", {n: _fake_suite(n, calls) for n in names})
    monkeypatch.setattr(runner, "REQUIREMENTS", {})
    monkeypatch.setattr(runner, "print_plan", lambda *a, **k: {})
    monkeypatch.setattr(runner, "merge_profile", lambda name: {"suites": names, "max_hours": 1,
                                                              "workers": 1, "seed": 1})
    import banc_test.datasets as datasets
    monkeypatch.setattr(datasets, "datasets_up_to_date", lambda seed: True)
    monkeypatch.setattr(runner, "make_notebook", lambda output: None)

    run_id = runner.run("quick", simulate=True)
    out = tmp_path / run_id
    # 06 ignorée lors du premier run (coupure)
    (out / "metriques" / "06_memory.json").write_text(json.dumps({"titre": "06_memory", "etat": "ignoree"}))
    calls.clear()

    runner.run("quick", suites=["05_e2e_glpi"] + names[1:], resume=run_id, simulate=True)
    # 05 nommée explicitement → refaite ; 06 ignorée → refaite ; 07 aussi nommée → refaite
    assert calls == names
    calls.clear()
    runner.run("quick", resume=run_id, simulate=True)
    assert calls == []  # tout est terminé : rien n'est relancé sans --suite
    runner.run("quick", suites=["06_memory"], resume=run_id, simulate=True)
    assert calls == ["06_memory"]

    assert (out / "06_memory.csv").read_text() == "ligne\n"  # pas de lignes en double
    archives = sorted(p for p in out.iterdir() if p.name.startswith("precedent_06_memory"))
    assert archives
    snapshot = json.loads((out / "config_snapshot.json").read_text())
    assert snapshot["suites"] == names  # le rapport couvre tout le run d'origine
    assert len(snapshot["reprises"]) == 3
    assert "07_chaos" in (out / "summary.csv").read_text()


def test_resume_keeps_results_when_services_down(tmp_path, monkeypatch):
    calls = []
    names = ["05_e2e_glpi"]
    monkeypatch.setattr(runner, "RESULTATS", tmp_path)
    monkeypatch.setattr(runner, "SUITE_RUNNERS", {n: _fake_suite(n, calls) for n in names})
    monkeypatch.setattr(runner, "REQUIREMENTS", {"05_e2e_glpi": ("qdrant",)})
    monkeypatch.setattr(runner, "print_plan", lambda *a, **k: {})
    monkeypatch.setattr(runner, "merge_profile", lambda name: {"suites": names, "max_hours": 1,
                                                              "workers": 1, "seed": 1})
    import banc_test.datasets as datasets
    monkeypatch.setattr(datasets, "datasets_up_to_date", lambda seed: True)
    monkeypatch.setattr(runner, "make_notebook", lambda output: None)
    monkeypatch.setattr(runner, "preflight_service", lambda name, services: (True, "OK"))
    run_id = runner.run("quick", simulate=True)
    out = tmp_path / run_id

    monkeypatch.setattr(runner, "preflight_service", lambda name, services: (False, "KO coupure"))
    runner.run("quick", suites=names, resume=run_id, simulate=True)
    metrics = json.loads((out / "metriques" / "05_e2e_glpi.json").read_text())
    assert metrics.get("etat") != "ignoree"
    assert (out / "05_e2e_glpi.csv").exists()
    assert not any(p.name.startswith("precedent_") for p in out.iterdir())


def test_reprise_garde_le_profil_du_run():
    from banc_test import runner

    assert runner.profil_du_run("20261209-110108-REEL-full-76697") == "full"
    with pytest.raises(ValueError, match="profil full"):
        runner.run("quick", suites=["06_memory"], resume="20261209-110108-REEL-full-76697", simulate=True)
