"""Point d'entrée : python -m banc_test <commande>.

  plan                       estimation du coût de chaque profil
  run --profile P [...]      exécute les suites (réel : --yes ; hors ligne : --simulate)
  smoke                      sonde minimale de chaque service réel
  build-datasets             anonymise et découpe le corpus (base/test)
  report RUN_ID              régénère rapport.md / rapport.html
  compare RUN_A RUN_B        compare les valeurs clés de deux runs
  annotation-score RUN_ID    accord humain / juges sur a_annoter_generation.csv
  juge-claude-preparer RUN_ID  échantillon de réponses à faire juger par Claude Code (Haiku)
  juge-claude-noter RUN_ID     verdicts de Claude, accord avec les juges gemma et l'humain
  clean                      supprime les collections Qdrant test_* orphelines
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTATS = ROOT / "resultats"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m banc_test", description="Banc de test du pipeline GLPI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="exécute les suites")
    run_parser.add_argument("--profile", choices=("quick", "standard", "full"), default=None,
                            help="défaut : quick ; avec --resume, le profil du run repris")
    run_parser.add_argument("--suite", action="append", help="ex. --suite 02_similarity,03_routing")
    run_parser.add_argument("--max-hours", type=float)
    run_parser.add_argument("--workers", type=int)
    run_parser.add_argument("--resume", help="RUN_ID à reprendre : suites terminées sautées, suites ignorées/en erreur relancées ; avec --suite, les suites nommées sont refaites (anciens fichiers archivés dans precedent_*)")
    run_parser.add_argument("--simulate", action="store_true", help="doublures locales (hors VPN)")
    run_parser.add_argument("--yes", action="store_true", help="confirme l'exécution réelle")
    run_parser.add_argument("--no-cache", action="store_true")
    run_parser.add_argument("--allow-external-test-hosts", action="store_true")

    sub.add_parser("plan")
    sub.add_parser("smoke", help="sonde réelle minimale de tous les services")
    datasets_parser = sub.add_parser("build-datasets")
    datasets_parser.add_argument("--seed", type=int, default=20260314)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("run_id")
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("run_a")
    compare_parser.add_argument("run_b")
    annotation_parser = sub.add_parser("annotation-score")
    annotation_parser.add_argument("run_id")
    claude_prep = sub.add_parser("juge-claude-preparer", help="échantillon à juger par Claude Code")
    claude_prep.add_argument("run_id")
    claude_prep.add_argument("--n", type=int, default=100, help="réponses tirées au hasard (défaut 100)")
    claude_prep.add_argument("--lot", type=int, default=10, help="réponses par appel de Claude (défaut 10)")
    claude_prep.add_argument("--seed", type=int, default=20260314)
    claude_note = sub.add_parser("juge-claude-noter", help="lit les notes de Claude et calcule les accords")
    claude_note.add_argument("run_id")
    clean_parser = sub.add_parser("clean")
    clean_parser.add_argument("--yes", action="store_true", help="supprime sans demander")
    return parser.parse_args(argv)


def _output(run_id: str) -> Path:
    output = RESULTATS / run_id
    if not output.exists():
        raise SystemExit(f"Run introuvable : {output}")
    return output


def command_plan() -> int:
    from banc_test.config import load_profiles, merge_profile
    from banc_test.runner import print_plan

    for name in load_profiles():
        profile = merge_profile(name)
        print_plan(name, profile["suites"], profile)
        print()
    return 0


def command_smoke() -> int:
    from banc_test.runner import preflight_service
    from banc_test.services import Services

    services = Services.from_env()
    failures = 0
    for name in ("qdrant", "embeddings", "reranker", "generation_llm", "small_llm", "juge"):
        ok, detail = preflight_service(name, services)
        failures += not ok
        print(f"{name:<15} {'OK' if ok else 'KO'}  {detail}")
    print(f"juge indépendant du générateur : {'oui' if services.judge_independent else 'non'}")
    return 1 if failures else 0


def command_report(run_id: str) -> int:
    from banc_test.report import make_notebook, make_report

    output = _output(run_id)
    snapshot = output / "config_snapshot.json"
    config = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.exists() else {}
    make_report(run_id, output, ROOT, config)
    make_notebook(output)
    print(output / "rapport.md")
    return 0


def _key_values(output: Path) -> dict[str, object]:
    """Quelques valeurs scalaires comparables entre runs, lues dans metriques/*.json."""
    values: dict[str, object] = {}

    def flatten(prefix, obj, depth=0):
        if depth > 3:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                flatten(f"{prefix}.{k}", v, depth + 1)
        elif isinstance(obj, (int, float, str, bool)) or obj is None:
            values[prefix] = obj

    for path in sorted((output / "metriques").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        flatten(path.stem, data.get("valeurs", {}))
        if data.get("recommandation"):
            flatten(path.stem + ".recommandation", data["recommandation"])
        values[path.stem + ".alertes"] = len(data.get("alertes", []))
    return values


def command_compare(run_a: str, run_b: str) -> int:
    a, b = _key_values(_output(run_a)), _key_values(_output(run_b))
    target = RESULTATS / f"compare-{run_a}-{run_b}.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["valeur", run_a, run_b, "difference"])
        for key in sorted(set(a) | set(b)):
            va, vb = a.get(key), b.get(key)
            diff = vb - va if isinstance(va, (int, float)) and isinstance(vb, (int, float)) \
                and not isinstance(va, bool) and not isinstance(vb, bool) else ""
            writer.writerow([key, va, vb, diff])
            if diff not in ("", 0, 0.0):
                print(f"{key:<70} {va!s:>12} -> {vb!s:<12}")
    print(target)
    return 0


def command_annotation_score(run_id: str) -> int:
    from banc_test.metrics import cohen_kappa

    output = _output(run_id)
    sheet, key_path = output / "a_annoter_generation.csv", output / "a_annoter_generation_cle.json"
    if not sheet.exists() or not key_path.exists():
        raise SystemExit("a_annoter_generation.csv / _cle.json absents : lancer d'abord 04_generation.")
    key = json.loads(key_path.read_text(encoding="utf-8"))
    human, j1, j2 = [], [], []
    with sheet.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("bon_mauvais") or "").strip().lower()
            if label not in {"bon", "mauvais", "pass", "fail", "1", "0", "ok", "ko"}:
                continue
            k = key.get(row["reponse_id"])
            if not k:
                continue
            human.append("pass" if label in {"bon", "pass", "1", "ok"} else "fail")
            j1.append(k.get("juge1"))
            j2.append(k.get("juge2"))
    if not human:
        print("Aucune annotation : remplir la colonne bon_mauvais (bon / mauvais) de a_annoter_generation.csv.")
        return 1
    result = {"n_annotations": len(human), "taux_bon_humain": human.count("pass") / len(human)}
    for name, judge in (("juge1", j1), ("juge2", j2)):
        pairs = [(h, j) for h, j in zip(human, judge) if j in {"pass", "fail"}]
        if not pairs:
            continue
        hs, js = zip(*pairs)
        tp = sum(h == "pass" and j == "pass" for h, j in pairs)
        fp = sum(h == "fail" and j == "pass" for h, j in pairs)
        result[name] = {"n": len(pairs), "accord": sum(h == j for h, j in pairs) / len(pairs),
                        "kappa": cohen_kappa(list(hs), list(js)),
                        "taux_pass_juge": js.count("pass") / len(js),
                        "precision_pass": tp / (tp + fp) if tp + fp else None,
                        "faux_pass": fp}
    (output / "accord_humain_juges.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("Lecture : kappa < 0,4 -> le juge n'est pas fiable, ne pas se fier aux taux « pass » de 04_generation ;"
          " « precision_pass » = part des réponses jugées bonnes qui le sont vraiment.")
    return 0


def command_clean(yes: bool) -> int:
    from qdrant_client import QdrantClient

    from banc_test.services import Services, delete_test_collections

    url = Services.from_env().qdrant_url
    names = [c.name for c in QdrantClient(url=url, timeout=10).get_collections().collections
             if c.name.startswith("test_")]
    if not names:
        print("Aucune collection test_* à supprimer.")
        return 0
    print("Collections de test : " + ", ".join(names))
    if not yes and input("Supprimer ces collections ? [o/N] ").strip().lower() not in {"o", "oui", "y"}:
        return 1
    print("Supprimées : " + ", ".join(delete_test_collections(url)))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "run":
        from banc_test.runner import run

        suites = [p.strip() for item in args.suite or [] for p in item.split(",") if p.strip()]
        try:
            run(args.profile, suites or None, args.max_hours, args.workers, args.resume, args.simulate,
                args.yes, args.no_cache, args.allow_external_test_hosts)
        except (PermissionError, ValueError) as exc:
            print(f"Refusé : {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "plan":
        return command_plan()
    if args.command == "smoke":
        return command_smoke()
    if args.command == "build-datasets":
        from banc_test.datasets import build_datasets

        for key, path in build_datasets(args.seed).items():
            print(f"{key}: {path}")
        return 0
    if args.command == "report":
        return command_report(args.run_id)
    if args.command == "compare":
        return command_compare(args.run_a, args.run_b)
    if args.command == "annotation-score":
        return command_annotation_score(args.run_id)
    if args.command == "juge-claude-preparer":
        from banc_test.juge_claude import preparer

        preparer(_output(args.run_id), args.run_id, args.n, args.lot, args.seed)
        return 0
    if args.command == "juge-claude-noter":
        from banc_test.juge_claude import noter

        return noter(_output(args.run_id))
    if args.command == "clean":
        return command_clean(args.yes)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
