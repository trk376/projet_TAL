"""08_load : capacité du pipeline réel sous concurrence croissante.

`pipeline_glpi.py once --texte` (dry-run, aucune écriture GLPI) est lancé sur de vrais
tickets du jeu de test, avec la mémoire Qdrant de test, à plusieurs niveaux de
concurrence. On mesure débit, latences, erreurs et répartition du temps par étape, et on
en déduit le point de saturation des serveurs de modèles.

Rappel : `pipeline_glpi.py run` traite PIPELINE_WORKERS tickets/conversations en parallèle
(2 par défaut) ; la capacité réelle en production est celle de ce niveau de concurrence.
Comme l'utilisateur abandonne au-delà de ~15 s, on regarde surtout le p95 de latence.
"""
from __future__ import annotations

import time

from banc_test.metrics import mean, percentiles
from banc_test.pipeline_exec import (GENERATIONS, REUTILISATION, current_config, run_pipeline,
                                     threshold_env)
from banc_test.suites.common import append_long_csv, num, pct, plt, table, unit_row, write_metrics

SUITE = "08_load"
OK_DECISIONS = REUTILISATION | GENERATIONS | {"clarification", "escalade"}


def run(context) -> None:
    import subprocess
    import sys

    from banc_test.datasets import index_rows, load_split
    from banc_test.services import TestIndex
    from banc_test.suites.s05_e2e import recommended_config

    levels = [int(x) for x in context.profile.get("charge_concurrence", [1, 2, 4])]
    per_level = int(context.profile.get("charge_requetes_par_niveau", 8))
    config = recommended_config(context) or current_config()
    test = load_split("test_random.csv")
    texts = ["\n\n".join(p for p in (r.get("titre", ""), r.get("description", "")) if p) for r in test]
    texts = [t for t in texts if t.strip()]
    started = time.perf_counter()
    subprocess.run([sys.executable, "-c", "import pipeline_glpi"], cwd=context.root, check=False,
                   capture_output=True)
    startup = time.perf_counter() - started
    rows, summaries = [], []
    workdir = context.output / "tmp_charge"
    context.log(SUITE, f"concurrence {levels}, {per_level} requêtes par niveau, démarrage Python ≈ {startup:.1f}s")
    with TestIndex(context, "load", index_rows(load_split("base_random.csv"))) as index:
        env = {**context.services.pipeline_env(), **threshold_env(config), "QDRANT_COLLECTION": index.name}
        offset = 0
        for level in levels:
            batch = [texts[(offset + i) % len(texts)] for i in range(per_level)]
            offset += per_level
            from concurrent.futures import ThreadPoolExecutor
            level_started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=level) as executor:
                runs = list(executor.map(lambda t: run_pipeline(
                    context.root, ["once", "--texte", t], env, workdir / f"c{level}", timeout=900), batch))
            elapsed = time.perf_counter() - level_started
            # une requête traitée pendant une panne (repli de recherche, génération indisponible) n'est pas OK :
            # elle sort vite en escalade et fausserait débit et latences
            ok = [r for r in runs if r.exit_code == 0 and r.decision in OK_DECISIONS and not r.service_ko]
            ko_service = sum(r.service_ko for r in runs)
            lat = percentiles([r.duration for r in ok])
            stages: dict[str, list[float]] = {}
            for r in ok:
                for k, v in r.step_seconds().items():
                    stages.setdefault(k, []).append(v)
            summary = {"concurrence": level, "requetes": len(runs), "ok": len(ok), "service_ko": ko_service,
                       "duree": elapsed,
                       "debit": len(ok) / elapsed if elapsed else 0.0, "latence": lat,
                       "decisions": {d: sum(r.decision == d for r in runs) for d in
                                     (*sorted(OK_DECISIONS), "bloque", "erreur", "timeout")},
                       "etapes": {k: mean(v) for k, v in stages.items()}}
            summaries.append(summary)
            context.log(SUITE, f"concurrence {level} : {len(ok)}/{len(runs)} OK, {summary['debit']:.3f} req/s, "
                               f"p50 {lat['p50']:.1f}s, p95 {lat['p95']:.1f}s"
                               + (f" — {ko_service} requête(s) pendant une panne de service" if ko_service else ""))
            for i, r in enumerate(runs, start=1):
                rows.append(unit_row(context.run_id, SUITE, f"c{level}-{i}", {"concurrence": level, **config},
                                     status="ok" if r in ok else "erreur",
                                     error="" if r in ok else (f"panne de service : {', '.join(r.pannes)}" if r.service_ko
                                                               else f"décision={r.decision} code={r.exit_code} {r.reason}"),
                                     durations={"pipeline": r.duration, **{f"etape_{k}": v for k, v in r.step_seconds().items()}},
                                     decision=r.decision, appels_llm=r.llm_calls, debit_niveau=summary["debit"]))
    append_long_csv(context.output / f"{SUITE}.csv", rows)

    base = summaries[0]["debit"] if summaries and summaries[0]["debit"] else None
    table_rows = []
    saturation = None
    for i, s in enumerate(summaries):
        gain = s["debit"] / base if base else float("nan")
        if i and saturation is None and summaries[i - 1]["debit"] and s["debit"] < 1.15 * summaries[i - 1]["debit"]:
            saturation = summaries[i - 1]["concurrence"]
        table_rows.append([s["concurrence"], f"{s['ok']}/{s['requetes']}", num(s["debit"], 3),
                           num(3600 * s["debit"], 0), num(gain, 2), num(s["latence"]["p50"], 1),
                           num(s["latence"]["p95"], 1), num(s["latence"]["p99"], 1),
                           ", ".join(f"{k}={v}" for k, v in s["decisions"].items() if v)])
    stage_names = sorted({k for s in summaries for k in s["etapes"]
                          if not k.startswith("llm_generation_") and k != "traitement_total"})
    stage_rows = [[k] + [num(s["etapes"].get(k), 2) for s in summaries] for k in stage_names]
    lines = [f"Configuration testée : {config}. Surcoût de démarrage d'un processus Python : {startup:.1f} s "
             "par requête (compté dans les latences, absent du mode `run`)."]
    if summaries:
        lines.append(f"Un seul ticket à la fois : ≈ {3600 * summaries[0]['debit']:.0f} tickets/heure ; `run` en traite "
                     "PIPELINE_WORKERS (2 par défaut) en parallèle : voir la ligne de concurrence correspondante.")
    if saturation:
        lines.append(f"Saturation : au-delà de {saturation} requêtes simultanées le débit n'augmente plus "
                     "(serveurs de modèles saturés).")
    alerts = [f"Concurrence {s['concurrence']} : {s['requetes'] - s['ok']} requête(s) en échec"
              + (f", dont {s['service_ko']} pendant une panne de service (recherche ou LLM indisponible) : "
                 "mesure de ce niveau non valable, relancer 08_load" if s["service_ko"] else "") + "."
              for s in summaries if s["ok"] < s["requetes"]]
    write_metrics(context, SUITE, {
        "titre": "Charge : débit, latence et saturation",
        "resume": lines,
        "tableaux": [table("Débit et latence par niveau de concurrence",
                           ["concurrence", "OK", "débit (req/s)", "tickets/heure", "gain vs 1", "p50 (s)",
                            "p95 (s)", "p99 (s)", "décisions"], table_rows),
                     table("Durée moyenne par étape (s) selon la concurrence",
                           ["étape", *[f"c={s['concurrence']}" for s in summaries]], stage_rows)],
        "figures": _figures(context, summaries), "alertes": alerts,
        "valeurs": {"niveaux": summaries, "saturation": saturation, "demarrage_python_s": startup},
    })


def _figures(context, summaries) -> list[str]:
    if not summaries:
        return []
    try:
        pyplot = plt()
    except Exception:
        return []
    fig, ax1 = pyplot.subplots(figsize=(6.5, 4))
    xs = [s["concurrence"] for s in summaries]
    ax1.plot(xs, [s["debit"] for s in summaries], marker="o", color="#264653", label="débit (req/s)")
    ax1.set_xlabel("requêtes simultanées")
    ax1.set_ylabel("débit (req/s)")
    ax2 = ax1.twinx()
    ax2.plot(xs, [s["latence"]["p50"] for s in summaries], marker="s", color="#e9c46a", label="latence p50")
    ax2.plot(xs, [s["latence"]["p95"] for s in summaries], marker="^", color="#e76f51", label="latence p95")
    ax2.set_ylabel("latence (s)")
    fig.legend(fontsize=8, loc="upper left")
    ax1.set_title("Débit et latence selon la concurrence")
    fig.tight_layout()
    fig.savefig(context.output / "08_charge.png", dpi=120)
    pyplot.close(fig)
    return ["08_charge.png"]
