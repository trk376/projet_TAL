"""Rapport d'un run : assemble les métriques de chaque suite (metriques/<suite>.json).

Produit :
  rapport.md / rapport.html        lecture humaine (synthèse, puis une section par suite) ;
  parametres_recommandes.env       valeurs à reporter dans .env après relecture ;
  recommandations.json, summary.csv
"""
from __future__ import annotations

import csv
import html
import json
import re
import subprocess
from pathlib import Path

SUITES = ("00_env", "01_preprocess", "02_similarity", "03_routing", "04_generation",
          "05_e2e_glpi", "06_memory", "07_chaos", "08_load", "09_chatbot", "10_representation",
          "11_adaptation_k")


def git_hash(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


def load_metrics(output: Path) -> dict[str, dict]:
    data = {}
    for suite in SUITES:
        path = output / "metriques" / f"{suite}.json"
        if path.exists():
            data[suite] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _md_table(t: dict) -> list[str]:
    if not t.get("lignes"):
        return []
    def cell(v):
        return str(v if v is not None else "").replace("|", "\\|").replace("\n", " ")
    out = [f"**{t['titre']}**", "", "| " + " | ".join(cell(c) for c in t["colonnes"]) + " |",
           "|" + "|".join("---" for _ in t["colonnes"]) + "|"]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in t["lignes"]]
    if t.get("note"):
        out += ["", f"_{t['note']}_"]
    return out + [""]


def recommendations(metrics: dict[str, dict]) -> dict:
    """Variables .env recommandées par les suites 03 (routage), 04 (génération) et 09 (adaptation)."""
    from banc_test.pipeline_exec import PARAM_ENV

    rec: dict = {}
    for suite in ("03_routing", "04_generation", "09_chatbot", "11_adaptation_k"):
        values = metrics.get(suite, {}).get("recommandation") or {}
        for key, value in values.items():
            if key in PARAM_ENV and value is not None:
                rec[PARAM_ENV[key]] = round(value, 4) if isinstance(value, float) else value
        if suite == "03_routing" and "contraintes_satisfaites" in values:
            rec["_contraintes_satisfaites"] = values["contraintes_satisfaites"]
    return rec


def make_report(run_id: str, output: Path, root: Path, config: dict) -> None:
    metrics = load_metrics(output)
    rec = recommendations(metrics)
    services = config.get("services", {})
    simulate = config.get("simulate")
    md = [f"# Banc de test du pipeline GLPI — {run_id}", ""]
    if simulate:
        md += ["> **SIMULATION** : toutes les dépendances (LLM, embeddings, reranker, GLPI) sont des doublures "
               "locales. Ce run valide la plomberie du banc et du pipeline ; **aucun chiffre de qualité n'est "
               "significatif**.", ""]
    md += [f"- Profil : `{config.get('profile')}` ; arrêt : `{config.get('stop_reason', '?')}` ; durée : "
           f"{config.get('elapsed_seconds', 0) / 60:.1f} min ; commit `{str(config.get('git_hash', ''))[:10]}`",
           f"- Modèles : génération `{services.get('gen_model')}`, petit `{services.get('small_model')}`, "
           f"embeddings `{services.get('embed_model')}`, reranker `{services.get('rerank_model')}`",
           f"- Juge principal : `{services.get('judge_model')}` "
           f"({'indépendant' if config.get('juge_independant') else 'même modèle que le générateur : biais possible'}) ; "
           f"juge secondaire : `{services.get('judge2_model')}`", ""]

    # ---- synthèse
    md += ["## Synthèse", ""]
    alerts = [(suite, a) for suite, m in metrics.items() for a in m.get("alertes", [])]
    states = config.get("etats_suites", {})
    md += ["| suite | état | points d'attention |", "|---|---|---:|"]
    for suite in config.get("suites", SUITES):
        m = metrics.get(suite, {})
        state = m.get("etat") or states.get(suite) or ("executee" if m else "non lancée")
        md.append(f"| {suite} — {m.get('titre', '')} | {state} | {len(m.get('alertes', []))} |")
    md.append("")
    if rec:
        md += ["### Paramètres recommandés", "",
               "Estimés sur ce run (voir les sections 03, 04 et 09 pour les intervalles de confiance). "
               "À reporter dans `.env` après relecture :", "", "```env"]
        md += [f"{k}={v}" for k, v in rec.items() if not k.startswith("_")]
        md += ["```", ""]
        if rec.get("_contraintes_satisfaites") is False:
            md += ["> Aucun réglage n'atteint les contraintes de précision fixées pour la réutilisation : "
                   "voir 03_routing avant d'activer les branches 1 (réponse stockée telle quelle) et 2.", ""]
    if alerts:
        md += ["### Points d'attention", ""]
        md += [f"- **{suite}** — {a}" for suite, a in alerts]
        md.append("")

    # ---- sections
    for suite in SUITES:
        m = metrics.get(suite)
        if not m:
            continue
        md += [f"## {suite} — {m.get('titre', '')}", ""]
        md += [f"- {line}" for line in m.get("resume", [])]
        if m.get("resume"):
            md.append("")
        for t in m.get("tableaux", []):
            md += _md_table(t)
        for fig in m.get("figures", []):
            md += [f"![{fig}]({fig})", ""]
        if m.get("alertes"):
            md += ["Points d'attention :", ""] + [f"- {a}" for a in m["alertes"]] + [""]

    md += ["## Lecture et limites", "",
           "- Les étiquettes de similarité sont **construites** (paraphrases, quasi-doublons, hors domaine) ou "
           "**adjudiquées par un LLM** (tickets réels) : relire `a_relire_similarite.csv` et reporter les "
           "corrections dans `data_test/similarite_labels_humains.csv` ; elles priment au run suivant.",
           "- 03_routing choisit les seuils sur les mêmes cas que ceux qui les évaluent : seules les colonnes "
           "« validation croisée » sont des estimations hors échantillon.",
           "- 04_generation dérive toutes les stratégies d'une même trace par ticket (simple = 1re génération, "
           "boucle max_iter=1..M, best-of-n avec échantillons supplémentaires) : comparaisons appariées, IC par "
           "grappes de tickets. Les durées sont mesurées sans budget ; « dans le budget » dit ce qui aurait tenu.",
           "- 09_chatbot utilise de petits jeux étiquetés à la main (intentions, demandes floues, besoin "
           "d'internet) : ordres de grandeur, à enrichir avec de vraies réponses d'utilisateurs.",
           "- Sans juge externe, le juge principal est le générateur : les taux « pass » sont des bornes hautes. "
           "Les témoins négatifs mesurent sa sévérité ; `a_annoter_generation.csv` permet de mesurer l'accord "
           "avec un humain (`python -m banc_test annotation-score <run_id>`).",
           "- 05/06/07 utilisent une doublure GLPI : le code GLPI du pipeline est exécuté, pas un vrai serveur "
           "(sauf volet optionnel BANC_TEST_GLPI_REEL=1).",
           "- Les résultats contiennent des extraits de tickets : ne pas publier le dossier `resultats/`.", ""]
    text = "\n".join(md)
    (output / "rapport.md").write_text(text, encoding="utf-8")
    (output / "rapport.html").write_text(_html(text, run_id), encoding="utf-8")
    (output / "recommandations.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    if rec:
        (output / "parametres_recommandes.env").write_text(
            "# Généré par le banc de test " + run_id + " — relire le rapport avant de l'appliquer\n"
            + "".join(f"{k}={v}\n" for k, v in rec.items() if not k.startswith("_")), encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["suite", "etat", "alertes", "titre"])
        for suite in config.get("suites", SUITES):
            m = metrics.get(suite, {})
            writer.writerow([suite, m.get("etat") or states.get(suite) or ("executee" if m else "non_lancee"),
                             len(m.get("alertes", [])), m.get("titre", "")])


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", text)


def _html(markdown: str, run_id: str) -> str:
    out, in_table, in_list, in_code = [], False, False, False
    for line in markdown.splitlines():
        if line.startswith("```"):
            out.append("</pre>" if in_code else "<pre>")
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line))
            continue
        if line.startswith("|"):
            cells = [c.strip().replace("\\|", "|") for c in line.strip("|").split(" | ")]
            if set("".join(cells)) <= set("-:|"):
                continue
            if not in_table:
                out.append("<table><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if (m := re.match(r"(#+) (.*)", line)):
            out.append(f"<h{len(m.group(1))}>{_inline(m.group(2))}</h{len(m.group(1))}>")
        elif (m := re.match(r"!\[(.*?)\]\((.*?)\)", line)):
            out.append(f'<img src="{html.escape(m.group(2))}" alt="{html.escape(m.group(1))}">')
        elif line.startswith("> "):
            out.append(f"<blockquote>{_inline(line[2:])}</blockquote>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    style = ("body{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;line-height:1.45}"
             "table{border-collapse:collapse;margin:.5rem 0 1rem;font-size:.85rem}"
             "td,th{border:1px solid #ccc;padding:.25rem .5rem;text-align:left}th{background:#f2f2f2}"
             "img{max-width:100%}blockquote{border-left:4px solid #e76f51;margin:0;padding:.3rem 1rem;"
             "background:#fff4f0}pre{background:#f6f6f6;padding:.6rem}")
    return (f"<!DOCTYPE html><html lang=\"fr\"><head><meta charset=\"utf-8\"><title>{html.escape(run_id)}"
            f"</title><style>{style}</style></head><body>{''.join(out)}</body></html>")


def make_notebook(output: Path) -> None:
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Exploration des résultats du banc\n",
                                                                 "Une ligne par observation dans chaque CSV de suite."]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": ["import glob, json, pandas as pd\n",
                        "csvs = {f[:-4]: pd.read_csv(f) for f in sorted(glob.glob('0*.csv'))}\n",
                        "metriques = {f: json.load(open(f)) for f in sorted(glob.glob('metriques/*.json'))}\n",
                        "list(csvs)"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
             "source": ["g = csvs.get('04_generation')\n",
                        "if g is not None:\n",
                        "    display(g.groupby(['param_strategie', 'param_temperature', 'param_LLM_MAX_ITER', 'param_BEST_OF_N', 'param_SELECTION_MODELE'])[['converge', 'public_correct', 'public_incorrect', 'dans_budget']].mean())"]},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    (output / "explorer_resultats.ipynb").write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
