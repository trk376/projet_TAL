from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Iterable


def append_long_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    if exists:
        with path.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle), [])
        fieldnames = header + [f for f in fieldnames if f not in header]
        if fieldnames != header:  # colonnes nouvelles : réécriture complète
            with path.open("r", encoding="utf-8", newline="") as handle:
                old = list(csv.DictReader(handle))
            write_csv(path, old + rows, fieldnames)
            return
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    fieldnames = fieldnames or list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def unit_row(run_id: str, suite: str, scenario_id: str, params: dict,
             ticket_ref: str = "", status: str = "ok", error: str = "",
             durations: dict | None = None, **values) -> dict:
    row = {
        "run_id": run_id,
        "suite": suite,
        "scenario_id": scenario_id,
        "ticket_ref": ticket_ref,
        "statut": status,
        "erreur": error,
        "horodatage": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode_execution": "SIMULATION" if os.getenv("BANC_TEST_SIMULATION") == "1" else "REEL",
    }
    row.update({f"param_{key}": value for key, value in params.items()})
    row.update({f"durée_{key}": value for key, value in (durations or {}).items()})
    row.update(values)
    return row


# --------------------------------------------------------------------------- #
# Métriques consolidées : un JSON par suite, assemblé par report.py
# --------------------------------------------------------------------------- #
def _json_default(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (set, tuple)):
        return list(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _clean(value):
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def write_metrics(context, suite: str, data: dict) -> Path:
    directory = context.output / "metriques"
    directory.mkdir(parents=True, exist_ok=True)
    data = {"suite": suite, "mode": context.mode, "run_id": context.run_id, **data}
    path = directory / f"{suite}.json"
    path.write_text(json.dumps(_clean(data), ensure_ascii=False, indent=2, default=_json_default),
                    encoding="utf-8")
    return path


def table(titre: str, colonnes: list[str], lignes: list[list], note: str = "") -> dict:
    return {"titre": titre, "colonnes": colonnes, "lignes": lignes, "note": note}


def pct(value, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{100 * value:.{digits}f} %"


def ci(lo_hi, digits: int = 1) -> str:
    lo, hi = lo_hi
    if lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo)):
        return "n/a"
    return f"[{100 * lo:.{digits}f} ; {100 * hi:.{digits}f}]"


def num(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "n/a"
    return f"{value:.{digits}f}"


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    return pyplot
