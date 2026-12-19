"""Checks paper_vjai_v2/CLAIMS.tsv: every listed number equals the value stored under its key (path parts joined by "/"), within the
tolerance given or half a unit of the last printed digit. Exit code 1 if any row fails. Usage: python analysis/check_claims.py"""
import csv, json, sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
load = lru_cache(None)(lambda p: json.loads((ROOT / p).read_text(encoding="utf-8")))


def matches(printed, stored, scale="", tol=""):
    half_unit = 0.5 * 10 ** -len(printed.partition(".")[2])
    return abs(float(printed) - float(stored) * float(scale or 1)) <= float(tol or half_unit) + 1e-9


def stored(row):
    v = load(row["source"])
    for k in row["key"].split("/"):
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


assert matches("35.2", 35.16) and not matches("35.2", 35.3) and matches("65.8", 0.6583, "100")
if __name__ == "__main__":
    bad = n = 0
    for row in csv.DictReader((ROOT / "paper_vjai_v2/CLAIMS.tsv").open(encoding="utf-8"), delimiter="\t"):
        n += 1
        try:
            ok = matches(row["value"], stored(row), row["scale"], row["tol"])
        except (KeyError, IndexError, FileNotFoundError) as e:
            ok = print(row["id"], "missing", e)
        if not ok:
            bad += 1
            print("FAIL", row["id"], row["value"])
    print(n, "rows,", bad, "failing")
    sys.exit(bool(bad))
