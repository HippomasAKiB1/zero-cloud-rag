"""Exploratory arm X1 (amendment A-2026-12-13, registered before computing): grid-only routing.

Pages on which the frozen classifier's grid rule fires (table_score >= 0.08 or h_lines >= 4 and v_lines >= 2) go to B
(Florence-2), the rest to A (Tesseract). Writes results/rerun/routes_grid.json with the routes, the per-page features and
a COMPOSED ingestion throughput from measured per-page times (needs ingest_P0.jsonl and ingest_P3.jsonl):
  wall = sum(classifier ms) + sum(P0 Tesseract time, A pages) + sum(P3 Florence time without load, G pages) + one P3 load;
  classifier times are those measured in the P5 run.
  python scripts/rerun/x1_grid_routes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
from common import OUT, pages, read_jsonl, write_json  # noqa: E402
from zerocloud.scheduler.gating import AdaptiveGatingClassifier  # noqa: E402


def grid_fires(f, clf) -> bool:
    return f.table_score >= clf.table_score_threshold or (f.h_lines >= 4 and f.v_lines >= clf.v_line_threshold)


def main():
    clf = AdaptiveGatingClassifier()
    p0 = {r["page_id"]: r for r in read_jsonl(OUT / "ingest_P0.jsonl")}
    p3 = {r["page_id"]: r for r in read_jsonl(OUT / "ingest_P3.jsonl")}
    p5 = {r["page_id"]: r for r in read_jsonl(OUT / "ingest_P5.jsonl")}
    assert len(p5) == 75, "P5 ingestion must be complete (classifier times)"
    assert len(p0) == 75 and len(p3) == 75, "P0 and P3 ingestion must be complete"
    assert not any("error" in r for r in p3.values()), "P3 has errors; composition would be wrong"
    loads = [r["swap_load_s"] for r in p3.values() if r.get("swap_load_s", 0) > 0]
    assert len(loads) == 1, loads
    route, feats, clf_ms = {}, {}, {}
    for p in pages():
        d = clf.classify(Path(p["path"]))
        route[p["page_id"]] = "gpu" if grid_fires(d.features, clf) else "cpu"
        feats[p["page_id"]] = {"label": p["label"], **d.features.to_dict(), "frozen_target": d.target.name}
        clf_ms[p["page_id"]] = p5[p["page_id"]]["classifier_ms"]  # measured during the P5 ingestion run (same classifier)
    wall = sum(clf_ms.values()) / 1000 + loads[0]
    for pid, r in route.items():
        wall += p0[pid]["parse_s"] if r == "cpu" else p3[pid]["wall_s"] - p3[pid].get("swap_load_s", 0)
    n_gpu = sum(r == "gpu" for r in route.values())
    write_json(OUT / "routes_grid.json", {
        "note": "exploratory X1; throughput COMPOSED from measured per-page P0/P3 times, not a single measured run",
        "route": route, "features": feats, "classifier_ms": clf_ms,
        "gpu_pages": n_gpu, "composed_total_wall_s": round(wall, 2), "composed_throughput_ppm": round(60 * 75 / wall, 3),
        "p3_total_wall_s": round(sum(r["wall_s"] for r in p3.values()), 2),
        "p0_total_wall_s": round(sum(r["wall_s"] for r in p0.values()), 2),
    })
    print("gpu pages", n_gpu, "composed wall s", round(wall, 1))


if __name__ == "__main__":
    main()
