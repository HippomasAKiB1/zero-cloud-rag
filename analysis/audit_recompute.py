"""Phase-0 audit: recompute headline numbers from the raw result files.

Run: python -X utf8 analysis/audit_recompute.py  (writes analysis/audit_recompute.json)
No GPU, no models. Reads only results/ and data/.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACEHOLDER = "নমুনা মান"


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def jsonl(p):
    return [json.loads(l) for l in (ROOT / p).read_text(encoding="utf-8").splitlines() if l.strip()]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from discordant counts b, c."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_boot(xs, ys, B=10000, seed=0):
    rnd = random.Random(seed)
    n = len(xs)
    d = []
    for _ in range(B):
        idx = [rnd.randrange(n) for _ in range(n)]
        d.append(sum(xs[i] - ys[i] for i in idx) / n)
    d.sort()
    return round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)


out = {}

# 1. Track-1 queries: answer string contained verbatim in the query text
t1 = jsonl("data/s3_queries/extended.jsonl")
aiq = [q for q in t1 if q["reference_answer"].strip() and q["reference_answer"].strip() in q["query"]]
out["track1_answer_in_query"] = {"n": len(aiq), "of": len(t1),
                                 "by_type": {t: sum(q["query_type"] == t for q in aiq) for t in sorted({q["query_type"] for q in t1})}}
aiq_ids = {q["query_id"] for q in aiq}

# 2. S2 parser QA (Condition A = Tesseract, Condition B = GT-injected markdown)
pq = load("results/s2/parser_qa.json")
recs = pq["per_query_results"]
bafco = [r for r in recs if r["corpus_partition"] != "khatian_synthetic"]
ea = [r["condition_a"]["em"] / 100 for r in bafco]
eb = [r["condition_b"]["em"] / 100 for r in bafco]
b = sum(1 for x, y in zip(ea, eb) if x == 1 and y == 0)
c = sum(1 for x, y in zip(ea, eb) if x == 0 and y == 1)
out["s2_parser_qa_bafco"] = {
    "n": len(bafco), "em_a": round(100 * sum(ea) / len(ea), 2), "em_b": round(100 * sum(eb) / len(eb), 2),
    "discordant_a_only": b, "discordant_b_only": c, "mcnemar_exact_p": round(mcnemar_exact(b, c), 4),
    "delta_em_boot95": paired_boot(eb, ea),
    "b_preds_with_placeholder": sum(PLACEHOLDER in r["condition_b"]["pred"] for r in recs),
    "em_hits_on_answer_in_query_a": sum(1 for r in bafco if r["query_id"] in aiq_ids and r["condition_a"]["em"] == 100),
    "em_hits_total_a": sum(1 for r in bafco if r["condition_a"]["em"] == 100),
    "em_hits_on_answer_in_query_b": sum(1 for r in bafco if r["query_id"] in aiq_ids and r["condition_b"]["em"] == 100),
    "em_hits_total_b": sum(1 for r in bafco if r["condition_b"]["em"] == 100),
}

# 3. S4 end-to-end Track-1 (corpus B, e5 hybrid)
s4 = load("results/s4/end_to_end.json")["queries"]
hits = [q for q in s4 if q["qa"]["em"] == 100]
out["s4_track1"] = {
    "n": len(s4), "em_pct": round(100 * len(hits) / len(s4), 2),
    "answers_with_placeholder": sum(PLACEHOLDER in (q["raw_answer"] or "") for q in s4),
    "em_hits": len(hits),
    "em_hits_answer_in_query": sum(q["query_id"] in aiq_ids for q in hits),
    "em_hits_target_not_in_top2": sum(not q["retrieval"]["target_hit_top2"] for q in hits),
    "abstained": sum(q["is_abstained"] for q in s4),
}

# 4. S5 latency arithmetic (modelled, not measured)
m = {(c["policy"], c["retriever"]): c for c in load("results/s5/policy_matrix.json")["matrix"]}
p2, p3 = m[("P2", "e5_base_hybrid")], m[("P3", "e5_base_hybrid")]
out["s5_modelled"] = {
    "p2_minus_p3_e2e_ms": round(p2["mean_e2e_latency_ms"] - p3["mean_e2e_latency_ms"], 2),
    "swap_const_difference_ms": round(1240.0 - 1240.0 / 100, 2),
    "p5_swap_ms_formula_1240x0.25/100": round(1240 * 0.25 / 100, 2),
    "p0_over_p2_bm25_latency_ratio": round(m[("P0", "BM25")]["mean_e2e_latency_ms"] / m[("P1", "BM25")]["mean_e2e_latency_ms"], 4),
    "factor_ratio_1.95/1.25": round(1.95 / 1.25, 4),
    "peak_vram_values": sorted({c["peak_vram_mb"] for c in m.values()}),
    "s2_measured_p3_peak_mb": load("results/s2/h_hybrid.json")["policy_p3_batched"]["peak_vram_mb"],
}

# 5. S6 Track-2: EM counts correct abstentions as EM=1
s6 = load("results/s6/final_metrics.json")["policies"]["P5_adaptive_gating"]
n = s6["total_queries"]
em_hits = round(s6["generation"]["exact_match_pct"] * n / 100)
tp_abs = round(s6["safety_and_abstention"]["abstention_precision"] * s6["safety_and_abstention"]["total_abstentions"])
n_unans = s6["safety_and_abstention"]["true_unanswerable_queries"]
f1_sum = s6["generation"]["semantic_f1_pct"] * n / 100
out["s6_track2_p5"] = {
    "em_hits_total": em_hits, "em_hits_from_correct_abstention": tp_abs,
    "answerable_n": n - n_unans,
    "answerable_em_pct": round(100 * (em_hits - tp_abs) / (n - n_unans), 2),
    "answerable_f1_pct": round(100 * (f1_sum - tp_abs) / (n - n_unans), 2),
    "false_abstentions_on_answerable": s6["safety_and_abstention"]["total_abstentions"] - tp_abs,
    "policies_identical_metrics": len({json.dumps(v["retrieval"]) + str(v["generation"]["exact_match_pct"])
                                      for v in load("results/s6/final_metrics.json")["policies"].values()}) == 1,
    "recall_at_5_equals_recall_at_10": s6["retrieval"]["recall_at_5"] == s6["retrieval"]["recall_at_10"],
}

# 6. Track-2 label composition
t2 = jsonl("data/s6_queries/annotated_track2.jsonl")
out["track2_labels"] = {
    "annotator_ids": sorted({x["annotator_id"] for x in t2}),
    "question_type": {k: sum(x["question_type"] == k for x in t2) for k in sorted({x["question_type"] for x in t2})},
}

# 7. Abstention calibration: how many true abstentions come from raw generator refusals vs the NLI gate
cal = load("results/s4/abstention_calibration.json")
rr = cal["records"]
out["s4_calibration"] = {
    "n": len(rr),
    "raw_refusals_on_target_abstain": sum(r["is_raw_refusal"] and r["target_abstain"] for r in rr),
    "optimal": cal["optimal_metrics"],
    "dev_answerable_overlap_track1_queries": sum(r["id"].startswith("dev_ans") for r in rr),
}

(ROOT / "analysis" / "audit_recompute.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
