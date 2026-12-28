"""Analysis for amendment A-2026-12-13 re-runs: metrics, tests, verdicts (frozen before the runs).

  python -X utf8 analysis/rerun_analysis.py --selftest    # synthetic checks, no data needed
  python -X utf8 analysis/rerun_analysis.py               # writes results/rerun/analysis/*.json

Unit = query (QA, latency) or page (structure). Paired bootstrap 10,000 resamples, percentile 95% CI, seed 2026.
EM/F1 are computed over answerable queries only; an abstention on an answerable query scores 0.
Abstention metrics: positive class = unanswerable; prediction = abstained.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import random
import statistics as st
import unicodedata
import sys
from math import comb
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
RR = Path(os.environ.get("RERUN_OUT", ROOT / "results" / "rerun"))
QA = RR / "qa"
DEDUP = os.environ.get("RERUN_DEDUP") == "1"  # post-hoc sensitivity: drop duplicate Track-2 (doc_id, query text) pairs
AN = RR / ("analysis_dedup" if DEDUP else "analysis")


def _t2_first_ids() -> set:
    seen, keep = set(), set()
    for line in (ROOT / "data/s6_queries/annotated_track2.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            k = (str(q["doc_id"]), q["query_bn"].strip())
            if k not in seen:
                seen.add(k)
                keep.add(q["query_id"])
    return keep
B = 10_000
SEED = 2026
TAU = 0.58


# ---------------------------------------------------------------- statistics
def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def signflip_exact(d: Sequence[float], groups: Sequence[str]) -> float:
    """Two-sided exact sign-flip test on group (page) totals of integer differences: the share of the 2^k sign patterns at least as extreme."""
    tot: Dict[str, int] = {}
    for x, g in zip(d, groups):
        tot[g] = tot.get(g, 0) + round(x)
    dist = {0: 1}
    for t in tot.values():
        new: Dict[int, int] = {}
        for s, n in dist.items():
            for v in (s + t, s - t):
                new[v] = new.get(v, 0) + n
        dist = new
    obs = abs(sum(tot.values()))
    return sum(n for s, n in dist.items() if abs(s) >= obs) / 2 ** len(tot)


assert signflip_exact([1] * 6, list("abcdef")) == 2 / 64 and signflip_exact([1, 1, -1], list("aab")) == 1.0


def boot_mean_ci(xs: Sequence[float], seed: int = SEED, reps: int = B):
    rnd = random.Random(seed)
    n = len(xs)
    if n == 0:
        return (None, None)
    m = sorted(sum(xs[rnd.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return (round(m[int(0.025 * reps)], 6), round(m[int(0.975 * reps) - 1], 6))


def boot_stat_ci(n: int, stat: Callable[[List[int]], Optional[float]], seed: int = SEED, reps: int = B):
    rnd = random.Random(seed)
    vals = []
    for _ in range(reps):
        v = stat([rnd.randrange(n) for _ in range(n)])
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return (None, None)
    return (round(vals[int(0.025 * len(vals))], 6), round(vals[int(0.975 * len(vals)) - 1], 6))


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    order = sorted(ps, key=ps.get)
    m, out, run = len(ps), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = round(run, 6)
    return out


def wilcoxon_less(x: Sequence[float], y: Sequence[float]) -> float:
    """One-sided paired Wilcoxon signed-rank p for H1: x < y."""
    from scipy.stats import wilcoxon
    return float(wilcoxon(x, y, alternative="less", zero_method="wilcox").pvalue)


def f_beta(p, r, beta=0.5):
    if p is None or r is None or p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def abst_metrics(recs, tau: Optional[float] = None):
    """Positive = unanswerable. If tau given, recompute abstention as raw_refusal or min_entail < tau."""
    def abst(r):
        # the verifier also drops any answer it labels Unsupported (p < 0.30), so the live rule at tau is p < max(tau, 0.30)
        return r["abstained"] if tau is None else (r["raw_refusal"] or r["min_entail"] < max(tau, 0.30))
    tp = sum(1 for r in recs if abst(r) and not r["answerable"])
    fp = sum(1 for r in recs if abst(r) and r["answerable"])
    fn = sum(1 for r in recs if not abst(r) and not r["answerable"])
    p = tp / (tp + fp) if tp + fp else None
    rcl = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": None if p is None else round(p, 6),
            "recall": None if rcl is None else round(rcl, 6), "f05": round(f_beta(p or 0, rcl or 0), 6)}


# ---------------------------------------------------------------- loading
def load(name: str) -> List[dict]:
    f = QA / f"{name}.jsonl"
    if not f.exists():
        return []
    recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if "error" not in r]
    if DEDUP and name.startswith("t2_"):
        keep = _t2_first_ids()
        recs = [r for r in recs if r["query_id"] in keep]
    return recs


def answerable(recs):
    return [r for r in recs if r["answerable"]]


def summarize(name: str) -> Optional[dict]:
    recs = load(name)
    if not recs:
        return None
    ans = answerable(recs)
    em = [r["em"] for r in ans]
    f1 = [r["f1"] for r in ans]
    lat = [r["lat_ms"]["e2e"] for r in recs]
    out = {"run": name, "n": len(recs), "n_answerable": len(ans),
           "em": round(st.mean(em), 6) if em else None, "em_ci": boot_mean_ci(em),
           "f1": round(st.mean(f1), 6) if f1 else None, "f1_ci": boot_mean_ci(f1),
           "em_raw": round(st.mean(r["em_raw"] for r in ans), 6) if ans else None,
           # post hoc: exact match AND the cited (top-1) page is the gold page (synthetic Khatian pages share values)
           "em_gold_page": round(st.mean(r["em"] * (r.get("citation_correct") or r["doc_id"] == r.get("cited_top1")) for r in ans), 6) if ans else None,
           "false_refusal_rate": round(sum(r["abstained"] for r in ans) / len(ans), 6) if ans else None,
           "placeholder_answers": sum(r.get("has_placeholder", False) for r in recs),
           "citation_correct_rate": round(st.mean(r["citation_correct"] for r in recs if not r["abstained"]), 6)
           if any(not r["abstained"] for r in recs) else None,
           "lat_median_ms": round(st.median(lat), 1), "lat_mean_ms": round(st.mean(lat), 1),
           "lat_q1_q3_ms": [round(x, 1) for x in st.quantiles(lat, n=4)[::2]] if len(lat) > 1 else None,
           "lat_parts_mean_ms": {k: round(st.mean(r["lat_ms"][k] for r in recs), 1) for k in recs[0]["lat_ms"]},
           "nvml_peak_mb": max(r["nvml_peak_mb_so_far"] for r in recs), "oom": sum(r.get("oom", False) for r in recs)}
    if recs[0].get("retrieval"):
        for sub, rs in (("all", recs), ("answerable", ans)):
            out[f"retrieval_{sub}"] = {k: round(st.mean(r["retrieval"][k] for r in rs), 6) for k in ("ndcg10", "r1", "r5", "r10", "mrr")}
            out[f"retrieval_{sub}"]["ndcg10_ci"] = boot_mean_ci([r["retrieval"]["ndcg10"] for r in rs])
    if any(not r["answerable"] for r in recs):
        n = len(recs)
        out["abstention"] = abst_metrics(recs)

        def prec(idx):
            return abst_metrics([recs[i] for i in idx])["precision"]
        out["abstention"]["precision_ci"] = boot_stat_ci(n, prec)
    return out


def paired(a_name: str, b_name: str, key: str = "em"):
    """b minus a on shared answerable queries: delta, bootstrap CI, exact McNemar (binary key)."""
    a = {r["query_id"]: r for r in answerable(load(a_name))}
    b = {r["query_id"]: r for r in answerable(load(b_name))}
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    xa = [a[i][key] for i in ids]
    xb = [b[i][key] for i in ids]
    d = [y - x for x, y in zip(xa, xb)]
    res = {"a": a_name, "b": b_name, "key": key, "n": len(ids), "a_mean": round(st.mean(xa), 6),
           "b_mean": round(st.mean(xb), 6), "delta": round(st.mean(d), 6), "delta_ci": boot_mean_ci(d)}
    if key == "em":
        res["b_only"] = sum(1 for x, y in zip(xa, xb) if y == 1 and x == 0)
        res["a_only"] = sum(1 for x, y in zip(xa, xb) if x == 1 and y == 0)
        res["mcnemar_p"] = round(mcnemar_exact(res["a_only"], res["b_only"]), 6)
    page = [str(a[i]["doc_id"]) for i in ids]  # post hoc: several queries share a page
    res["pages"], res["delta_ci_page"] = len(set(page)), cluster_ci(d, page)
    if key == "em":
        res["page_p"] = round(signflip_exact(d, page), 6)
    return res


# ---------------------------------------------------------------- structure (E1)
def structure():
    sys.path.insert(0, str(ROOT / "src"))
    from zerocloud.eval.parser import compute_ned, compute_teds
    from zerocloud.parsing.layout_md import markdown_tables
    sel = json.loads((ROOT / "data/s2_corpus/selection.json").read_text(encoding="utf-8"))
    gt = json.loads((ROOT / "data/s2_corpus/bafco_ground_truth.json").read_text(encoding="utf-8"))
    kh = json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))
    pdir = RR / "parse"

    def read(c, pid):
        f = pdir / c / f"{pid}.md"
        return f.read_text(encoding="utf-8") if f.exists() else None

    def biggest_table(md):
        ts = markdown_tables(md)
        return max(ts, key=lambda t: t.count("\n")) if ts else md

    def units(md, cond):
        if cond in ("A", "A11"):
            return [l.strip() for l in md.splitlines() if l.strip()]
        cells = [c.strip() for t in markdown_tables(md) for l in t.splitlines() if not set(l) <= set("|- ") for c in l.strip("|").split("|")]
        lines = [l.strip() for l in md.splitlines() if l.strip() and not l.startswith("|")]
        return cells + lines

    out = {"khatian_teds": {}, "bafco_header_recall": {}, "per_page": []}
    for c in ("A", "L", "B", "B4k", "S", "SL", "A11", "L11", "L11x2", "BX", "C"):
        tk = []
        for k in kh:
            md = read(c, k["page_id"])
            if md is None:
                continue
            ref = "| " + " | ".join(k["columns"]) + " |\n| " + " | ".join(["---"] * len(k["columns"])) + " |\n" + \
                  "".join("| " + " | ".join(r) + " |\n" for r in k["row_data"])
            hyp = md if c in ("A", "A11") else biggest_table(md)
            if c in ("A", "A11"):  # amendment v3.4.1: flat text scored via line pseudo-tree
                hyp = hyp.replace("|", " ")
            v = compute_teds(ref, hyp)
            tk.append(v)
            out["per_page"].append({"page_id": k["page_id"], "cond": c, "teds": round(v, 6)})
        hr = []
        for d in sel["documents"]:
            if d["document_class"] != "table_dense":
                continue
            md = read(c, str(d["form_id"]))
            cols = eval(gt[str(d["form_id"])]["table_columns"]) if isinstance(gt[str(d["form_id"])]["table_columns"], str) \
                else gt[str(d["form_id"])]["table_columns"]
            cols = [x for x in cols if str(x).strip()]
            if md is None or not cols:
                continue
            us = units(md, c)
            found = sum(1 for col in cols if any(compute_ned(col, u) >= 0.6 for u in us))
            hr.append(found / len(cols))
            out["per_page"].append({"page_id": str(d["form_id"]), "cond": c, "header_recall": round(found / len(cols), 6)})
        if tk:
            out["khatian_teds"][c] = {"n": len(tk), "mean": round(st.mean(tk), 6), "ci": boot_mean_ci(tk)}
        if hr:
            out["bafco_header_recall"][c] = {"n": len(hr), "mean": round(st.mean(hr), 6), "ci": boot_mean_ci(hr)}
    for a, b in (("A", "B"), ("L", "B"), ("A", "L"), ("A", "S"), ("L", "S"), ("B", "B4k"), ("L", "L11"), ("B", "L11"), ("A11", "L11"), ("L11", "S"), ("S", "SL")):
        for metric, key in (("khatian_teds", "teds"), ("bafco_header_recall", "header_recall")):
            pa = {p["page_id"]: p[key] for p in out["per_page"] if p["cond"] == a and key in p}
            pb = {p["page_id"]: p[key] for p in out["per_page"] if p["cond"] == b and key in p}
            ids = sorted(set(pa) & set(pb))
            if ids:
                d = [pb[i] - pa[i] for i in ids]
                out[f"delta_{metric}_{b}_minus_{a}"] = {"n": len(ids), "delta": round(st.mean(d), 6), "ci": boot_mean_ci(d)}
    return out


# ---------------------------------------------------------------- cross-fitted tau (exploratory)
def crossfit_tau(recs, k=5, seeds=range(10)):
    grid = [round(0.02 * i, 2) for i in range(50)]
    res = []
    for s in seeds:
        idx = list(range(len(recs)))
        random.Random(s).shuffle(idx)
        folds = [idx[i::k] for i in range(k)]
        pred = {}
        for f in folds:
            train = [recs[i] for i in idx if i not in set(f)]
            best = None
            for t in grid:
                m = abst_metrics(train, t)
                ok = (m["precision"] or 0) >= 0.85
                key = (ok, m["f05"])
                if best is None or key > best[0]:
                    best = (key, t)
            for i in f:
                pred[i] = best[1]
        test = [dict(recs[i], abstained=(recs[i]["raw_refusal"] or recs[i]["min_entail"] < max(pred[i], 0.30))) for i in range(len(recs))]
        m = abst_metrics(test)
        m["taus"] = sorted(set(pred.values()))
        res.append(m)
    return {"per_seed": res, "precision_mean": round(st.mean(r["precision"] or 0 for r in res), 6),
            "precision_range": [min(r["precision"] or 0 for r in res), max(r["precision"] or 0 for r in res)],
            "f05_mean": round(st.mean(r["f05"] for r in res), 6)}


# ---------------------------------------------------------------- exploratory (amendment §5 and X1; labelled exploratory)
def sub_summary(recs):
    ans = answerable(recs)
    out = {"n": len(recs), "n_answerable": len(ans)}
    if ans:
        out.update({"em": round(st.mean(r["em"] for r in ans), 6), "em_ci": boot_mean_ci([r["em"] for r in ans]),
                    "em_gold_page": round(st.mean(r["em"] * (r["doc_id"] == r.get("cited_top1")) for r in ans), 6),
                    "f1": round(st.mean(r["f1"] for r in ans), 6), "em_raw": round(st.mean(r["em_raw"] for r in ans), 6),
                    "false_refusal_rate": round(sum(r["abstained"] for r in ans) / len(ans), 6)})
    if recs and recs[0].get("retrieval"):
        out["r1"] = round(st.mean(r["retrieval"]["r1"] for r in recs), 6)
        out["ndcg10"] = round(st.mean(r["retrieval"]["ndcg10"] for r in recs), 6)
    if any(not r["answerable"] for r in recs):
        out["abstention"] = abst_metrics(recs)
    return out


def counters_rise():
    """Max rise of shared / dedicated usage on the NVIDIA adapter per run step (Windows GPU Adapter Memory counters)."""
    import csv
    from datetime import datetime, timedelta
    f, g = RR / "gpu_mem_counters.csv", RR / "gpu_state.csv"
    if not f.exists() or not g.exists():
        return None
    rows = [r for r in csv.DictReader(f.open(encoding="ascii")) if r["adapter"] != "error"]
    ded = {}
    for r in rows:
        if r["counter"] == "dedicated usage":
            ded.setdefault(r["adapter"], []).append(int(r["bytes"]))
    nv = sorted(a for a in ded if max(ded[a]) > 500 * 2**20)  # the NVIDIA GPU; Windows gives it a new id after every reboot
    ser = {}
    for r in rows:
        if r["adapter"] in nv:
            ser.setdefault(r["counter"], []).append((datetime.fromisoformat(r["timestamp"]), int(r["bytes"]) / 2**20))
    steps = []
    for line in g.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split(",")]
        steps.append((datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f"), " ".join(parts[7:])))
    # surya_local.py writes no snapshot; its windows are taken from the exit times in the queue outputs, all on 2026-12-16
    day = lambda h, m: datetime(2026, 12, 16, h, m)  # noqa: E731
    steps = sorted(steps + [(day(8, 24), "surya_local --stage 2 --fp32"), (day(9, 22), "end of surya_local"),
                            (day(17, 35), "surya_local --stage 2 --fp32 --degraded"), (day(17, 41), "end of surya_local degraded"),
                            (day(18, 7), "end of queue6 queries"), (day(18, 11), "surya_local --stage 2 --det-fp32"), (day(19, 41), "end of surya_local det-fp32")])
    out = {"adapter": nv, "idle_shared_mb_first_sample": round(ser["shared usage"][0][1], 1), "steps": []}
    for i, (t0, name) in enumerate(steps):
        t1 = steps[i + 1][0] if i + 1 < len(steps) else datetime.max
        if t1 - t0 > timedelta(hours=3) or name.startswith("end of"):  # the queue was idle or stopped in between
            continue
        sh = [v for t, v in ser["shared usage"] if t0 <= t < t1]
        de = [v for t, v in ser["dedicated usage"] if t0 <= t < t1]
        if sh:
            out["steps"].append({"step": name, "samples": len(sh), "shared_start_mb": round(sh[0], 1),
                                 "shared_max_mb": round(max(sh), 1), "shared_rise_mb": round(max(sh) - sh[0], 1),
                                 "shared_median_mb": round(st.median(sh), 1), "shared_over_200mb_pct": round(100 * sum(v > 200 for v in sh) / len(sh), 2),
                                 "dedicated_max_mb": round(max(de), 1) if de else None})
    return out


def _norm(t: str) -> str:
    import unicodedata
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t).lower()).strip()


def approx_substring(ref: str, text: str):
    """Min edit distance of `ref` against any substring of `text` (semi-global). Returns (similarity, end index in text)."""
    import numpy as np
    r, t = _norm(ref), _norm(text)
    m, n = len(r), len(t)
    if m == 0:
        return 0.0, -1
    if n == 0:
        return 0.0, -1
    tc = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32)
    prev = np.zeros(n + 1, dtype=np.int32)  # row 0: a match may start anywhere
    ar = np.arange(n + 1, dtype=np.int32)
    for i in range(1, m + 1):
        cost = (tc != ord(r[i - 1])).astype(np.int32)
        e = np.empty(n + 1, dtype=np.int32)
        e[0] = i
        e[1:] = np.minimum(prev[:-1] + cost, prev[1:] + 1)  # diagonal and vertical
        prev = np.minimum.accumulate(e - ar) + ar             # horizontal (insertion in text direction) closure
    j = int(np.argmin(prev))
    return 1 - prev[j] / m, j


def oracle_pages() -> Dict[str, str]:
    """Condition O as saved by build_full_corpora(); reading the files keeps Table 10 independent of the OCR cache, which is not released."""
    d = {f.stem: f.read_text(encoding="utf-8") for f in (RR / "parse" / "O").glob("*.md")}
    assert len(d) == 75, f"results/rerun/parse/O has {len(d)} of 75 pages"
    return d


def failure_breakdown(corpus: str, thr: float = 0.8, budget: int = 3500):
    """Post-hoc diagnostic (amendment row 20:10): first failing stage per answerable Track-2 query."""
    recs = answerable(load(f"t2_{corpus}_e5h_RES_1.5b"))
    if not recs:
        return None
    qs = {json.loads(l)["query_id"]: json.loads(l) for l in (ROOT / "data/s6_queries/annotated_track2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    if corpus == "O":
        pages = oracle_pages()
    elif corpus in ("P5", "G"):
        return None
    else:
        pages = {f.stem: f.read_text(encoding="utf-8") for f in (RR / "parse" / corpus).glob("*.md")}
    out = {"bafco": {}, "khatian": {}}
    per = []
    for r in recs:
        q = qs[r["query_id"]]
        refs = [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or [])
        page = pages.get(str(r["doc_id"]), "")
        visible = page[: max(0, budget - len(f"[{r['doc_id']}]\n"))]
        full = max(approx_substring(x, page)[0] for x in refs if x.strip())
        vis = max(approx_substring(x, visible)[0] for x in refs if x.strip())
        top1 = r["retrieval"]["top10"][0] == str(r["doc_id"])
        if full < thr:
            stage = "parse"
        elif vis < thr:
            stage = "context_cut"
        elif not top1:
            stage = "retrieval"
        elif r["em"] == 0:
            stage = "generation"
        else:
            stage = "correct"
        src = "khatian" if r.get("partition") == "khatian_synthetic" else "bafco"
        out[src][stage] = out[src].get(stage, 0) + 1
        per.append({"query_id": r["query_id"], "src": src, "sim_full": round(full, 3), "sim_visible": round(vis, 3), "top1_gold": top1, "stage": stage})
    out["per_query"] = per
    return out


def index_token(query: str, page: str) -> bool:
    """True if the record/form number the query names occurs as a whole token in the page text."""
    nums = re.findall(r"(?:ফরম নং|ফরম|খতিয়ান|Form|Khatian|Record)\s+(\d+)", query)
    return bool(nums) and nums[0] in re.split(r"[\W_]+", page)


def attainability():
    """Post-hoc (amendment 2026-12-15 18:13): can EM be reached at all, whatever the parser? Plus the M96 arm."""
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from zerocloud.eval.qa_harness import normalize_answer as na
    toks = json.loads((RR / "ref_tokens.json").read_text(encoding="utf-8"))
    texts = {"O": oracle_pages()}
    for c in ("A", "L", "B", "S"):
        d = {f.stem: f.read_text(encoding="utf-8") for f in (RR / "parse" / c).glob("*.md")}
        if len(d) == 75:
            texts[c] = d
    keep = _t2_first_ids() if DEDUP else None
    flags = {}
    for line in (ROOT / "data/s6_queries/annotated_track2.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["question_type"] == "unanswerable" or (keep is not None and q["query_id"] not in keep):
            continue
        doc = str(q["doc_id"])
        refs = [na(r) for r in [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or []) if r.strip()]
        flags[q["query_id"]] = {"src": "khatian" if doc.startswith("khatian") else "bafco", "fits24": toks[q["query_id"]] <= 24,
                                **{f"verbatim_{c}": any(r in na(t[doc]) for r in refs) for c, t in texts.items()},
                                **{f"index_{c}": index_token(q["query_bn"], t[doc]) for c, t in texts.items()}}
    for f in flags.values():  # correction row 18:16: O omits mouza and J.L. number, so judge on any parse as well
        f["verbatim_any"] = any(f[f"verbatim_{c}"] for c in texts)
    out = {"counts": {}, "subset_em_f1": {}, "m96_pairs": []}
    for src in ("bafco", "khatian"):
        fs = [f for f in flags.values() if f["src"] == src]
        out["counts"][src] = {"n": len(fs), **{k: sum(f[k] for f in fs) for k in fs[0] if k != "src"},
                              "attainable": sum(f["fits24"] and f["verbatim_O"] for f in fs),
                              "attainable_any": sum(f["fits24"] and f["verbatim_any"] for f in fs)}
    for c in ("A", "L", "B", "O", "S"):
        for arm in ("e5h_RES_1.5b", "gold_RES_1.5b", "gold_RES_1.5b_m96"):
            recs = answerable(load(f"t2_{c}_{arm}"))
            for sub, cond in (("all", lambda f: True), ("attainable", lambda f: f["fits24"] and f["verbatim_O"]),
                              ("attainable_any", lambda f: f["fits24"] and f["verbatim_any"])):
                for src in ("all", "bafco", "khatian"):
                    rs = [r for r in recs if cond(flags[r["query_id"]]) and src in ("all", flags[r["query_id"]]["src"])]
                    if rs:
                        out["subset_em_f1"][f"{c}_{arm}__{sub}__{src}"] = {
                            "n": len(rs), "em": round(st.mean(r["em"] for r in rs), 6), "f1": round(st.mean(r["f1"] for r in rs), 6),
                            "em_raw": round(st.mean(r["em_raw"] for r in rs), 6), "f1_raw": round(st.mean(r["f1_raw"] for r in rs), 6)}
    for a, b in (("A", "B"), ("L", "B"), ("A", "S")):
        for key in ("em", "f1"):
            p = paired(f"t2_{a}_gold_RES_1.5b_m96", f"t2_{b}_gold_RES_1.5b_m96", key)
            if p:
                out["m96_pairs"].append(p)
    return out


def fold_digits(s: str) -> str:
    return s.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))


def cluster_ci(d: Sequence[float], groups: Sequence[str], seed: int = SEED, reps: int = B):
    """Percentile CI of the mean of d, resampling whole groups (pages)."""
    by: Dict[str, List[float]] = {}
    for x, g in zip(d, groups):
        by.setdefault(g, []).append(x)
    gs = list(by.values())
    return boot_stat_ci(len(gs), lambda idx: sum(sum(gs[i]) for i in idx) / sum(len(gs[i]) for i in idx), seed, reps)


T3_CONDS = ("A", "L", "B", "A11", "L11", "L11x2", "S", "SF", "SR", "SL", "O", "Ld", "Bd", "A11d", "L11d", "SLd", "SLFd", "BX", "BXd", "C", "Cd")


RENT = "বার্ষিক খাজনা"


def split_counts(t):
    """t: (em of a, em of b, page) per question. Counts, difference, exact McNemar and page-clustered interval."""
    b, a = sum(y > x for x, y, _ in t), sum(x > y for x, y, _ in t)
    d = [y - x for x, y, _ in t]
    return {"n": len(t), "a_correct": round(sum(x for x, *_ in t)), "b_correct": round(sum(y for _, y, _ in t)), "b_only": b, "a_only": a,
            "d_em": round(st.mean(d), 6), "d_em_ci_page": cluster_ci(d, [g for *_, g in t]), "mcnemar_p": round(mcnemar_exact(a, b), 6),
            "page_p": round(signflip_exact(d, [g for *_, g in t]), 6)}


def track3(placement: str = "RES", suffix: str = "", gen: str = "1.5b"):
    """Amendment 2026-12-15 (Track-3): H7 (B vs A) and H7b (B vs L), raw EM with digits folded, e5h retrieval, Holm over the two."""
    sys.path.insert(0, str(ROOT / "src"))
    from zerocloud.eval.qa_harness import compute_exact_match, compute_semantic_f1
    ref = {q["query_id"]: q for q in (json.loads(l) for l in (ROOT / "data/s7_track3/track3.jsonl").read_text(encoding="utf-8").splitlines())}
    gt = {p["page_id"]: p for p in json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))}
    values = lambda q: [r[gt[q["doc_id"]]["columns"].index(q["column"])] for r in gt[q["doc_id"]]["row_data"]]  # noqa: E731
    unique = {k for k, q in ref.items() if values(q).count(q["reference"]) == 1}  # post hoc: a wrong row cannot be scored as correct
    arms, out = {}, {"summary": {}, "pairs": {}, "verdicts": {}, "n_unique_answer": len(unique)}
    for ret in ("e5h", "gold"):
        for c in T3_CONDS:
            recs = load(f"t3_{c}_{ret}_{placement}_{gen}_m48{suffix}")
            if len(recs) != len(ref):
                continue
            rows = {}
            for r in recs:
                g = fold_digits(ref[r["query_id"]]["reference"])
                raw = fold_digits(r["raw"])
                rows[r["query_id"]] = {"em": compute_exact_match(raw, g) / 100, "f1": compute_semantic_f1(raw, g) / 100,
                                       "abst": float(r["abstained"]), "r1": r["retrieval"]["r1"] if r["retrieval"] else None}
            arms[(c, ret)] = rows
            s = {"n": len(rows), **{k: round(st.mean(v[k] for v in rows.values()), 6) for k in ("em", "f1", "abst")}}
            s["em_ci_page"] = cluster_ci([v["em"] for v in rows.values()], [ref[k]["doc_id"] for k in rows])
            s["em_after_verifier"] = round(st.mean(v["em"] * (1 - v["abst"]) for v in rows.values()), 6)
            if ret == "e5h":
                s["r1"] = round(st.mean(v["r1"] for v in rows.values()), 6)
            for col in sorted({q["column"] for q in ref.values()}):
                s[f"em__{col}"] = round(st.mean(v["em"] for k, v in rows.items() if ref[k]["column"] == col), 6)
            s["correct_unique_answer"] = round(sum(v["em"] for k, v in rows.items() if k in unique))
            out["summary"][f"{c}_{ret}"] = s
    for ret in ("e5h", "gold"):
        for a, b in (("A", "B"), ("L", "B"), ("A", "L"), ("A", "S"), ("L", "S"), ("B", "O"), ("S", "SL"),
                     ("L", "L11"), ("A11", "L11"), ("B", "L11"), ("L11", "S"), ("SF", "S"), ("SF", "SR"), ("SR", "S"), ("L11", "L11x2"),
                     ("Ld", "L11d"), ("A11d", "L11d"), ("Bd", "L11d"), ("Ld", "Bd"), ("L11d", "SLd"), ("SLFd", "SLd"), ("SLd", "SL"),
                     ("BX", "L11"), ("B", "BX"), ("A", "BX"), ("L", "BX"), ("A11", "BX"), ("BX", "S"), ("BXd", "L11d"), ("BXd", "SLd"),
                     ("L11", "C"), ("C", "S"), ("SF", "C"), ("BX", "C"), ("L11d", "Cd"), ("Cd", "SLd")):
            if (a, ret) in arms and (b, ret) in arms:
                x, y = arms[(a, ret)], arms[(b, ret)]
                ids, p = sorted(x), {}
                pages = [ref[i]["doc_id"] for i in ids]
                for k in ("em", "f1"):
                    d = [y[i][k] - x[i][k] for i in ids]
                    p[f"d_{k}"], p[f"d_{k}_ci_page"] = round(st.mean(d), 6), cluster_ci(d, pages)
                rest = [i for i in ids if ref[i]["doc_id"] not in ("khatian_synthetic_01", "khatian_synthetic_09")]  # pages seen when --psm 11 was chosen
                p["d_em_13_unseen_pages"] = round(st.mean(y[i]["em"] - x[i]["em"] for i in rest), 6)
                p["b_only"] = sum(y[i]["em"] > x[i]["em"] for i in ids)
                p["a_only"] = sum(x[i]["em"] > y[i]["em"] for i in ids)
                p["mcnemar_p"] = round(mcnemar_exact(p["a_only"], p["b_only"]), 6)
                p["page_p"] = round(signflip_exact([y[i]["em"] - x[i]["em"] for i in ids], pages), 6)
                # post hoc for every pair except S vs SF, where the split was registered (H9)
                groups = {**{c: [i for i in ids if ref[i]["column"] == c] for c in sorted({q["column"] for q in ref.values()})},
                          "not_rent": [i for i in ids if ref[i]["column"] != RENT], "unique_answer": [i for i in ids if i in unique],
                          "unique_answer_not_rent": [i for i in ids if i in unique and ref[i]["column"] != RENT]}
                p["by_column"] = {g: split_counts([(x[i]["em"], y[i]["em"], ref[i]["doc_id"]) for i in v]) for g, v in groups.items()}
                out["pairs"][f"{b}_vs_{a}_{ret}"] = p
    for fam in ({"H7": "B_vs_A_e5h", "H7b": "B_vs_L_e5h"}, {"H8": "L11_vs_L_e5h", "H8b": "L11_vs_A11_e5h"}):
        fam = {h: out["pairs"].get(k) for h, k in fam.items()}
        if not all(fam.values()):
            continue
        adj = holm({h: v["mcnemar_p"] for h, v in fam.items()})
        for h, v in fam.items():
            out["verdicts"][h] = {"delta_em": v["d_em"], "p_holm": adj[h], "supported": v["d_em"] >= 0.03 and adj[h] < 0.05,
                                  "opposite": v["d_em"] <= -0.03 and adj[h] < 0.05}
    h9 = out["pairs"].get("S_vs_SF_e5h", {}).get("by_column", {}).get("not_rent")
    if h9:  # amendment 2026-12-16: the 83 questions outside the rent column, family of one
        out["verdicts"]["H9"] = {"delta_em": h9["d_em"], "p_holm": h9["mcnemar_p"], "supported": h9["d_em"] >= 0.03 and h9["mcnemar_p"] < 0.05,
                                 "opposite": h9["d_em"] <= -0.03 and h9["mcnemar_p"] < 0.05}
    return out


def track3_presence():
    """Post hoc: how many Track-3 questions have both lookup numbers, and the answer, anywhere in the parsed gold page."""
    norm = lambda t: re.sub(r"\s+", " ", fold_digits(unicodedata.normalize("NFC", t)))  # noqa: E731
    qs = [json.loads(l) for l in (ROOT / "data/s7_track3/track3.jsonl").read_text(encoding="utf-8").splitlines()]
    gt = {p["page_id"]: p for p in json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))}
    o, out = oracle_pages(), {}
    for c in T3_CONDS:
        if c != "O" and not (RR / "parse" / c).exists():
            continue
        k = v = both = 0
        for q in qs:
            page = norm(o[q["doc_id"]] if c == "O" else (RR / "parse" / c / f"{q['doc_id']}.md").read_text(encoding="utf-8"))
            words = set(re.split(r"[^\w]+", page))
            kk = all(norm(x) in words for x in gt[q["doc_id"]]["row_data"][q["row"]][:2])
            vv = norm(q["reference"]) in page
            k, v, both = k + kk, v + vv, both + (kk and vv)
        out[c] = {"n": len(qs), "both_keys": k, "answer": v, "keys_and_answer": both}
    return out


def track3_errors():
    """Post hoc: each raw Track-3 answer (NFC, digits folded, whitespace collapsed) goes to the first class that fits:
    correct = equals the reference; refusal = the harness's raw_refusal flag; other_row = equals the asked column's value in another row
    of the gold page; other_column = equals any other cell of that page's table; else other (misread, partial or invented text).
    echoes_key is a sub-count of other_column: the answer is one of the two lookup numbers in the question."""
    norm = lambda t: " ".join(fold_digits(unicodedata.normalize("NFC", t)).split())  # noqa: E731
    qs = {q["query_id"]: q for q in (json.loads(l) for l in (ROOT / "data/s7_track3/track3.jsonl").read_text(encoding="utf-8").splitlines())}
    gt = {p["page_id"]: p for p in json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))}
    out = {}
    for f in sorted(QA.glob("t3_*_m48*.jsonl")):
        recs = load(f.stem)
        if len(recs) != len(qs):
            continue
        k = dict.fromkeys(("correct", "refusal", "other_row", "other_column", "other", "echoes_key"), 0)
        for r in recs:
            q = qs[r["query_id"]]
            page, raw = gt[q["doc_id"]], norm(r["raw"])
            col = page["columns"].index(q["column"])
            k["correct" if raw == norm(q["reference"]) else "refusal" if r["raw_refusal"] else
              "other_row" if raw in {norm(x[col]) for x in page["row_data"]} else
              "other_column" if raw in {norm(y) for x in page["row_data"] for y in x} else "other"] += 1
            k["echoes_key"] += raw in {norm(x) for x in page["row_data"][q["row"]][:2]}
        out[f.stem] = k
    return out


def nfc_arm():
    """Post-hoc arm NFC: O's rent answers on Track-3, and the Track-2 parser differences, with and without normalisation."""
    out = {"track3": track3(suffix="_nfc"), "rent_cut_after_pa": {}, "track2": {}}
    for ret in ("gold", "e5h"):
        for sfx in ("", "_nfc"):
            recs = [r for r in load(f"t3_O_{ret}_RES_1.5b_m48{sfx}") if r["qtype"] == "বার্ষিক খাজনা"]
            if recs:
                out["rent_cut_after_pa"][f"{ret}{sfx}"] = {"n": len(recs), "cut": sum(r["raw"].rstrip().endswith(" \u09aa") for r in recs)}
    for a, b in (("A", "B"), ("L", "B")):
        for key in ("em", "f1"):
            p = paired(f"t2_{a}_e5h_RES_1.5b_nfc", f"t2_{b}_e5h_RES_1.5b_nfc", key)
            if p:
                out["track2"][f"{b}_vs_{a}_{key}"] = p
    for c in ("A", "L", "B", "O"):
        x = {r["query_id"]: r for r in load(f"t2_{c}_e5h_RES_1.5b")}
        y = {r["query_id"]: r for r in load(f"t2_{c}_e5h_RES_1.5b_nfc")}
        if y and set(x) == set(y):
            out["track2"][f"changed_{c}"] = {"n": len(y), "raw_differs": sum(x[i]["raw"] != y[i]["raw"] for i in y),
                                             "ranking_differs": sum(x[i]["retrieval"]["top10"] != y[i]["retrieval"]["top10"] for i in y)}
    return out


def exploratory(S):
    E = {}
    if (RR / "ref_tokens.json").exists():
        E["attainability"] = attainability()
    if (ROOT / "data/s7_track3/track3.jsonl").exists():
        E["track3"] = track3()
        E["track3_fresh_generator"] = track3("P2")  # robustness, not the registered verdict
        E["track3_3b"] = track3(gen="3b")  # exploratory generator-size check
        E["track3_presence"] = track3_presence()
        E["track3_errors"] = track3_errors()
        E["nfc_arm"] = nfc_arm()
        E["psm11_track2"] = {f"{b}_vs_{a}_{k}": paired(f"t2_{a}_e5h_RES_1.5b", f"t2_{b}_e5h_RES_1.5b", k)  # post hoc
                             for a, b in (("A", "A11"), ("L", "L11")) for k in ("em", "f1", "f1_raw")}
    # per-partition / per-language breakdowns for the main Track-2 runs
    for name in ("t2_A_e5h_RES_1.5b", "t2_L_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b", "t2_O_e5h_RES_1.5b", "t2_G_e5h_RES_1.5b",
                 "t2_S_e5h_RES_1.5b", "t2_S_gold_RES_1.5b", "t2_O_gold_RES_1.5b", "t2_A11_e5h_RES_1.5b", "t2_L11_e5h_RES_1.5b", "t2_B4k_e5h_RES_1.5b", "t2_B4k_gold_RES_1.5b",
                 "t2_P5_e5h_RES_3b", "t2_A_gold_RES_1.5b", "t2_L_gold_RES_1.5b", "t2_B_gold_RES_1.5b"):
        recs = load(name)
        if not recs:
            continue
        src = {"bafco": [r for r in recs if r.get("partition") != "khatian_synthetic"],
               "khatian": [r for r in recs if r.get("partition") == "khatian_synthetic"]}
        for lang in ("Bangla", "Code-Mixed", "English"):
            src[f"lang_{lang}"] = [r for r in recs if r.get("language") == lang]
        E[f"breakdown__{name}"] = {k: sub_summary(v) for k, v in src.items() if v}
    # paired comparisons restricted to BaFCo / Khatian answerable queries
    for a, b in [("t2_A_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b"), ("t2_L_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b"),
                 ("t2_A_e5h_RES_1.5b", "t2_G_e5h_RES_1.5b"), ("t2_G_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b"),
                 ("t1_A_e5h_RES_1.5b", "t1_G_e5h_RES_1.5b"), ("t2_A_gold_RES_1.5b", "t2_B_gold_RES_1.5b"),
                 ("t2_A_bm25_RES_1.5b", "t2_A_e5h_RES_1.5b"), ("t2_A_e5h_RES_1.5b", "t2_S_e5h_RES_1.5b"),
                 ("t2_L_e5h_RES_1.5b", "t2_S_e5h_RES_1.5b"), ("t2_A_gold_RES_1.5b", "t2_S_gold_RES_1.5b"),
                 ("t2_L_gold_RES_1.5b", "t2_S_gold_RES_1.5b"), ("t1_A_e5h_RES_1.5b", "t1_S_e5h_RES_1.5b"),
                 ("t2_L_e5h_RES_1.5b", "t2_L11_e5h_RES_1.5b"), ("t2_A11_e5h_RES_1.5b", "t2_L11_e5h_RES_1.5b"),
                 ("t2_B_e5h_RES_1.5b", "t2_L11_e5h_RES_1.5b"), ("t2_B_e5h_RES_1.5b", "t2_B4k_e5h_RES_1.5b"), ("t2_B_gold_RES_1.5b", "t2_B4k_gold_RES_1.5b")]:
        r = paired(a, b)
        if r:
            E[f"pair__{b}__minus__{a}"] = r
    # Track-1 without answer-in-query items
    for name in ("t1_A_e5h_RES_1.5b", "t1_L_e5h_RES_1.5b", "t1_B_e5h_RES_1.5b", "t1_O_e5h_RES_1.5b", "t1_P5_e5h_RES_1.5b",
                 "t1_G_e5h_RES_1.5b", "t1_P5_e5h_RES_3b"):
        recs = load(name)
        if recs:
            E[f"t1_aiq_split__{name}"] = {"answer_in_query": sub_summary([r for r in recs if r.get("answer_in_query")]),
                                          "clean": sub_summary([r for r in recs if not r.get("answer_in_query")])}
    # P5 corpus equals B (classifier routed every scan to the GPU): records must match one for one
    for t in ("t1", "t2"):
        a, b = load(f"{t}_P5_e5h_RES_1.5b"), load(f"{t}_B_e5h_RES_1.5b")
        if a and b:
            bb = {r["query_id"]: r for r in b}
            same = sum(1 for r in a if r["query_id"] in bb and r["raw"] == bb[r["query_id"]]["raw"]
                       and r["retrieval"]["top10"] == bb[r["query_id"]]["retrieval"]["top10"])
            E[f"determinism__{t}_P5_vs_B"] = {"n": len(a), "identical_raw_and_ranking": same}
    # classifier routing vs document class
    f = RR / "ingest_P5.jsonl"
    if f.exists():
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        conf = {}
        for r in recs:
            k = f"{r['label']}->{r.get('route')}"
            conf[k] = conf.get(k, 0) + 1
        E["classifier_routing_P5"] = {"counts": conf, "mean_ms": round(st.mean(r.get("classifier_ms", 0) for r in recs), 3),
                                      "max_ms": round(max(r.get("classifier_ms", 0) for r in recs), 3)}
    g = RR / "routes_grid.json"
    if g.exists():
        G = json.loads(g.read_text(encoding="utf-8"))
        conf = {}
        for pid, rt in G["route"].items():
            k = f"{G['features'][pid]['label']}->{rt}"
            conf[k] = conf.get(k, 0) + 1
        E["X1_grid_routing"] = {"counts": conf, "composed_total_wall_s": G["composed_total_wall_s"],
                                "composed_throughput_ppm": G["composed_throughput_ppm"], "note": G["note"]}
    # Florence-2 truncation at the 1024-token cap
    f = RR / "ingest_P3.jsonl"
    if f.exists():
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        cap = [r for r in recs if r.get("n_tokens", 0) >= 1024]
        E["florence_token_cap"] = {"pages": len(recs), "at_cap": len(cap),
                                   "at_cap_by_label": {l: sum(1 for r in cap if r["label"] == l) for l in {r["label"] for r in recs}},
                                   "vlm_s_median": round(st.median(r["vlm_s"] for r in recs if "vlm_s" in r), 2),
                                   "crop_ocr_s_median": round(st.median(r["crop_ocr_s"] for r in recs if "crop_ocr_s" in r), 2)}
    # latency repeats on the 20-query subset: per placement, median of per-repeat medians and spread
    rep = {}
    for pl in ("RES", "P0", "P1", "P2"):
        meds = []
        for k in range(1, 6):
            recs = load(f"t1_P5_e5h_{pl}_1.5b_lat20_r{k}")
            if recs:
                meds.append(st.median(r["lat_ms"]["e2e"] for r in recs))
        if meds:
            rep[pl] = {"repeats": len(meds), "per_repeat_median_ms": [round(m, 1) for m in meds],
                       "median_of_medians_ms": round(st.median(meds), 1),
                       "cv_of_medians": round(st.pstdev(meds) / st.mean(meds), 6) if len(meds) > 1 else None}
    if rep:
        E["latency_repeats_lat20"] = rep
    E["gpu_memory_counters"] = counters_rise()
    for c in ("A", "L", "B", "O", "B4k", "S"):
        fb = failure_breakdown(c)
        if fb:
            E[f"failure_breakdown__{c}"] = fb
    return E


# ---------------------------------------------------------------- verdicts
def ingest(policy):
    f = RR / f"ingest_{policy}_summary.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def verdicts(S, struct):
    V = {}
    # H1 / H1b (family F-parse)
    p1 = paired("t2_A_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b")
    p1b = paired("t2_L_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b")
    if p1 and p1b:
        adj = holm({"H1": p1["mcnemar_p"], "H1b": p1b["mcnemar_p"]})
        for h, p, base in (("H1", p1, "A"), ("H1b", p1b, "L")):
            dteds = struct.get(f"delta_khatian_teds_B_minus_{base}", {}).get("delta")
            ok = dteds is not None and dteds >= 0.15 and 100 * p["delta"] >= 3.0 and adj[h] < 0.05
            V[h] = {"rule": f"dTEDS(Khatian) >= 0.15 and dEM >= +3.0 pts and Holm McNemar p < .05 (B vs {base})",
                    "dTEDS": dteds, "dEM_pts": round(100 * p["delta"], 2), "dEM_ci_pts": [None if x is None else round(100 * x, 2) for x in p["delta_ci"]],
                    "mcnemar_p": p["mcnemar_p"], "holm_p": adj[h], "verdict": "supported" if ok else "not supported"}
    # H2 (H_gating re-test)
    i2, i5 = ingest("P2"), ingest("P5")
    pe = paired("t2_P5_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b")  # P2 corpus = B on all pages
    pf = paired("t2_P5_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b", key="f1")
    if i2 and i5 and pe and pf:
        p5 = [json.loads(l) for l in (RR / "ingest_P5.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        clf = st.mean(r.get("classifier_ms", 0) for r in p5)
        ratio = i2["total_wall_s"] / i5["total_wall_s"]
        conds = {"speedup>=3": ratio >= 3.0, "dEM<=2pts": 100 * pe["delta"] <= 2.0, "dF1<=2pts": 100 * pf["delta"] <= 2.0,
                 "P5 OOM=0": i5["oom"] == 0, "classifier<=25ms": clf <= 25}
        V["H2"] = {"speedup": round(ratio, 3), "EM_P2_minus_P5_pts": round(100 * pe["delta"], 2),
                   "F1_P2_minus_P5_pts": round(100 * pf["delta"], 2), "classifier_mean_ms": round(clf, 2),
                   "conditions": conds, "verdict": "supported" if all(conds.values()) else "falsified"}
    # H3 placement latency (family F-lat)
    res = {r["query_id"]: r["lat_ms"]["e2e"] for r in load("t1_P5_e5h_RES_1.5b")}
    ps, eff = {}, {}
    for pl in ("P0", "P1", "P2"):
        o = {r["query_id"]: r["lat_ms"]["e2e"] for r in load(f"t1_P5_e5h_{pl}_1.5b")}
        ids = sorted(set(res) & set(o))
        if len(ids) >= 10:
            ps[pl] = wilcoxon_less([res[i] for i in ids], [o[i] for i in ids])
            eff[pl] = {"n": len(ids), "median_res_ms": round(st.median(res[i] for i in ids), 1),
                       "median_other_ms": round(st.median(o[i] for i in ids), 1),
                       "median_ratio": round(st.median(o[i] / res[i] for i in ids), 3)}
    if len(ps) == 3:
        adj = holm(ps)
        V["H3"] = {"comparisons": {k: {**eff[k], "p": ps[k], "holm_p": adj[k]} for k in ps},
                   "verdict": "supported" if all(v < 0.05 for v in adj.values()) else "not supported"}
    # H4 abstention transfer
    s = S.get("t2_P5_e5h_RES_1.5b")
    if s and "abstention" in s:
        V["H4"] = {"precision": s["abstention"]["precision"], "ci": s["abstention"]["precision_ci"], "threshold": 0.85,
                   "verdict": "supported" if (s["abstention"]["precision"] or 0) >= 0.85 else "not supported"}
    # H5 generator size
    p5 = paired("t2_P5_e5h_RES_1.5b", "t2_P5_e5h_RES_3b")
    if p5:
        V["H5"] = {**p5, "verdict": "supported" if p5["delta"] > 0 and p5["mcnemar_p"] < 0.05 else "not supported"}
    # H6 memory safety
    peaks = {k: v["nvml_peak_mb"] for k, v in S.items() if v}
    peaks.update({f"ingest_{p}": ingest(p)["nvml_peak_mb"] for p in ("P0", "P2", "P3", "P5") if ingest(p)})
    ooms = sum(v["oom"] for v in S.values() if v) + sum(ingest(p)["oom"] for p in ("P0", "P2", "P3", "P5") if ingest(p))
    probe = RR / "coresidency_probe.json"
    V["H6"] = {"max_peak_mb": max(peaks.values()) if peaks else None, "ooms": ooms,
               "probe": json.loads(probe.read_text(encoding="utf-8")) if probe.exists() else None,
               "verdict": "supported" if peaks and max(peaks.values()) <= 4096 and ooms == 0 else "not supported"}
    return V


def main():
    AN.mkdir(parents=True, exist_ok=True)
    S = {f.stem: summarize(f.stem) for f in sorted(QA.glob("*.jsonl")) if not f.name.startswith("t5_")}  # Track-5 is scored only by realforms.py (R.7b)
    (AN / "qa_summaries.json").write_text(json.dumps(S, ensure_ascii=False, indent=2), encoding="utf-8")
    struct = structure()
    (AN / "structure.json").write_text(json.dumps(struct, ensure_ascii=False, indent=2), encoding="utf-8")
    pairs = {}
    for a, b in [("t2_A_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b"), ("t2_L_e5h_RES_1.5b", "t2_B_e5h_RES_1.5b"),
                 ("t2_A_e5h_RES_1.5b", "t2_L_e5h_RES_1.5b"), ("t2_P5_e5h_RES_1.5b", "t2_O_e5h_RES_1.5b"),
                 ("t2_A_gold_RES_1.5b", "t2_B_gold_RES_1.5b"), ("t2_A_gold_RES_1.5b", "t2_L_gold_RES_1.5b"),
                 ("t2_P5_bm25_RES_1.5b", "t2_P5_e5h_RES_1.5b"), ("t2_P5_e5h_RES_1.5b", "t2_P5_e5h_RES_3b"),
                 ("t1_A_e5h_RES_1.5b", "t1_B_e5h_RES_1.5b")]:
        r = paired(a, b)
        if r:
            pairs[f"{b}__minus__{a}"] = r
    (AN / "paired.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    t2 = load("t2_P5_e5h_RES_1.5b")
    if t2:
        (AN / "crossfit_tau.json").write_text(json.dumps(crossfit_tau(t2), indent=2), encoding="utf-8")
    (AN / "exploratory.json").write_text(json.dumps(exploratory(S), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    V = verdicts(S, struct)
    (AN / "verdicts.json").write_text(json.dumps(V, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v.get("verdict") for k, v in V.items()}, indent=1))


def selftest():
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9
    assert mcnemar_exact(3, 3) == 1.0
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == {"a": 0.03, "c": 0.06, "b": 0.06}, h
    lo, hi = boot_mean_ci([0.0] * 50 + [1.0] * 50, reps=2000)
    assert lo < 0.5 < hi
    x = [1.0 + 0.01 * i for i in range(30)]
    assert wilcoxon_less(x, [v + 1 for v in x]) < 0.001
    recs = [{"answerable": i % 2 == 0, "raw_refusal": False, "min_entail": 0.9 if i % 2 == 0 else 0.1, "abstained": i % 2 == 1}
            for i in range(60)]
    m = abst_metrics(recs)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert abst_metrics(recs, tau=0.95)["fp"] == 30
    assert abst_metrics(recs, tau=0.0)["tp"] == 30  # p=0.1 < 0.30 floor still abstains at tau=0
    cf = crossfit_tau(recs, seeds=range(2))
    assert cf["precision_mean"] == 1.0, cf
    assert abs(f_beta(1.0, 0.5) - 0.8333) < 1e-3
    assert approx_substring("abc", "xxabcxx")[0] == 1.0
    assert abs(approx_substring("abcd", "zzabxdzz")[0] - 0.75) < 1e-9
    assert approx_substring("abc", "")[0] == 0.0
    assert fold_digits("১০ টাকা 75") == "10 টাকা 75"
    lo, hi = cluster_ci([1.0] * 8 + [0.0] * 8, ["p1"] * 8 + ["p2"] * 8, reps=2000)
    assert (lo, hi) == (0.0, 1.0)  # two pages: resampling pages must reach both extremes
    assert index_token("Form 1424 এ কী?", "ফরম 1424 |") and not index_token("Form 1424 এ কী?", "14245")
    assert index_token("Record 09?", "OWNER_09_01") and not index_token("ফরম নং 7 কী", "x 71")
    c = split_counts([(0, 1, "p"), (0, 1, "q"), (1, 0, "q"), (1, 1, "p")])
    assert (c["b_only"], c["a_only"], c["a_correct"], c["b_correct"], c["d_em"]) == (2, 1, 2, 3, 0.25)
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    selftest() if ap.parse_args().selftest else main()
