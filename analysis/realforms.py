"""Track-5, real-form questions (amendment R.7): python analysis/realforms.py [--selftest]
Score: token F1 of the raw answer against every accepted reference (both annotators), digits folded, in points 0-100.
Primary set: questions whose two annotators agree (F1 between their answers >= 50). Pages are the unit of every test and interval."""
import json, re, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]
from rerun_analysis import cluster_ci, signflip_exact  # noqa: E402
from zerocloud.eval.qa_harness import compute_exact_match, compute_semantic_f1  # noqa: E402

QA, OUT = ROOT / "results/rerun/qa", ROOT / "results/rerun/analysis/realforms.json"
FOLD = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
MIN_EFFECT, ALPHA = 5.0, 0.05
PRIMARY = ("t5_SF_e5h_RES_1.5b_m96_nfc", "t5_S_e5h_RES_1.5b_m96_nfc")  # registered rule: second minus first


def score(ans, refs):
    a = ans.translate(FOLD)
    return max(compute_semantic_f1(a, r.translate(FOLD)) for r in refs), max(compute_exact_match(a, r.translate(FOLD)) for r in refs)


def compare(x, y, qs, ids):
    d = [y[i] - x[i] for i in ids]
    page = [qs[i]["doc_id"] for i in ids]
    return {"n": len(ids), "pages": len(set(page)), "delta": round(st.mean(d), 3), "delta_exact": st.mean(d), "ci": [round(v, 3) for v in cluster_ci(d, page)],
            "better": sum(v > 0 for v in d), "worse": sum(v < 0 for v in d), "page_p": signflip_exact([10 * v for v in d], page)}  # tenths of a point: signflip_exact rounds each value to an integer (R.7b)


def analyse(qs, runs, ret=None):
    """qs: query_id -> question record; runs: name -> {query_id: raw answer}; ret: name -> {query_id: retrieved page ids}."""
    f1 = {n: {i: score(a, qs[i]["refs"])[0] for i, a in r.items()} for n, r in runs.items()}
    em = {n: {i: score(a, qs[i]["refs"])[1] for i, a in r.items()} for n, r in runs.items()}
    sets = {"primary": [i for i in qs if qs[i].get("agree")], "all": list(qs),
            "verbatim": [i for i in qs if qs[i].get("agree") and qs[i].get("verbatim")], "table_cell": [i for i in qs if qs[i].get("agree") and qs[i].get("in_table")],
            "with_table": [i for i in qs if qs[i].get("s_has_table")],  # R.7c: forms whose S text has a Markdown table
            "primary_f1_80": [i for i in qs if qs[i].get("f1_between", 0) >= 80]}  # R.7c: stricter agreement
    res = {"n_questions": len(qs), "n_primary": len(sets["primary"]), "agreement": {
        "agree": sum(bool(q.get("agree")) for q in qs.values()), "mean_f1_between_annotators": round(st.mean(q.get("f1_between", 0) for q in qs.values()), 2),
        "agree_exact": sum(bool(q.get("refs2")) and max(compute_exact_match(q["refs2"][0].translate(FOLD), x.translate(FOLD)) for x in q["refs1"]) > 0 for q in qs.values())},
        "retrieval": {n: {"top1": round(100 * st.mean(qs[i]["doc_id"] in r[i][:1] for i in r), 1), "top2": round(100 * st.mean(qs[i]["doc_id"] in r[i][:2] for i in r), 1)} for n, r in (ret or {}).items()},
        "f1": {n: {s: round(st.mean(v[i] for i in ids), 2) for s, ids in sets.items() if ids} for n, v in f1.items()},
        "em": {n: {s: round(st.mean(v[i] for i in ids), 2) for s, ids in sets.items() if ids} for n, v in em.items()}, "pairs": {}}
    for n1 in runs:
        for n2 in runs:
            if n1 < n2 and n1.split("_")[2:] == n2.split("_")[2:]:  # same retriever, placement and generator
                res["pairs"][f"{n2} - {n1}"] = {s: compare(f1[n1], f1[n2], qs, ids) for s, ids in sets.items() if ids}
    a, b = PRIMARY
    if a in runs and b in runs:
        r = compare(f1[a], f1[b], qs, sets["primary"])
        r["verdict"] = "shown" if r["delta_exact"] >= MIN_EFFECT and r["page_p"] < ALPHA else "not shown"
        res["T5-1 S - SF, 1.5B, hybrid"] = r
    return res


def main():
    qs = {q["query_id"]: q for q in map(json.loads, open(ROOT / "data/s9_realforms/track5_merged.jsonl", encoding="utf-8"))}
    for q in qs.values():  # R.7c: does the S text of this form contain a Markdown table row?
        q["s_has_table"] = bool(re.search(r"^\s*\|.*\|\s*$", (ROOT / "results/rerun/parse/S" / f"{q['doc_id']}.md").read_text(encoding="utf-8"), re.M))
    runs, ret = {}, {}
    for p in sorted(QA.glob("t5_*.jsonl")):
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        assert len({r["query_id"] for r in recs}) == len(qs), f"{p.name} is incomplete"
        runs[p.stem] = {r["query_id"]: r.get("raw") or "" for r in recs}
        ret[p.stem] = {r["query_id"]: r.get("retrieval", {}).get("top10", []) for r in recs}
    res = analyse(qs, runs, ret)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, ensure_ascii=False, indent=1))


def selftest():
    qs = {f"q{i}": {"doc_id": f"p{i // 2}", "refs": ["ঢাকা ১২"], "agree": i != 0} for i in range(40)}
    good = {i: "ঢাকা 12" for i in qs}
    bad = {i: "চট্টগ্রাম" for i in qs}
    r = analyse(qs, {"t5_S_e5h_RES_1.5b_m96_nfc": good, "t5_SF_e5h_RES_1.5b_m96_nfc": bad})
    t = r["T5-1 S - SF, 1.5B, hybrid"]
    assert r["n_primary"] == 39 and r["f1"]["t5_S_e5h_RES_1.5b_m96_nfc"]["primary"] == 100 and t["delta"] == 100 and t["verdict"] == "shown", r
    r = analyse(qs, {"t5_S_e5h_RES_1.5b_m96_nfc": good, "t5_SF_e5h_RES_1.5b_m96_nfc": good})
    assert r["T5-1 S - SF, 1.5B, hybrid"]["verdict"] == "not shown"
    frac = compare({i: 0.0 for i in qs}, {i: 0.3 for i in qs}, qs, list(qs))  # fractional F1 differences must not round away (R.7b)
    assert frac["delta"] == 0.3 and frac["page_p"] < 0.001, frac
    edge = compare({i: 0.0 for i in qs}, {i: 4.9996 for i in qs}, qs, list(qs))  # rounds to 5.0 but is below the margin
    assert edge["delta"] == 5.0 and edge["delta_exact"] < MIN_EFFECT, edge
    print("selftest ok")


def design():
    """Counts that need no answers and no second annotator (R.7b item 6): forms whose S text has no Markdown table row."""
    qs = [json.loads(l) for l in open(ROOT / "data/s9_realforms/track5.jsonl", encoding="utf-8")]
    has = {q["doc_id"]: bool(re.search(r"^\s*\|.*\|\s*$", (ROOT / "results/rerun/parse/S" / f"{q['doc_id']}.md").read_text(encoding="utf-8"), re.M)) for q in qs}
    res = {"forms": len(has), "forms_without_table_in_S": sum(not v for v in has.values()),
           "questions_on_forms_without_table": sum(not has[q["doc_id"]] for q in qs), "questions_on_forms_with_table": sum(has[q["doc_id"]] for q in qs)}
    (OUT.parent / "t5_design.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else design() if "--design" in sys.argv else main()
