"""Numbers quoted in the text of paper_vjai_v2 that no table carries. All are read from the run records. Writes results/rerun/analysis/misc.json."""
import json
import re
import statistics as st
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "results/rerun"
jl = lambda p: [json.loads(x) for x in (ROOT / p).read_text(encoding="utf-8").splitlines()]  # noqa: E731
sp = lambda t: re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))  # noqa: E731
page = lambda c, p: (RR / "parse" / c / f"{p}.md").read_text(encoding="utf-8")  # noqa: E731
PRE = re.compile("[\u09dc\u09dd\u09df]")
out = {}

gt = json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))
i = gt[0]["columns"].index("অংশ / হিস্যা")
out["share_rows"] = {"rows": sum(len(p["row_data"]) for p in gt),
                     "verbatim_A11": sum(sp(r[i]) in sp(page("A11", p["page_id"])) for p in gt for r in p["row_data"])}

t1, t2 = jl("data/s3_queries/extended.jsonl"), jl("data/s6_queries/annotated_track2.jsonl")
out["one_part_letters"] = {"track1": sum(bool(PRE.search(q["query"])) for q in t1), "track2": sum(bool(PRE.search(q["query_bn"])) for q in t2),
                           "track3": sum(bool(PRE.search(q["query"])) for q in jl("data/s7_track3/track3.jsonl")),
                           "ocr_khatian_pages": sum(bool(PRE.search(page(c, p["page_id"]))) for c in ("A", "L", "B", "A11", "L11", "S") for p in gt)}

pages = [p.stem for p in (RR / "parse/L").glob("*.md")]
out["median_chars"] = {c: st.median(len(page(c, p)) for p in pages) for c in ("A", "L", "B")}

# share questions on Khatian pages whose raw answer contains a share ("n আনা")
ids = {q["query_id"] for q in t2 if q["question_type"] != "unanswerable" and str(q["doc_id"]).startswith("khatian") and "আনা" in q["reference_answer_bn"]}
out["share_questions"] = {"n": len(ids), **{c: sum("আনা" in r["raw"] for r in jl(f"results/rerun/qa/t2_{c}_e5h_RES_1.5b.jsonl") if r["query_id"] in ids)
                                            for c in ("A", "L", "A11", "L11")}}

arm = {p: jl(f"results/rerun/qa/t1_P5_e5h_{p}_1.5b.jsonl") for p in ("RES", "P2", "P0", "P1")}
out["prompt_cache"] = {"load_mean_s_P2": round(st.mean(r["lat_ms"]["load"] for r in arm["P2"]) / 1000, 2),
                       "answers_differ_RES_P2": sum(a["raw"] != b["raw"] for a, b in zip(sorted(arm["RES"], key=lambda r: r["query_id"]), sorted(arm["P2"], key=lambda r: r["query_id"])))}
for p in ("RES", "P2"):
    g = {True: [], False: []}
    for a, b in zip(arm[p], arm[p][1:]):
        g[a["retrieval"]["top10"][0] == b["retrieval"]["top10"][0]].append(b["lat_ms"]["gen"] / 1000)
    out["prompt_cache"][p] = {"same_top_page_s": round(st.median(g[True]), 2), "other_page_s": round(st.median(g[False]), 2), "n_same": len(g[True])}

s = jl("results/rerun/surya_local_cuda_fp32.jsonl")
kg = json.loads((RR / "kaggle_surya/surya_lines.json").read_text(encoding="utf-8"))
same = [r["page_id"] for r in s if [x["text"] for x in r["lines"]] == [x["text"] for x in kg[r["page_id"]]["lines"]]]
out["surya_laptop"] = {"pages": len(s), "median_s": round(st.median(r["s"] for r in s), 2), "total_min": round((sum(r["s"] for r in s) + s[0]["env"]["load_s"]) / 60, 2),
                       "same_text": len(same), "same_text_khatian": sum(p.startswith("khatian") for p in same),
                       "probe_default_precision_lines": sum(len(r.get("lines", [])) for r in jl("results/rerun/surya_local_cuda_probe.jsonl"))}
d = jl("results/rerun/surya_local_cuda_detfp32.jsonl")
sl = {r["page_id"]: [x["text"] for x in r["lines"]] for r in s}
same = [r["page_id"] for r in d if [x["text"] for x in r["lines"]] == sl[r["page_id"]]]
out["surya_laptop_detfp32"] = {"pages": len(d), "median_s": round(st.median(r["s"] for r in d), 2), "total_min": round((sum(r["s"] for r in d) + d[0]["env"]["load_s"]) / 60, 2),
                               "same_text_as_full_precision": len(same), "same_text_khatian": sum(p.startswith("khatian") for p in same)}
steps = json.loads((RR / "analysis/exploratory.json").read_text(encoding="utf-8"))["gpu_memory_counters"]["steps"]  # needs rerun_analysis.py first
out["surya_shared_mb"] = {x["step"].split("--stage 2 --")[1]: x for x in steps if x["step"].startswith("surya_local")}
med = lambda f: round(st.median(r["lat_ms"]["e2e"] for r in jl(f"results/rerun/qa/{f}.jsonl")) / 1000, 2)  # noqa: E731
out["e2e_median_s"] = {f: med(f) for f in ("t3_S_e5h_RES_1.5b_m48", "t3_S_e5h_RES_3b_m48", "t2_P5_e5h_RES_3b", "t2_P5_e5h_RES_1.5b")}

# Track-2 answerable queries split into real (BaFCo) and synthetic (Khatian) pages: correct answers, F1, paired counts
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis"))
from rerun_analysis import boot_mean_ci, mcnemar_exact  # noqa: E402
real = lambda r: "bafco" if not str(r["doc_id"]).startswith("khatian") else "khatian"  # noqa: E731
T = {f"{c}_{a}": {r["query_id"]: r for r in jl(f"results/rerun/qa/t2_{c}_{a}.jsonl") if r["answerable"]}
     for c in "ALBOSG" for a in ("e5h_RES_1.5b", "gold_RES_1.5b", "gold_RES_1.5b_m96") if (RR / f"qa/t2_{c}_{a}.jsonl").exists()}
out["t2_by_page_type"] = {}
for k, rs in T.items():
    for g in ("bafco", "khatian"):
        x = [r for r in rs.values() if real(r) == g]
        out["t2_by_page_type"].setdefault(k, {})[g] = {"n": len(x), "correct": sum(r["em"] for r in x), "f1": st.mean(r["f1"] for r in x),
                                                      **({"top1": sum(r["retrieval"]["r1"] for r in x)} if x[0]["retrieval"] else {})}
out["t2_pairs"] = {}
for a, b, arm2 in [("A", "S", "gold_RES_1.5b"), ("L", "S", "gold_RES_1.5b"), ("A", "B", "gold_RES_1.5b"), ("L", "B", "gold_RES_1.5b"),
                   ("A", "S", "gold_RES_1.5b_m96"), ("L", "S", "gold_RES_1.5b_m96"), ("A", "B", "gold_RES_1.5b_m96"), ("L", "B", "gold_RES_1.5b_m96"),
                   ("A", "S", "e5h_RES_1.5b"), ("L", "S", "e5h_RES_1.5b"), ("A", "G", "e5h_RES_1.5b")]:
    x, y = T[f"{a}_{arm2}"], T[f"{b}_{arm2}"]
    for g in ("all", "bafco", "khatian"):
        q = [i for i in x if g in ("all", real(x[i]))]
        w, l, d = sum(y[i]["em"] > x[i]["em"] for i in q), sum(y[i]["em"] < x[i]["em"] for i in q), [y[i]["f1"] - x[i]["f1"] for i in q]
        out["t2_pairs"][f"{b}-{a}/{arm2}/{g}".replace("/", "__")] = {"gained": w, "lost": l, "p": mcnemar_exact(l, w), "d_f1": st.mean(d), "d_f1_ci": boot_mean_ci(d)}

# Track-1 (hybrid): correct answers on real and synthetic pages, with and without questions that contain their own answer
D = {c: {r["query_id"]: r for r in jl(f"results/rerun/qa/t1_{c}_e5h_RES_1.5b.jsonl")} for c in "ALBSOG"}
sel = {"all": lambda r: True, "answer_in_question": lambda r: r["answer_in_query"], "bafco_clean": lambda r: real(r) == "bafco" and not r["answer_in_query"],
       "bafco": lambda r: real(r) == "bafco", "khatian": lambda r: real(r) == "khatian"}
out["t1_by_page_type"] = {g: {"n": sum(map(f, D["A"].values())), **{c: sum(r["em"] for r in d.values() if f(r)) for c, d in D.items()}} for g, f in sel.items()}
k = [i for i, r in D["A"].items() if real(r) == "khatian"]
w, l = sum(D["S"][i]["em"] > D["A"][i]["em"] for i in k), sum(D["S"][i]["em"] < D["A"][i]["em"] for i in k)
out["t1_by_page_type"]["S-A_khatian"] = {"gained": w, "lost": l, "p": mcnemar_exact(l, w)}

assert out["share_questions"]["n"] and len(pages) == 75 and len(t1) == 100 and len(t2) == 300
(RR / "analysis/misc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
