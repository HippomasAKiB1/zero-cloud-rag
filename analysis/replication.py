"""Replication (Track-4): the registered tests of docs/prereg_amendment_2026-12-13.md, section R. REP=dev|test python analysis/replication.py
Raw answer, digits folded, exact match; pages are the unit of every test and interval. `--selftest` runs on made-up records."""
import collections, json, random, re, statistics as st, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "src")]
from lookup_baseline import norm  # noqa: E402
from rerun_analysis import cluster_ci, holm, mcnemar_exact, signflip_exact  # noqa: E402
from zerocloud.eval.qa_harness import compute_exact_match  # noqa: E402

ARMS = ("L", "A11", "L11", "S", "SF", "SK", "BX", "C", "CK", "SR", "ST", "A")
CONFIRM = {"R1": ("SF", "S"), "R2": ("A11", "L11"), "R3": ("L", "L11"), "R4": ("BX", "L11"), "R5": ("L11", "C")}  # first -> second, second expected higher
SECONDARY = (("C", "CK"), ("CK", "SK"), ("SF", "SK"), ("C", "S"), ("L11", "S"), ("SF", "C"), ("BX", "C"), ("L", "S"), ("L", "C"), ("L", "BX"), ("SF", "SR"), ("SR", "S"), ("SR", "SK"), ("SF", "ST"), ("S", "ST"), ("A", "L"))
RENT, MIN_EFFECT, ALPHA = "বার্ষিক খাজনা", 5.0, 0.05


def compare(x, y, qs, ids):
    """y minus x in points over the question ids."""
    d = [y[i] - x[i] for i in ids]
    page = [qs[i]["doc_id"] for i in ids]
    g, lose = sum(v == 1 for v in d), sum(v == -1 for v in d)
    return {"n": len(ids), "pages": len(set(page)), "delta": round(100 * st.mean(d), 2), "ci": [round(100 * v, 2) for v in cluster_ci(d, page)],
            "gained": g, "lost": lose, "page_p": signflip_exact(d, page), "mcnemar_p": mcnemar_exact(g, lose)}


def verdicts(em, qs):
    ids = list(qs)
    fam = {h: compare(em[a], em[b], qs, ids) for h, (a, b) in CONFIRM.items() if a in em and b in em}
    for h, p in holm({h: r["page_p"] for h, r in fam.items()}).items():
        r = fam[h]
        r.update(pair="%s vs %s" % CONFIRM[h][::-1], holm_p=p,
                 verdict="supported" if r["delta"] >= MIN_EFFECT and p < ALPHA else "reversed" if r["delta"] <= -MIN_EFFECT and p < ALPHA else "not supported")
    return fam


def main():
    from common import OUT, PARSE_DIR, REP, REP_DATA
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]  # noqa: E731
    allq = {q["query_id"]: q for q in read(REP_DATA / "questions.jsonl")}
    meta = {p["page_id"]: p for p in json.loads((REP_DATA / "pages.json").read_text(encoding="utf-8"))}
    qs = {k: q for k, q in allq.items() if q["kind"] == "main"}
    tight = lambda s: re.sub(r"\s+", "", norm(s))  # noqa: E731
    em, loose, contains, shown_both, out = {}, {}, {}, {}, {"rep": REP, "summary": {}, "errors": {}}
    look = json.loads((OUT / "analysis" / "lookup.json").read_text(encoding="utf-8"))
    for gen, ret, tag in (("1.5b", "e5h", ""), ("1.5b", "gold", "_gold"), ("3b", "e5h", "_3b"), ("gemma2b", "e5h", "_gemma"), ("1.5b", "e5h", "_w2")):  # last two: R.6
        for c in ARMS:
            f = OUT / "qa" / f"t4_{c}_{ret}_RES_{gen}_m48_nfc{'_w2' if tag == '_w2' else ''}.jsonl"
            if not f.exists():
                continue
            recs = {r["query_id"]: r for r in read(f)}
            assert set(recs) == set(qs), (f.name, len(recs), len(qs))  # an unfinished run stops here
            assert not any("error" in r for r in recs.values()), f.name
            k = c + tag
            pages2 = {i: recs[i]["retrieval"]["top10"][:2] if ret == "e5h" else [qs[i]["doc_id"]] for i in qs}
            em[k] = {i: int(compute_exact_match(norm(recs[i]["raw"]), norm(qs[i]["reference"])) == 100) for i in qs}
            contains[k] = {i: int(f" {norm(qs[i]['reference'])} " in f" {norm(recs[i]['raw'])} ") for i in qs}  # post hoc: right value inside a longer answer
            loose[k] = {i: int(tight(recs[i]["raw"]).rstrip("।") == tight(qs[i]["reference"])) for i in qs}
            out["summary"][k] = {"em": 100 * st.mean(em[k].values()), "correct": sum(em[k].values()), "em_spaces_ignored": 100 * st.mean(loose[k].values()),
                                 "right_page_first": 100 * st.mean(pages2[i][0] == qs[i]["doc_id"] for i in qs), "right_page_top2": 100 * st.mean(qs[i]["doc_id"] in pages2[i] for i in qs),
                                 "ci": [100 * v for v in cluster_ci(list(em[k].values()), [q["doc_id"] for q in qs.values()])]}
            text = {d: unicodedata.normalize("NFC", (PARSE_DIR / c / f"{d}.md").read_text(encoding="utf-8")) for v in pages2.values() for d in v}
            seen = collections.Counter()  # what the generator was shown: the first 3,500 characters of the two pages, as in e3_query.prompt
            for i, q in qs.items():
                shown = norm("\n\n---\n\n".join(f"[{d}]\n{text[d]}" for d in pages2[i])[:3500])
                key, ref = norm(meta[q["doc_id"]]["cells"]["দাগ নং"][q["row"]]) in re.split(r"[^\w]+", shown), norm(q["reference"]) in shown
                seen.update(plot_number=key, answer=ref, both=key and ref)
                shown_both.setdefault(k, set()).update([i] if key and ref else [])
            out["summary"][k]["shown_to_generator"] = dict(seen)
            err = collections.Counter()
            for i, q in qs.items():
                raw, cells = norm(recs[i]["raw"]), meta[q["doc_id"]]["cells"]
                err["correct" if em[k][i] else "other_row" if raw in map(norm, cells[q["column"]]) else
                    "other_column" if raw in {norm(v) for vs in cells.values() for v in vs} else "other"] += 1
            out["errors"][k] = dict(err)
            out["summary"][k]["post_hoc"] = {"withheld": sum(bool(r["abstained"]) for r in recs.values()), "withheld_correct": sum(bool(recs[i]["abstained"]) and em[k][i] for i in qs),
                                             "blank": sum(not recs[i]["raw"].strip() for i in qs), "declined": sum(r["raw_refusal"] for r in recs.values()), "median_e2e_s": round(st.median(r["lat_ms"]["e2e"] for r in recs.values()) / 1000, 2)}
    for c, r in look.items():
        em[f"lookup({c})"] = {x["query_id"]: int(x["em"]) for x in r["records"]}
        out["summary"][f"lookup({c})"] = {"em": 100 * r["em"], "correct": r["correct"]}
    for k, v in em.items():
        for name, key in (("layout", "layout"), ("column", "column")):
            out["summary"][k][name] = {g: round(100 * st.mean(v[i] for i, q in qs.items() if q[key] == g), 4) for g in sorted({q[key] for q in qs.values()})}
    out["confirmatory"] = verdicts(em, qs)
    not_rent = [i for i, q in qs.items() if q["column"] != RENT]
    for name, a, b, ids in (("R6 S vs SF outside rent", "SF", "S", not_rent), ("R7 lookup(S) vs generator on S", "S", "lookup(S)", list(qs)), ("R8 SK vs S", "S", "SK", list(qs))):
        if a in em and b in em:
            r = out[name[:2]] = {"pair": name, **compare(em[a], em[b], qs, ids)}
            r["verdict"] = "supported" if r["delta"] >= MIN_EFFECT and r["page_p"] < ALPHA else "reversed" if r["delta"] <= -MIN_EFFECT and r["page_p"] < ALPHA else "not supported"
    pairs = list(CONFIRM.values()) + list(SECONDARY)
    out["secondary"] = {f"{b} vs {a}": compare(em[a], em[b], qs, list(qs)) for a, b in SECONDARY if a in em and b in em}
    for tag in ("_3b", "_gold", "_gemma", "_w2"):
        out["secondary" + tag] = {f"{b} vs {a}": compare(em[a + tag], em[b + tag], qs, list(qs)) for a, b in [*pairs, ("S", "SK")] if a + tag in em and b + tag in em}
    out["spaces_ignored"] = {f"{b} vs {a}": compare(loose[a], loose[b], qs, list(qs)) for a, b in pairs if a in loose and b in loose}
    out["outside_rent"] = {f"{b} vs {a}": compare(em[a], em[b], qs, not_rent) for a, b in pairs if a in em and b in em}
    out["by_layout"] = {f"{b} vs {a}": {t: compare(em[a], em[b], qs, [i for i, q in qs.items() if q["layout"] in t.split("+")]) for t in ("T1", "T2", "T3", "T4", "T2+T3")} for a, b in pairs if a in em and b in em}
    new = [i for i, q in qs.items() if q["layout"] != "T1"]  # post hoc: does an effect stand without the layout it was found on?
    out["without_T1"] = {f"{b}{t} vs {a}{t}": compare(em[a + t], em[b + t], qs, new) for t in ("", "_3b") for a, b in pairs if a + t in em and b + t in em}
    out["without_T1"]["lookup(S) vs S"] = compare(em["S"], em["lookup(S)"], qs, new)
    out["lookup_pairs"] = {f"lookup({c}) vs {c}{t}": compare(em[c + t], em[f"lookup({c})"], qs, list(qs)) for t in ("", "_3b") for c in ("S", "C", "L11", "L") if c + t in em}
    digits = {g: [i for i, q in qs.items() if meta[q["doc_id"]]["bengali_digits"] == b and not (t and q["layout"] == "T1")]  # post hoc (R.3); every T1 page has ASCII digits
              for g, b, t in (("ascii", False, 0), ("ascii_T2-T4", False, 1), ("bengali", True, 0))}
    out["by_digits"] = {g: {"n": len(ids), "pages": len({qs[i]["doc_id"] for i in ids}), "em": {k: round(100 * st.mean(v[i] for i in ids), 4) for k, v in em.items()},
                            "pairs": {f"{b}{t} vs {a}{t}": compare(em[a + t], em[b + t], qs, ids) for t in ("", "_3b") for a, b in pairs if a + t in em and b + t in em}} for g, ids in digits.items()}
    out["by_digits_lookup_3b"] = {g: compare(em["S_3b"], em["lookup(S)"], qs, ids) for g, ids in digits.items() if "S_3b" in em}
    if "lookup(ST)" in em:
        out["lookup_pairs"]["lookup(ST) vs lookup(S)"] = compare(em["lookup(S)"], em["lookup(ST)"], qs, list(qs))
    if "S_3b" in em:
        out["without_T1"]["lookup(S) vs S_3b"] = compare(em["S_3b"], em["lookup(S)"], qs, new)
    out["lookup_pairs"].update({f"lookup(S) vs SK{t}": compare(em["SK" + t], em["lookup(S)"], qs, list(qs)) for t in ("", "_3b") if "SK" + t in em})
    out["contains"] = {f"{b}{t} vs {a}{t}": compare(contains[a + t], contains[b + t], qs, list(qs)) for t in ("", "_3b") for a, b in pairs if a + t in contains and b + t in contains}
    out["both_shown"] = {}  # post hoc: only questions whose plot number and answer are in the text shown under both conditions
    for a, b in pairs:
        ids = [i for i in qs if i in shown_both.get(a, ()) and i in shown_both.get(b, ())]
        if ids:
            out["both_shown"][f"{b} vs {a}"] = compare(em[a], em[b], qs, ids)
    out["eight_read_as_four"] = {}  # post hoc: ASCII pages, share and rent cells with an 8 in rows whose printed plot number is found once
    for c in ("L", "S", "C"):
        n = collections.Counter()
        for d, m in meta.items():
            text = unicodedata.normalize("NFC", (PARSE_DIR / c / f"{d}.md").read_text(encoding="utf-8"))
            rows = [[x.strip() for x in ln.strip().strip("|").split("|")] for ln in text.splitlines() if ln.strip().startswith("|")]
            for i, plot in enumerate([] if m["bengali_digits"] else m["cells"]["দাগ নং"]):
                hit = [r for r in rows if plot in r]
                for col in ("অংশ / হিস্যা", RENT):
                    v = unicodedata.normalize("NFC", m["cells"][col][i])
                    if "8" in v and len(hit) == 1:
                        n.update(cells=1, exact=v in hit[0], only_error=v not in hit[0] and any(x.replace("৪", "8") == v for x in hit[0]))
        out["eight_read_as_four"][c] = dict(n)
    out["plot_number_in_parse_by_digits"] = {}
    for c in ("L", "S", "C"):
        page = {d: set(re.split(r"[^\w]+", norm((PARSE_DIR / c / f"{d}.md").read_text(encoding="utf-8")))) for d in meta}
        for g, b in (("ascii", False), ("bengali", True)):
            ok = [norm(v) in page[d] for d, m in meta.items() if m["bengali_digits"] == b for v in m["cells"]["দাগ নং"]]
            out["plot_number_in_parse_by_digits"][f"{c}_{g}"] = {"read": sum(ok), "n": len(ok)}
    for key, f in (("extra_S", OUT / "qa" / "t4x_S_e5h_RES_1.5b_m48_nfc.jsonl"), ("extra_S_w2", OUT / "qa" / "t4x_S_e5h_RES_1.5b_m48_nfc_w2.jsonl")):
        if not f.exists():
            continue
        x = read(f)
        ok = [compute_exact_match(norm(r["raw"]), norm(allq[r["query_id"]]["reference"])) == 100 for r in x if r["qtype"] == "paraphrase"]
        no = [r for r in x if r["qtype"] == "absent"]
        out[key] = {"paraphrase_em": 100 * st.mean(ok), "n": len(ok), "absent_n": len(no), "absent_generator_refuses": sum(r["raw_refusal"] for r in no), "absent_withheld_by_gate": sum(r["abstained"] for r in no)}
        main = OUT / "qa" / f"t4_S_e5h_RES_1.5b_m48_nfc{'_w2' if key.endswith('w2') else ''}.jsonl"
        if main.exists():  # R.6: answerable questions the generator itself declined
            out[key]["answerable_generator_refuses"] = sum(r["raw_refusal"] for r in read(main))
    out["by_layout_3b"] = {f"{b} vs {a}": {g: compare(em[a + "_3b"], em[b + "_3b"], qs, [i for i, q in qs.items() if q["layout"] in g.split("+")]) for g in ("T1", "T2", "T3", "T4", "T2+T3")}
                           for a, b in pairs if a + "_3b" in em and b + "_3b" in em}  # post hoc (R.5)
    if "L_3b" in em and "C_3b" in em:  # post hoc (R.5): (C - L with 3B) minus (C - L with 1.5B); gained and lost have no meaning here
        low, high = ({i: em[x][i] + em[y][i] for i in qs} for x, y in (("L_3b", "C"), ("C_3b", "L")))
        out["gain_C_over_L_3b_minus_1.5b"] = {n: {k: v for k, v in compare(low, high, qs, ids).items() if k in ("n", "pages", "delta", "ci", "page_p")} for n, ids in (("all", list(qs)), ("without_T1", new))}
    fresh = {c: OUT / "qa" / f"t4_{c}_e5h_P2_1.5b_m48_nfc.jsonl" for c in ("S", "SF")}
    if all(f.exists() for f in fresh.values()):  # R.5: generator loaded for every question
        rec = {c: {r["query_id"]: r for r in read(f)} for c, f in fresh.items()}
        assert all(set(r) == set(qs) and not any("error" in x for x in r.values()) for r in rec.values()), "fresh run unfinished"
        first = {c: {r["query_id"]: r["raw"] for r in read(OUT / "qa" / f"t4_{c}_e5h_RES_1.5b_m48_nfc.jsonl")} for c in rec}
        em2 = {c: {i: int(compute_exact_match(norm(r[i]["raw"]), norm(qs[i]["reference"])) == 100) for i in qs} for c, r in rec.items()}
        out["fresh"] = {"S vs SF": compare(em2["SF"], em2["S"], qs, list(qs)), **{c: {"em": 100 * st.mean(em2[c].values()), "correct": sum(em2[c].values()), "answers_changed": sum(rec[c][i]["raw"] != first[c][i] for i in qs), **{k: v for k, v in compare(em[c], em2[c], qs, list(qs)).items() if k in ("gained", "lost")}} for c in rec}}
    (OUT / "analysis" / "replication.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, s in out["summary"].items():
        print(f"{k:14s} {s['em']:5.1f}", s.get("layout"))
    for h, r in {**out["confirmatory"], **{k: out[k] for k in ("R6", "R7", "R8") if k in out}}.items():
        print(h, r["pair"], r["delta"], r["ci"], f"{r['gained']}:{r['lost']}", "page p", round(r["page_p"], 5), "Holm", r.get("holm_p"), r["verdict"])


def selftest():
    rnd = random.Random(1)
    qs = {f"q{i}": {"doc_id": f"p{i // 8}"} for i in range(384)}
    base = {i: int(rnd.random() < 0.2) for i in qs}
    up = {i: max(v, int(rnd.random() < 0.4)) for i, v in base.items()}
    v = verdicts({"SF": base, "S": up, "A11": base, "L11": base, "L": up, "BX": base, "C": up}, qs)
    assert [v[h]["verdict"] for h in CONFIRM] == ["supported", "not supported", "reversed", "not supported", "supported"], v
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else (sys.path.insert(0, str(ROOT / "scripts/rerun")), main())
