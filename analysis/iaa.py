"""Inter-annotator agreement on the blind 60-query Track-2 sample (amendment row 20:18).
  python analysis/iaa.py data/s6_queries/iaa_sample_labelled.csv  -> results/rerun/analysis/iaa.json
  python analysis/iaa.py --selftest"""
import csv, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main(path):
    from zerocloud.eval.qa_harness import compute_exact_match, compute_semantic_f1
    first = {json.loads(l)["query_id"]: json.loads(l) for l in (ROOT / "data/s6_queries/annotated_track2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    rows = [r for r in rows if r["answerable_yes_no"].strip().lower() in ("yes", "no")]
    a = [first[r["query_id"]]["question_type"] != "unanswerable" for r in rows]
    b = [r["answerable_yes_no"].strip().lower() == "yes" for r in rows]
    rng = random.Random(2026)
    ks = sorted(kappa([a[i] for i in idx], [b[i] for i in idx]) for idx in ([rng.randrange(len(a)) for _ in a] for _ in range(10000))
                if len({a[i] for i in idx} | {b[i] for i in idx}) > 1)
    both = [(first[r["query_id"]], r) for r, x, y in zip(rows, a, b) if x and y]
    em = [max(compute_exact_match(r["answer_exactly_as_on_page"], ref) for ref in [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or [])) / 100 for q, r in both]
    f1 = [max(compute_semantic_f1(r["answer_exactly_as_on_page"], ref) for ref in [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or [])) / 100 for q, r in both]
    out = {"n_labelled": len(rows), "agreement": round(sum(x == y for x, y in zip(a, b)) / len(rows), 4),
           "kappa": round(kappa(a, b), 4), "kappa_ci": [round(ks[int(0.025 * len(ks))], 4), round(ks[int(0.975 * len(ks)) - 1], 4)],
           "both_answerable": len(both), "answer_em_agreement": round(sum(em) / len(em), 4) if em else None,
           "answer_f1_agreement": round(sum(f1) / len(f1), 4) if f1 else None,
           "confusion": {"first_yes_second_no": sum(x and not y for x, y in zip(a, b)), "first_no_second_yes": sum(y and not x for x, y in zip(a, b))}}
    (ROOT / "results/rerun/analysis").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/rerun/analysis/iaa.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        assert kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
        assert abs(kappa([1, 0, 1, 0], [1, 1, 0, 0])) < 1e-9
        print("selftest OK")
    else:
        main(sys.argv[1])
