"""Post hoc: why does retrieval fail on the Track-2 Khatian queries under S? Ranks the pages with BM25 alone, E5 alone and their fusion for each parse,
and counts whether the top page is the gold page, another Khatian page or a BaFCo form. CPU only; needs the cached E5 page vectors of the runs."""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/rerun"), str(ROOT / "src"), str(ROOT)]
import torch  # noqa: F401  (CUDA DLLs first on Windows)
from common import E5, OUT  # noqa: E402
from e3_query import e5_index, load_corpus, load_queries  # noqa: E402
from zerocloud.retrieval.bm25 import BM25Index  # noqa: E402
from zerocloud.retrieval.embedder import MultilingualE5Embedder  # noqa: E402
from zerocloud.retrieval.fusion import weighted_linear_fusion  # noqa: E402

qs = [q for q in load_queries("t2") if q["answerable"]]
emb = MultilingualE5Embedder(model_id=E5, device="cpu")
emb.load()
qv = emb.encode_queries([q["query"] for q in qs])
out = {}
for cond in ("A", "L", "B", "L11", "S"):
    corpus = load_corpus(cond)
    bm, dense = BM25Index(corpus, tokenizer_mode="naive"), e5_index(cond, corpus, emb)
    count = {r: {"khatian": Counter(), "bafco": Counter()} for r in ("bm25", "e5", "hybrid")}
    for q, v in zip(qs, qv):
        b, d = bm.rank_all(q["query"]), dense.query_all_ranked(v)
        for r, rank in (("bm25", b), ("e5", d), ("hybrid", weighted_linear_fusion(d, b, alpha=0.5))):
            top = rank[0][0]
            count[r]["khatian" if q["doc_id"].startswith("khatian") else "bafco"][
                "gold" if top == q["doc_id"] else "khatian page" if top.startswith("khatian") else "BaFCo form"] += 1
    out[cond] = {r: {k: dict(c) for k, c in v.items()} for r, v in count.items()}
    recs = [json.loads(x) for x in (OUT / "qa" / f"t2_{cond}_e5h_RES_1.5b.jsonl").read_text(encoding="utf-8").splitlines()]
    ran = sum(x["retrieval"]["r1"] for x in recs if x["answerable"])
    assert ran == sum(c.get("gold", 0) for c in out[cond]["hybrid"].values()), (cond, ran)  # must equal what the runs saw
    print(cond, out[cond])
(OUT / "analysis" / "retrieval_split.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
