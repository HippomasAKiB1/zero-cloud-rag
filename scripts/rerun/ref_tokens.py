"""Shortest accepted Track-2 reference per answerable query, in generator (Qwen2.5-1.5B) tokens -> results/rerun/ref_tokens.json."""
import json
from pathlib import Path

try:
    import torch  # noqa: F401  (on Windows llama_cpp finds the CUDA DLLs through torch)
except ImportError:
    pass
from llama_cpp import Llama

ROOT = Path(__file__).resolve().parents[2]
m = Llama(str(ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"), vocab_only=True, verbose=False)
out = {}
for line in (ROOT / "data/s6_queries/annotated_track2.jsonl").read_text(encoding="utf-8").splitlines():
    q = json.loads(line)
    if q["question_type"] != "unanswerable":
        refs = [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or [])
        out[q["query_id"]] = min(len(m.tokenize(r.encode("utf-8"), add_bos=False)) for r in refs if r.strip())
assert len(out) == 108
(ROOT / "results/rerun/ref_tokens.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("<=24 tokens:", sum(v <= 24 for v in out.values()), "max", max(out.values()))
