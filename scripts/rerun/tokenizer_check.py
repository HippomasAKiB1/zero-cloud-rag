"""Does llama.cpp tokenise U+09DC/U+09DD/U+09DF like the original Qwen2.5 tokenizer, which applies NFC? (post hoc, explains arm NFC)
python scripts/rerun/tokenizer_check.py <path to the Hugging Face tokenizer.json of Qwen/Qwen2.5-1.5B-Instruct>"""
import json, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402,F401  (puts the CUDA DLLs on the search path for llama_cpp)
import llama_cpp  # noqa: E402
import tokenizers  # noqa: E402
from common import OUT, ROOT  # noqa: E402

hf = tokenizers.Tokenizer.from_file(sys.argv[1])
out = {"hf_normalizer": json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["normalizer"], "llama_cpp_python": llama_cpp.__version__, "letters": {}}
m = llama_cpp.Llama(str(ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"), vocab_only=True, verbose=False)
for c in "ড়ঢ়য়":
    n = unicodedata.normalize("NFC", c)
    out["letters"][f"U+{ord(c):04X}"] = {"nfc": [f"U+{ord(x):04X}" for x in n],
        "hf": hf.encode(c, add_special_tokens=False).ids, "hf_nfc": hf.encode(n, add_special_tokens=False).ids,
        "llama_cpp": m.tokenize(c.encode(), add_bos=False), "llama_cpp_nfc": m.tokenize(n.encode(), add_bos=False)}
(OUT / "tokenizer_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out))
