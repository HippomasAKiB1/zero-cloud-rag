# Models

The weights are not in this repository. The re-runs read the generators from `models/` and the other three models from the folder named in `$HF_MODELS`
(default `E:/hf_models`). Download exactly these versions:

```bash
export HF_MODELS=/path/to/hf_models
hf download microsoft/Florence-2-large --revision 21a599d414c4d928c9032694c424fb94458e3594 --local-dir "$HF_MODELS/florence2large"
hf download intfloat/multilingual-e5-base --revision d128750597153bb5987e10b1c3493a34e5a4502a --local-dir "$HF_MODELS/e5base"
hf download MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli --revision 0a71e92a985b6e1ad1828cf67ce9c459639c1dca --local-dir "$HF_MODELS/nli"
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models
```

| File | Bytes | SHA-256 | Licence |
|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m.gguf` | 1,117,320,736 | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | Apache 2.0 |
| `qwen2.5-3b-instruct-q4_k_m.gguf` | 2,104,932,768 | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` | Qwen Research License (non-commercial) |

Florence-2, multilingual E5 and the NLI model are under the MIT licence. Surya OCR 0.17.1 downloads its own checkpoints on first use into `MODEL_CACHE_DIR`;
its code is GPL-3.0 and its weights have their own licence (see `NOTICE`). Tesseract 5.4.0 uses the `ben` and `eng` data files that come with it.

