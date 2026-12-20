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

Florence-2, multilingual E5 and the NLI model are under the MIT licence. Surya OCR 0.17.1 downloads these checkpoints on first use into `MODEL_CACHE_DIR`;
its code is GPL-3.0 and its weights have their own licence (see `NOTICE`).

| Surya checkpoint (`model.safetensors`) | Bytes | SHA-256 | Used by |
|---|---|---|---|
| `text_detection/2025_05_07` | 76,930,732 | `38c3749eeb5f06fc93ed71eeee5cbd86b1945d08f8f74746bda035d41324bd3e` | S, ST |
| `text_recognition/2025_09_23` | 1,438,882,494 | `dd07d624d42dc1b2f6bd871777c088052635294e1637805304300bc4ec8fb3ed` | S, ST |
| `layout/2025_09_23` | 1,445,441,662 | `c3611c5221a825d02dedf1beaada30d0f968831207d764217b0b2e90fe73884e` | ST |
| `table_recognition/2025_02_18` | 211,226,808 | `8e5093c424a4c8b98d153519f5240532388e209158f656ee701989174dcad6c4` | ST |

The second model family (section R.6 of the registration):

```bash
hf download bartowski/gemma-2-2b-it-GGUF gemma-2-2b-it-Q4_K_M.gguf --revision 855f67caed130e1befc571b52bd181be2e858883 --local-dir models
```

1,708,582,752 bytes, SHA-256 `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787`, Gemma terms of use.
 Tesseract 5.4.0 uses the `ben` and `eng` data files that come with it.

