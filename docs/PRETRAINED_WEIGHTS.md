# Pretrained Open-Weight Loader & Multi-Mirror Setup

ULTRON remains faithful to its measured from-scratch benchmarks (`benchmarks/ledger.frozen.json`,
all 57 Gen 4–26 rows untouched), and now **also** provides an opt-in, multi-mirror pretrained
weight loader (`ultron_core/pretrained.py` + `tools/ask_ultron.py`) so the owner can answer
free-form word problems across:

- **Mathematics (16 topics — prioritized first, with an exact offline SymPy/Python verifier):**
  Arithmetic, Algebra, Geometry, Trigonometry, Calculus, Linear Algebra, Number Theory,
  Combinatorics, Topology, Logic & Set Theory, Differential Equations, Probability & Statistics,
  Graph Theory, Optimization, Numerical Analysis, Cryptography.
- **Science (20 topics — routed & prompted when pretrained weights are loaded):**
  Classical Mechanics, Thermodynamics, Electromagnetism, Optics, Quantum Mechanics, Relativity,
  Organic & Inorganic Chemistry, Physical & Analytical Chemistry, Biochemistry, Materials Science,
  Cell & Molecular Biology, Genetics, Microbiology, Anatomy & Physiology, Evolution, Ecology,
  Geology, Meteorology & Climate Science, Oceanography, Astronomy & Astrophysics.
- **Technology (20 topics — routed & prompted when pretrained weights are loaded):**
  Programming, Algorithms & Data Structures, Operating Systems, Databases, Computer Networks,
  Cybersecurity, Software Engineering, Web & Mobile Development, Cloud Computing, Data Science &
  Analytics, Artificial Intelligence, Machine Learning & Deep Learning, Computer Vision, Natural
  Language Processing, Electronics & Semiconductors, Embedded Systems, Robotics & Automation,
  Telecommunications, Biotechnology, Nanotechnology.

## Why weights are not committed directly into Git

1. `.gitignore` excludes `*.pt`, `*.pth`, `*.ckpt`, and `*.safetensors` (and GitHub rejects
   individual Git blobs over 100 MB). Even compact math LLMs are 1–15 GB.
2. The build sandbox only permits outbound network access to `github.com`, `api.github.com`,
   `codeload.github.com`, `pypi.org`, `files.pythonhosted.org`, and `registry.npmjs.org`.
3. To keep ULTRON **always loadable anytime**, weights are fetched via automatic multi-mirror
   failover into a persistent local cache (`~/.cache/ultron/models/` or `$ULTRON_MODEL_CACHE`),
   verified with SHA-256 checksums, and strictly restricted to safe `.safetensors` files (pickled
   `.bin`/`.pkl`/`.pt` weights are rejected).

## Researched websites / mirrors that host official Apache-2.0 weights

| Priority | Website / Mirror | How ULTRON uses it | Notes |
|---:|---|---|---|
| 0 | **Local persistent cache** (`~/.cache/ultron/models` or Google Drive in Colab) | Instant offline load, zero network calls | Checked first on every run |
| 1 | **GitHub Releases (your own mirror)** `github.com/ultron1846-oss/ULTRON/releases` | Stdlib HTTPS + automatic `.partNNN` reassembly + `CHECKSUMS.sha256` | Works even in restricted sandboxes/CI where Hugging Face is blocked; 2 GiB per-asset limit handled automatically |
| 2 | **Hugging Face Hub** `huggingface.co/Qwen` | `huggingface_hub` or stdlib HTTPS fallback | Canonical upstream source for Qwen2.5-Math & Qwen3 |
| 3 | **ModelScope** `modelscope.cn/models/Qwen/...` | `pip install modelscope` | Official first-party Alibaba mirror; recommended whenever Hugging Face is unreachable or throttled |
| 4 | **Kaggle Models** `kaggle.com/models/qwen-lm/...` | `pip install kagglehub` | Official Google CDN mirror for Qwen2.5-Math & Qwen3 |
| — | **Ollama Registry** `ollama.com` | `--ollama qwen3:1.7b` (loopback `127.0.0.1:11434`) | One-command quantized GGUF serving for laptops (`Q4_K_M`, ~0.5–4.7 GB RAM) |
| — | **Browser cache (WebLLM / Transformers.js)** | Static WebGPU/WASM option (future UI extension) | Downloads ONNX/MLC quantized weights once into IndexedDB/Cache Storage |

> **Security note on unofficial mirrors:** Random third-party GitHub repos occasionally upload
> community GGUF splits, but ULTRON intentionally trusts **only** official first-party publishers
> (`QwenLM` on Hugging Face / ModelScope / Kaggle) or releases you mirror yourself via
> `.github/workflows/mirror-pretrained-weights.yml` with verified `CHECKSUMS.sha256`.

## Recommended presets (`python3 tools/ask_ultron.py --list-models`)

| Preset | Upstream Model | Size (bf16 / Q4) | Domains | Published Scores | License |
|---|---|---:|---|---|---|
| **`qwen2.5-math-1.5b`** *(default)* | `Qwen/Qwen2.5-Math-1.5B-Instruct` | 3.1 GB / 1.1 GB | Mathematics | MATH ~75.8% CoT / ~79.9% TIR, GSM8K 84.8% | Apache-2.0 |
| `qwen2.5-math-7b` | `Qwen/Qwen2.5-Math-7B-Instruct` | 15.2 GB / 4.7 GB | Mathematics | MATH 83.6% CoT / 85.3% TIR, GSM8K 95.2% | Apache-2.0 |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | 1.2 GB / 0.5 GB | Math + Science + Tech | Edge thinking model (<1.5 GB RAM) | Apache-2.0 |
| **`qwen3-1.7b`** *(all-STEM default)* | `Qwen/Qwen3-1.7B` | 3.4 GB / 1.2 GB | Math + Science + Tech | Balanced thinking model | Apache-2.0 |
| `qwen3-4b` | `Qwen/Qwen3-4B` | 8.0 GB / 2.6 GB | Math + Science + Tech | Strong T4 GPU / 8 GB laptop model | Apache-2.0 |
| `qwen2.5-0.5b` | `Qwen/Qwen2.5-0.5B-Instruct` | 1.0 GB / 0.4 GB | Math + Science + Tech | Single unsplit shard smoke test | Apache-2.0 |
| **`ultron-math16-native`** *(ULTRON from scratch)* | `ultron1846-oss/ULTRON` (`UltronLM` / `llama`) | **3.84 MB** (`bf16`) | Mathematics (48 families / 16 topics) | Held-out numbers: **100.0% topic (192/192), 96.9% TIR (186/192)**; unseen phrasings: **73.4% topic, 32.3% TIR** | MIT |

## ULTRON's own from-scratch weights (`ultron-math16-native`)

You can also train and export **ULTRON's own compact neural weights** directly on CPU (no external
downloads or GPU required!) using `tools/train_math16_weights.py` (`ultron_core/math16_weights.py`):

```bash
# Train 1.92M-param full-MHA UltronLM from scratch (~3 min on 2 CPU cores) & install into local cache
python3 tools/train_math16_weights.py \
  --config base --mode slot --steps 1000 --prompt-dropout 0.28 --lr 2.2e-3 \
  --train-per-family 140 --dtype bf16 --out /tmp/ultron-math16-native --install-cache

# Query ULTRON's neural weights directly (bypassing the deterministic regex solver with --model-only)
python3 tools/ask_ultron.py --model ultron-math16-native --model-only \
  --ask "In RSA with p = 101, q = 103, e = 7, find the private key d."
```

Or run the GitHub Actions workflow **`.github/workflows/train-native-weights.yml`** (`confirm: train`)
to train & publish `pretrained-ultron-math16-native` onto GitHub Releases, then download anytime via:

```bash
python3 tools/ask_ultron.py --download ultron-math16-native
```

### Measured CPU ablation across 48 parametric families (all 16 Mathematics topics, `seed=42`)

All splits are strictly disjoint (`0` overlapping questions): `held_out_numbers` (`192` problems,
`12`/topic) tests unseen parameter tuples; `held_out_phrasings` (`192` problems, `12`/topic) tests
**both** unseen English templates **and** unseen parameter tuples (`140/192` unmatched by the regex solver).

| Variant | Params / Size | Steps (CPU) | Loss | `held_out_numbers` Topic | `held_out_numbers` TIR | `held_out_numbers` Raw `\boxed{}` | `held_out_phrasings` Topic | `held_out_phrasings` TIR (regex misses rescued) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (`raw`, GQA `kv=2`) | 1.77M / 3.55 MB `bf16` | 1,500 (269s) | 6.95 → 0.223 | `100.0%` (`192/192`) | `42.7%` (`82/192`) | `3.1%` (`6/192`) | `62.0%` (`119/192`) | `4.7%` (`9/192`, `6/140`) |
| v1b (`raw`, full MHA `kv=6`) | 1.92M / 7.68 MB `fp32` | 2,000 (451s) | 6.74 → 0.138 | `100.0%` (`192/192`) | `49.0%` (`94/192`) | `1.6%` (`3/192`) | `72.9%` (`140/192`) | `12.5%` (`24/192`, `17/140`) |
| v2 (`slot`, MHA `kv=6`, drop `0.22`) | 1.92M / 7.68 MB `fp32` | 800 (149s) | 6.69 → 0.025 | `100.0%` (`192/192`) | `91.2%` (`175/192`) | `0.0%` *(n/a)* | `72.9%` (`140/192`) | `38.0%` (`73/192`, `37/140`) |
| **v3 (`slot`, MHA `kv=6`, poly-slot fix, drop `0.28`)** | **1.92M / 3.84 MB `bf16`** | **1,000 (188s)** | **6.69 → 0.051** | **`100.0%` (`192/192`)** | **`96.9%` (`186/192`, `13/16` topics `100%`)** | `0.0%` *(n/a)* | **`73.4%` (`141/192`)** | **`32.3%` (`62/192`, `37/140`)** |

**Honest scope & limitations:**
- In `slot` mode, domain-agnostic number-slot delexicalization (`bind_number_slots`) replaces numeric literals with `v0, v1, ...` (preserving `-` signs, `2x2`, `x_0`, `y_1`), so the neural network learns symbolic algebra programs that generalize even to **6-digit unseen integers** and **3-digit RSA primes** (`987654 / 6 = 164609`, `RSA(101, 103, 7) -> d = 8743`, `K_1000 -> 499500`).
- Reloaded `.safetensors` weights match `UltronLM` vs `NativePretrainedLM` to **`0.00e+00`** max logit difference in float32.
- If the model emits malformed/unsafe TIR syntax, `MathWordProblemEngine` fails closed (`status="invalid_model_expr"`, `solved=False`). Neural outputs stay tagged `verified=False` (`method="pretrained_tir"`) because the English-to-formula translation itself is learned.
- A 1.92M model covers these 48 parametric Math-16 families — for arbitrary English proofs, textbook prose, Science (20 topics), or Technology (20 topics), use `qwen2.5-math-1.5b` or `qwen3-1.7b`.

## How to make weights permanently loadable (1-time setup)

### Path 1 — Mirror into your own GitHub Release (works even behind HF firewalls!)

1. Open **GitHub → Actions → Mirror pretrained weights to GitHub Releases → Run workflow**.
2. Pick `qwen2.5-math-1.5b` (for Mathematics first) or `qwen3-1.7b` / `qwen3-4b` (for all STEM).
3. Type `mirror` in the confirmation box and click **Run workflow**.
4. From that moment on, ANY machine (including this repo's sandbox!) can pull it anytime:

```bash
python3 tools/ask_ultron.py --download qwen2.5-math-1.5b
python3 tools/ask_ultron.py --ask "A train travels 270 km in 3 hours. What is its average speed?" --model qwen2.5-math-1.5b
```

### Path 2 — Direct download on laptop / server (with automatic mirror failover)

```bash
python3 tools/ask_ultron.py --download qwen2.5-math-1.5b
# Or run via quantized Ollama (lowest RAM):
ollama run mightykatun/qwen2.5-math:1.5b
python3 tools/ask_ultron.py --ask "Prove sqrt(2) is irrational." --ollama mightykatun/qwen2.5-math:1.5b
```

### Path 3 — Google Colab with permanent Google Drive cache

Open `notebooks/ULTRON_PRETRAINED_MATH.ipynb` in Colab (free T4 GPU). It caches downloaded
weights inside `MyDrive/ultron-model-cache` so every future session loads without re-downloading.

## Architecture parity (native PyTorch on ULTRON's own attention primitives)

ULTRON's `ultron_core/attention.py` already uses pre-norm `RMSNorm` (float32-upcast), exact
NeoX split-half `RotaryEmbedding`, `SwiGLU`, and `KVCache`. `NativePretrainedLM` in
`ultron_core/pretrained.py` builds directly on those modules to support:

- **`qwen2`** (`Qwen2.5-Math`, `Qwen2.5`): QKV bias, no output bias, `eps=1e-6`, single or sharded `.safetensors`.
- **`qwen3`** (`Qwen3` dense): per-head `q_norm`/`k_norm`, explicit `head_dim`, tied or untied `lm_head`.
- **`llama`** (`Llama-3`, `SmolLM2`): also importable directly into `ultron_core.lm.UltronLM` via `load_into_ultron_lm()`.

## Provenance separation

Deterministic SymPy answers are tagged `verified=True` (`status="verified_exact"`). Free-form
pretrained model generations are tagged `verified=False` (`status="model_answer"`, with exact
`model_used`) so pretrained weights are never confused with either exact proofs or ULTRON's
from-scratch checkpoints.
