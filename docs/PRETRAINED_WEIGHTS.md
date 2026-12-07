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
