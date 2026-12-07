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
| **`ultron-math16-native`** *(ULTRON from scratch)* | `ultron1846-oss/ULTRON` (`UltronLM` / `qwen3` looped) | **0.54 MB** (`int8`) / 1.02 MB (`bf16`) | Mathematics (48 families / 16 topics) | Held-out numbers: **100.0% topic (192/192), 98.4% TIR (189/192)**; unseen phrasings: **87.0% topic (167/192), 68.8% TIR (132/192)** | MIT |

## ULTRON's own from-scratch weights (`ultron-math16-native`)

You can also train and export **ULTRON's own compact neural weights** directly on CPU (no external
downloads or GPU required!) using `tools/train_math16_weights.py` (`ultron_core/math16_weights.py`):

```bash
# Train v4 0.51M-unique-param (0.95M eff) 6-layer 3x2 looped Qwen3/GQA with Muon (~4 min on 2 CPU cores)
python3 tools/train_math16_weights.py \
  --config loop --optimizer muon --prompt-version 2 --steps 1200 --max-new-tokens 48 \
  --train-per-family 140 --prompt-dropout 0.20 --delete-prob 0.12 --bpe-split-prob 0.16 \
  --swap-prob 0.04 --insert-max 1 --clean-view-prob 0.30 --aux-family-weight 0.22 \
  --aux-arity-weight 0.08 --consistency-weight 0.12 --z-loss 1e-4 --sign-slot-weight 2.0 \
  --dtype int8 --out /tmp/ultron-math16-native --install-cache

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

All splits are strictly disjoint (`0` overlapping questions, exact same 144 train + 48 held-out
templates across every row): `held_out_numbers` (`192` problems, `12`/topic) tests unseen parameter
tuples; `held_out_phrasings` (`192` problems, `12`/topic) tests **both** unseen English templates
**and** unseen parameter tuples (`140/192` unmatched by the regex solver).

| Variant | Unique Params / Disk Size | Rank Ratio | Steps (CPU) | Loss | `held_out_numbers` Topic | `held_out_numbers` TIR | `held_out_phrasings` Topic | `held_out_phrasings` TIR (regex misses rescued) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (`raw`, GQA `kv=2`, AdamW) | 1.77M / 3.55 MB `bf16` | — | 1,500 (269s) | 6.95 → 0.223 | `100.0%` (`192/192`) | `42.7%` (`82/192`) | `62.0%` (`119/192`) | `4.7%` (`9/192`, `6/140`) |
| v1b (`raw`, MHA `kv=6`, AdamW) | 1.92M / 7.68 MB `fp32` | — | 2,000 (451s) | 6.74 → 0.138 | `100.0%` (`192/192`) | `49.0%` (`94/192`) | `72.9%` (`140/192`) | `12.5%` (`24/192`, `17/140`) |
| v2 (`slot`, MHA `kv=6`, AdamW) | 1.92M / 7.68 MB `fp32` | — | 800 (149s) | 6.69 → 0.025 | `100.0%` (`192/192`) | `91.2%` (`175/192`) | `72.9%` (`140/192`) | `38.0%` (`73/192`, `37/140`) |
| v3 (`base`, MHA `kv=6`, AdamW) | 1.92M / 3.84 MB `bf16` | `0.228` | 1,000 (188s) | 6.69 → 0.051 | `100.0%` (`192/192`) | `96.9%` (`186/192`, `13/16` @100%) | `73.4%` (`141/192`) | `32.3%` (`62/192`, `37/140`) |
| v4a (`loop` 3×2, GQA `kv=2`, AdamW, v1 prompt) | 0.51M / 1.02 MB `bf16` | `0.340` | 1,000 (168s) | 6.21 → 0.004 | `100.0%` (`192/192`) | `97.9%` (`188/192`) | `78.1%` (`150/192`) | `52.1%` (`100/192`, `52/140`) |
| v4b (`loop` 3×2, GQA `kv=2`, **Muon**, v1 prompt) | 0.51M / 1.02 MB `bf16` *(0.54 MB `int8`: identical)* | `0.663` | 1,000 (177s) | 6.21 → 0.002 | `100.0%` (`192/192`) | `96.4%` (`185/192`) | `86.5%` (`166/192`) | `57.8%` (`111/192`, `69/140`) |
| **v4 (`loop` 3×2, Muon, sharp recipe — default)** | **0.51M / 0.54 MB `int8`** (`4.51` b/eff-p) | **`0.673`** | **1,200 (264s)** | **7.31 → 0.002** | **`100.0%` (`192/192`)** | **`98.4%` (`189/192`, `14/16` @100%)** | **`87.0%` (`167/192`)** | **`68.8%` (`132/192`, `84/140`)** |
| v4 (`loop` distilled from `compact`, Muon) | 0.51M / 0.54 MB `int8` (`4.51` b/eff-p) | `0.673` | 1,200 (336s) | 11.93 → 0.020 | `100.0%` (`192/192`) | `98.4%` (`189/192`) | `81.2%` (`156/192`) | `69.3%` (`133/192`, `85/140`) |
| v4 (`nano` 3×2, Muon, sharp recipe) | **0.32M / 0.35 MB `int8`** (`11.05×` smaller) | **`0.690`** | 1,200 (207s) | 7.27 → 0.003 | `100.0%` (`192/192`) | `96.4%` (`185/192`, `12/16` @100%) | `87.5%` (`168/192`) | `69.8%` (`134/192`, `87/140`) |
| v4 (`compact` 4L unshared, Muon, sharp recipe) | 0.66M / 0.69 MB `int8` (`5.59×` smaller) | `0.667` | 1,200 (207s) | 7.35 → 0.001 | `100.0%` (`192/192`) | `97.4%` (`187/192`, `14/16` @100%) | **`88.5%` (`170/192`)** | **`71.4%` (`137/192`, `89/140`)** |

**What drives "learns more with less" in v4:**
- **Cross-layer `3×2` weight sharing (`apply_layer_sharing`):** ties 2-D attention + SwiGLU projections across 6 virtual layers using 3 unique blocks (`509,952` unique / `952,320` effective params) while keeping tiny per-layer 1-D RMSNorms (and Qwen3 `q_norm`/`k_norm`) unique.
- **Muon orthogonalized momentum (`ultron_core.muon.Muon`):** raises mean Shannon effective-rank ratio from **`0.228` → `0.673` (`2.96×` more capacity used per matrix)** vs AdamW.
- **Compact vocabulary (`512` vs `768`) + BPE-split & structural augmentation (`augment_slot_prompt_ids`):** removes dead embedding rows while preserving signed math slots verbatim (`(-v0`, ` - `).
- **Training-only auxiliary semantic heads (0 extra inference params) + clean↔augmented consistency + `[slots=N]` arity prefix (`slot_chatml_v2`):** slashes undefined out-of-bounds slot errors on unseen phrasings from `35` → `2` (`-94%`).
- **Symmetric per-row `int8` safetensors quantization (`quantize_state_dict_int8` / `dequantize_state_dict_int8`):** `0.66%` relative Frobenius error, **`0/384` post-hoc prediction flips**, **`537,520` bytes (`0.54 MB`, `7.15×` smaller than v3)** with **`0.00e+00`** float32 reload parity.

**Honest scope & limitations:**
- In `slot` mode, domain-agnostic number-slot delexicalization (`bind_number_slots`) replaces numeric literals with `v0, v1, ...` (preserving `-` signs, `2x2`, `x_0`, `y_1`), so the neural network learns symbolic algebra programs that generalize even to **6-digit unseen integers** and **3-digit RSA primes** (`987654 / 6 = 164609`, `RSA(101, 103, 7) -> d = 8743`, `K_1000 -> 499500`, `(-7, 11, -3) · (13, -5, 9) = -173`).
- Reloaded `.safetensors` weights match `UltronLM` vs `NativePretrainedLM` to **`0.00e+00`** max logit difference in float32.
- If the model emits malformed/unsafe TIR syntax, `MathWordProblemEngine` fails closed (`status="invalid_model_expr"`, `solved=False`). Neural outputs stay tagged `verified=False` (`method="pretrained_tir"`) because the English-to-formula translation itself is learned.
- A 0.51M model covers these 48 parametric Math-16 families — out-of-family questions can still produce plausible-looking but wrong formulas (`verified=False`). For arbitrary English proofs, textbook prose, Science (20 topics), or Technology (20 topics), use `qwen2.5-math-1.5b` or `qwen3-1.7b`.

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

### Path 4 — Auto-resumable training with checkpoint sync (Colab / Kaggle / any GPU)

For interruptible GPU sessions on a single authorized account (your own Colab account,
your own Kaggle account, Lightning AI, or a rented GPU), open
`notebooks/ULTRON_RESUMABLE_GPU_TRAIN.ipynb` or run `tools/resumable_train.py`.
It atomically saves `model`, `Muon` + `AdamW` optimizer state, LR schedulers, Python/PyTorch/NumPy
RNG state, batch cursor, EMA, and auxiliary heads with per-file SHA-256 manifests every *N* steps
or *M* minutes (and on `SIGTERM`/`SIGINT`), syncs to your mounted Google Drive and/or a private
Hugging Face Hub repository (`HF_TOKEN` read strictly from env or notebook secrets), and resumes
from the highest verified step when you start your next session:

```bash
# Auto-resume v4 training synced to Drive and/or a private Hugging Face repo
python3 tools/resumable_train.py --v4-recipe --device auto \
  --checkpoint-dir /tmp/ultron-ckpt \
  --sync-dir /content/drive/MyDrive/ULTRON/resumable \
  --hf-repo <owner>/<repo> \
  --save-every-steps 100 --save-every-seconds 900 \
  --max-session-seconds 10800 --out /tmp/ultron-math16-native

# Standalone sync/verify for any ULTRON snapshot directory (pull | push | status | verify)
python3 tools/resumable_train.py --sync-only pull \
  --checkpoint-dir /tmp/ultron-ckpt --hf-repo <owner>/<repo>

# Verify exact bit-for-bit interrupt -> push -> wipe -> pull -> resume parity
python3 tools/resumable_train.py --verify-equivalence --out /tmp/ultron-resume-eq
```

## Hybrid verified distillation, scaled dual-GPU student training & 3-tier cascade

To combine pretrained open-weight math/STEM reasoning (`Qwen2.5-Math-1.5B-Instruct`, `Qwen3-1.7B`/`4B`)
with compact 100% from-scratch ULTRON looped-Muon weights, open
`notebooks/ULTRON_HYBRID_GPU_STUDIO.ipynb` or run `tools/hybrid_distill.py`:

| Preset | Arch (`loop`) | Unique params | Effective params | ~`int8` size | ~bits/eff | Use case |
|---|---|---:|---:|---:|---:|---|
| `student-smoke` | 2L (`h=64, v=320`) | 94,656 | 94,656 | 0.09 MB | 8.00 | Fast CPU CI & resume-equivalence fixture |
| `student-3m` | 6L `3×2` (`h=256, v=1024`) | 2,920,448 | 5,574,656 | 2.92 MB | 4.19 | Fast single-session free T4 run |
| `student-15m` | 10L `5×2` (`h=512, v=4096`) | 15,216,384 | 28,323,584 | 15.22 MB | 4.30 | Recommended Kaggle `GPU T4 x2` sweet spot |
| `student-33m` | 12L `6×2` (`h=640, v=8192`) | 33,277,056 | 61,293,696 | 33.28 MB | 4.34 | >60M effective virtual depth at half storage |
| `student-62m` | 16L `8×2` (`h=768, v=8192`) | 61,369,088 | 116,419,328 | 61.37 MB | 4.22 | Clears 60M unique floor with 116M virtual capacity |

```bash
# List presets with exact meta-device parameter counts
python3 tools/hybrid_distill.py --list-configs

# Stage 1: Harvest AST-verified TIR traces (Math-16 + optional GSM8K + teacher best-of-N)
python3 tools/hybrid_distill.py --stage harvest \
  --math16-per-family 400 --hf-dataset openai/gsm8k --hf-dataset-config main \
  --max-external 400 --teacher-model Qwen/Qwen2.5-Math-1.5B-Instruct \
  --best-of-n 4 --traces /tmp/ultron-verified-traces.jsonl

# Stage 1b (optional GPU): 4-bit QLoRA fine-tune the teacher on verified TIR traces
python3 tools/hybrid_distill.py --stage finetune-teacher \
  --teacher-model Qwen/Qwen2.5-Math-1.5B-Instruct \
  --traces /tmp/ultron-verified-traces.jsonl --max-steps 200 --out /tmp/ultron-teacher-lora

# Stage 2: Train ULTRON's scaled looped-Muon student across 2 GPUs (dual-T4 DDP + AMP + auto-resume)
torchrun --standalone --nproc_per_node=2 tools/hybrid_distill.py --stage train-student \
  --config student-15m --traces /tmp/ultron-verified-traces.jsonl --steps 3000 \
  --dtype int8 --checkpoint-dir /tmp/ckpt --hf-repo <owner>/<repo> \
  --save-every-steps 100 --save-every-seconds 900 --out /tmp/ultron-student-15m

# Stage 3: 3-tier HybridMathCascade (exact SymPy -> student TIR -> teacher best-of-N consensus)
python3 tools/hybrid_distill.py --stage ask \
  --student-dir /tmp/ultron-student-15m \
  --question "A train travels 270 km in 3 hours. What is its average speed?"

# Fast deterministic benchmark proof (CPU, zero extra packages)
python3 tools/hybrid_distill.py --stage bench --out /tmp/ultron-reg-hybrid-distill
```

Use **one** authorized account per platform. Read `HF_TOKEN` only from environment variables or
Kaggle/Colab Secrets — never paste credentials into code or notebooks.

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
