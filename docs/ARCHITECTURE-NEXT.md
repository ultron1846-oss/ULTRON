# The next core: modern decoder block, adopted and made cheaper

Research on the 2025-26 frontier stack gives one block, and this repository is not
built out of it yet. Ultron's `NeuroSparseModel` is still a GELU feed-forward with
multi-head attention and no rotary positions; every frontier open model now uses
the same five components:

| Component | What it buys | Reference implementations |
| --- | --- | --- |
| RMSNorm (pre-norm) | LayerNorm quality without the mean-centring step | Llama 3, Qwen3, Gemma 3 |
| RoPE (+ base scaling) | relative positions; context extension without retraining | Su et al. 2021, YaRN |
| SwiGLU feed-forward | better loss at fixed FLOPs than ReLU/GELU MLP | Shazeer 2020 |
| GQA on a KV cache | 4-8x smaller decode-time cache at near-MHA quality | Ainslie et al. 2023 |
| QK-norm + z-loss | the two cheap stabilisers that stop logit blow-ups | Wortsman et al. 2023 |

The permission we have is to **copy the design and be faster than the copy**.
Copying a block and running it at the same speed is not progress, so each
component comes with an efficiency requirement that is measured, not asserted:

1. **Attention goes through `torch.nn.functional.scaled_dot_product_attention`.**
   Every open implementation this borrows from ships a hand-written
   `softmax(QK^T/√d)V`. SDPA dispatches to a fused kernel that never materialises
   the score matrix. The test suite records the peak memory of both paths and
   fails if the fused route is not smaller.
2. **The KV cache is GQA-shaped.** Cache bytes are
   `2 · layers · kv_heads · seq · head_dim · dtype`; with 4 query heads per KV
   head that is a 4x reduction over MHA at identical parameters. A test asserts
   the reduction factor rather than the formula's presence in a comment.
3. **RoPE tables are computed once**, at construction, and indexed at use - not
   rebuilt per forward pass, which is what naive implementations do.
4. **Incremental decode must equal full-forward decode.** A cached step and a
   recomputed step have to produce bit-identical logits within float tolerance,
   otherwise the cache is a source of silent wrongness rather than speed.
5. **The MoE router sorts once.** The existing `_dispatch_sparse_experts` already
   does this; the new block reuses it instead of introducing a second dispatch.

## Order of work

1. `ultron_core/attention.py` - RoPE, GQA, QK-norm, KV cache, all through SDPA.
2. `ultron_core/transformer_block.py` - RMSNorm + SwiGLU + the new attention,
   with a numerical equivalence test against the current block.
3. Training recipe: std-0.02 init, AdamW with eps 1e-8 and no weight decay on
   embeddings or norms, z-loss, gradient clipping.
4. Only then scale parameters; a faster block is worth more than a larger one.

Nothing in this document is a claim about quality until an ablation reports it.
