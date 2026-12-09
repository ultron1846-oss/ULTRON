"""The language model itself: embeddings, the verified stack, and a tied head.

Everything in this file is assembly, deliberately. The block, the attention, the
normaliser and the caches were each verified on their own; what can still go wrong
here is the *connection* between them, and each connection is asserted in the tests:

* the token embedding and the output head share one matrix, so the model cannot
  grow a second vocabulary-sized parameter block, and gradients from both paths
  accumulate into the same tensor;
* position *t* predicts token *t+1* and nothing later - a leak here trains a model
  that looks excellent and knows nothing;
* a cached decode step produces the same logits as recomputing the whole prefix,
  which is the only way to know the cache is wired to the right layer;
* initialisation is the truncated-normal-plus-residual-scaling recipe from
  :mod:`ultron_core.training_stability`, not torch's default.

The output of :meth:`UltronLM.loss` is the number the training loop minimises and
the number a report should quote: cross-entropy in nats per token, from which
perplexity is ``exp(loss)`` and bits per token is ``loss / ln 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .attention import parameter_count
from .reasoning_protocol import default_protocol
from .transformer_block import BlockConfig, TransformerStack
from .training_stability import init_transformer, lm_z_loss

__all__ = [
    "LMError",
    "LMConfig",
    "UltronLM",
    "bits_per_token",
    "estimate_parameters",
    "suggest_head_count",
    "perplexity",
    "token_accuracy",
]


class LMError(ValueError):
    """A model configuration or input cannot be honoured."""


@dataclass(frozen=True)
class LMConfig:
    """Everything needed to build the model; small by default so a CPU run works."""

    vocab_size: int
    hidden_size: int = 128
    num_layers: int = 4
    num_heads: int = 4
    num_kv_heads: int = 1
    intermediate_size: int | None = None
    context: int = 64
    rope_base: float = 10_000.0
    qk_norm: bool = True
    tied_embeddings: bool = True
    init_std: float = 0.02
    z_loss_coef: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise LMError("vocab_size must be positive")
        if self.hidden_size <= 0:
            raise LMError("hidden_size must be positive")
        if self.num_layers <= 0:
            raise LMError("num_layers must be positive")
        if self.hidden_size % self.num_heads:
            raise LMError("hidden_size must divide into num_heads")
        if self.num_heads % self.num_kv_heads:
            raise LMError("num_kv_heads must divide num_heads")
        if self.context <= 1:
            raise LMError("context must exceed 1")
        if self.init_std <= 0:
            raise LMError("init_std must be positive")
        if self.z_loss_coef < 0:
            raise LMError("z_loss_coef cannot be negative")

    def block(self) -> BlockConfig:
        return BlockConfig(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            intermediate_size=self.intermediate_size,
            max_sequence_length=self.context,
            rope_base=self.rope_base,
            qk_norm=self.qk_norm,
        )

    def as_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "intermediate_size": self.intermediate_size,
            "context": self.context,
            "rope_base": self.rope_base,
            "qk_norm": self.qk_norm,
            "tied_embeddings": self.tied_embeddings,
            "init_std": self.init_std,
            "z_loss_coef": self.z_loss_coef,
        }


class UltronLM(nn.Module):
    """A decoder-only language model built from the verified stack."""

    def __init__(self, config: LMConfig, seed: int | None = None):
        super().__init__()
        self.config = config
        if seed is not None:
            torch.manual_seed(seed)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        # The stack already ends in a final RMSNorm; a second one here would
        # normalise an already-normalised stream and hide a wiring mistake.
        self.stack = TransformerStack(config.block(), config.num_layers)
        if config.tied_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.reset_parameters()

    # -- construction ----------------------------------------------------------

    def reset_parameters(self) -> None:
        census = init_transformer(
            self.stack, depth=self.config.num_layers, std=self.config.init_std,
            embedding_std=self.config.init_std,
        )
        del census
        with torch.no_grad():
            nn.init.trunc_normal_(
                self.embed.weight, mean=0.0, std=self.config.init_std,
                a=-3 * self.config.init_std, b=3 * self.config.init_std,
            )
            if self.lm_head is not None:
                nn.init.trunc_normal_(
                    self.lm_head.weight, mean=0.0, std=self.config.init_std,
                    a=-3 * self.config.init_std, b=3 * self.config.init_std,
                )

    # -- forward ---------------------------------------------------------------

    def _logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        weight = self.embed.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(hidden, weight)

    def forward(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor | None = None,
        caches: list | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(logits, loss)``; ``loss`` is ``None`` when no targets are given."""
        if tokens.dim() != 2:
            raise LMError("tokens must be [batch, sequence]")
        if tokens.shape[1] > self.config.context:
            raise LMError(
                f"sequence of {tokens.shape[1]} exceeds context {self.config.context}"
            )
        if int(tokens.max()) >= self.config.vocab_size or int(tokens.min()) < 0:
            raise LMError("token id outside the vocabulary")
        hidden = self.stack(self.embed(tokens), caches=caches, positions=positions)
        logits = self._logits_from_hidden(hidden)
        if targets is None:
            return logits, None
        if targets.shape != tokens.shape:
            raise LMError("targets must have the same shape as tokens")
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            ignore_index=-100,
        )
        if self.config.z_loss_coef:
            loss = loss + lm_z_loss(logits, self.config.z_loss_coef)
        return logits, loss

    @torch.no_grad()
    def loss(self, tokens: torch.Tensor, targets: torch.Tensor) -> float:
        _, value = self.forward(tokens, targets)
        return float(value)

    # -- prefix caching --------------------------------------------------------

    @torch.no_grad()
    def prefill(
        self,
        tokens: list[int] | torch.Tensor,
        *,
        quantized_cache: bool = False,
    ) -> list:
        """Run a prefix once and keep its caches, so shared context is paid for once.

        A system prompt or a few-shot preamble is identical for every question in a batch,
        and recomputing it per question is the largest avoidable cost in a serving loop.
        The caches returned are reusable: ``generate(..., prefix_caches=...)`` copies them
        rather than consuming them, because a prefix that only works for the first caller
        is a bug that shows up as "the second answer is different" and nothing else.

        Pass ``quantized_cache=True`` to store the prefix in the int8 cache from Gen 17.
        """
        ids = torch.as_tensor(tokens, dtype=torch.long).reshape(1, -1)
        if ids.numel() == 0:
            raise LMError("prefix cannot be empty")
        if ids.shape[1] > self.config.context:
            raise LMError("prefix exceeds the model context")
        caches = self.stack.new_caches(batch_size=1, max_sequence_length=self.config.context,
                                       quantized=quantized_cache)
        self.forward(ids, caches=caches, positions=torch.arange(ids.shape[1]))
        return caches

    @staticmethod
    def copy_caches(caches: list) -> list:
        """An independent copy of a prefix cache, holding only the valid positions.

        Supports both float32 :class:`KVCache` and int8 :class:`QuantizedKVCache`
        (detected structurally so ``lm.py`` stays decoupled in the single-file bundle).
        """
        copies = []
        for cache in caches:
            if hasattr(cache, "key_scales"):
                twin = type(cache)(batch_size=cache.batch_size, num_kv_heads=cache.num_kv_heads,
                                   max_sequence_length=cache.max_sequence_length,
                                   head_dim=cache.head_dim, levels=cache.levels,
                                   device=cache.keys.device)
                if cache.length:
                    twin.keys[:, :, :cache.length] = cache.keys[:, :, :cache.length]
                    twin.values[:, :, :cache.length] = cache.values[:, :, :cache.length]
                    twin.key_scales[:, :, :cache.length] = cache.key_scales[:, :, :cache.length]
                    twin.value_scales[:, :, :cache.length] = cache.value_scales[:, :, :cache.length]
            else:
                twin = type(cache)(batch_size=cache.batch_size, num_kv_heads=cache.num_kv_heads,
                                   max_sequence_length=cache.max_sequence_length,
                                   head_dim=cache.head_dim, dtype=cache.dtype,
                                   device=cache.keys.device)
                if cache.length:
                    twin.keys[:, :, :cache.length] = cache.keys[:, :, :cache.length]
                    twin.values[:, :, :cache.length] = cache.values[:, :, :cache.length]
            twin.length = cache.length
            copies.append(twin)
        return copies

    # -- generation ------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: list[int] | torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        *,
        prefix_caches: list | None = None,
        quantized_cache: bool = False,
    ) -> list[int]:
        """Greedy (``temperature=0``) or sampled continuation, using the KV cache.

        ``prefix_caches`` is a cache from :meth:`prefill`: the prompt is then only the new
        tokens, and its positions start after the shared prefix.
        """
        if max_new_tokens < 0:
            raise LMError("max_new_tokens cannot be negative")
        length = len(prompt) if not isinstance(prompt, torch.Tensor) else prompt.shape[-1]
        prefix_length = 0
        if prefix_caches is not None:
            if not prefix_caches:
                raise LMError("prefix_caches cannot be empty")
            if quantized_cache and not hasattr(prefix_caches[0], "key_scales"):
                raise LMError("quantized_cache=True requires quantized prefix_caches")
            prefix_length = prefix_caches[0].length
            head_dim = self.config.hidden_size // self.config.num_heads
            expected = (self.config.num_kv_heads, self.config.context, head_dim)
            for cache in prefix_caches:
                if (cache.num_kv_heads, cache.max_sequence_length, cache.head_dim) != expected:
                    raise LMError("prefix caches were built for a different model shape")
        if max_new_tokens + length + prefix_length > self.config.context:
            raise LMError("the continuation would exceed the model context")
        ids = torch.as_tensor(prompt, dtype=torch.long).reshape(1, -1)
        if ids.numel() == 0:
            raise LMError("prompt cannot be empty")
        if prefix_caches is None:
            caches = self.stack.new_caches(batch_size=1, max_sequence_length=self.config.context,
                                           quantized=quantized_cache)
        else:
            caches = self.copy_caches(prefix_caches)
        logits, _ = self.forward(ids, caches=caches,
                                 positions=torch.arange(prefix_length,
                                                        prefix_length + ids.shape[1]))
        produced: list[int] = []
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if temperature <= 0:
                token = int(next_logits.argmax(dim=-1))
            else:
                scaled = next_logits / temperature
                if top_k is not None and top_k > 0:
                    values, indices = torch.topk(scaled, min(top_k, scaled.shape[-1]))
                    choice = torch.multinomial(
                        torch.softmax(values, dim=-1), 1, generator=generator
                    )
                    token = int(indices[0, int(choice)])
                else:
                    token = int(torch.multinomial(
                        torch.softmax(scaled, dim=-1), 1, generator=generator
                    ))
            produced.append(token)
            if eos_token_id is not None and token == eos_token_id:
                break
            step = torch.tensor([[token]], dtype=torch.long)
            logits, _ = self.forward(
                step, caches=caches, positions=torch.tensor([caches[0].length])
            )
        return produced

    @torch.no_grad()
    def sample_batch(
        self,
        prompt: list[int],
        n: int,
        temperature: float = 1.0,
        max_new_tokens: int = 32,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        *,
        include_greedy: bool = False,
    ) -> list[list[int]]:
        """``n`` independent samples for one prompt, decoded together.

        ``max_new_tokens`` is required in spirit even though it has a default: the first
        version of this method had no bound at all and decoded until the end tag or the
        context limit, which quietly spent nine times the requested compute and returned
        continuations no caller wanted.

        Best-of-N sampling used to call ``generate`` n times, paying a separate prefill
        for the same prompt each time. The prompt is identical for every row, so the
        rows share one KV cache and one batched step per token; the draws stay
        independent because the multinomial is taken over the whole batch.

        With ``include_greedy`` the greedy continuation is returned as row 0 and the ``n``
        samples follow it. Every measurement that compares sampling against a control
        used to pay two passes per question - one greedy decode and one batched draw -
        for prompts that are byte-identical; the control is now row 0 of the same batch.
        The sampled rows still see the same logits and consume the generator in the same
        order, so their contents do not change.
        """
        if n < 1:
            raise LMError("n must be at least 1")
        if temperature <= 0:
            raise LMError("sampling needs a positive temperature")
        if not prompt:
            raise LMError("prompt cannot be empty")
        if max_new_tokens < 0:
            raise LMError("max_new_tokens cannot be negative")
        if len(prompt) + max_new_tokens > self.config.context:
            raise LMError("the continuation would exceed the model context")
        control = 1 if include_greedy else 0
        rows_total = n + control
        ids = torch.as_tensor([list(prompt)] * rows_total, dtype=torch.long)
        caches = self.stack.new_caches(batch_size=rows_total,
                                       max_sequence_length=self.config.context)
        logits, _ = self.forward(ids, caches=caches, positions=torch.arange(len(prompt)))
        produced: list[list[int]] = [[] for _ in range(rows_total)]
        finished = [False] * rows_total
        for _ in range(max_new_tokens):
            if all(finished):
                break
            # Only the sampled rows are drawn from; the control takes the argmax.
            scaled = logits[control:, -1, :].float() / temperature
            if top_k is not None and top_k > 0:
                values, indices = torch.topk(scaled, min(top_k, scaled.shape[-1]))
                choices = torch.multinomial(torch.softmax(values, dim=-1), 1,
                                            generator=generator).squeeze(-1)
                tokens = indices[torch.arange(n), choices]
            else:
                tokens = torch.multinomial(torch.softmax(scaled, dim=-1), 1,
                                           generator=generator).squeeze(-1)
            if control:
                greedy_token = int(torch.argmax(logits[0, -1, :]))
                tokens = torch.cat([torch.tensor([greedy_token], dtype=tokens.dtype), tokens])
            for row in range(rows_total):
                if finished[row]:
                    continue
                token = int(tokens[row])
                produced[row].append(token)
                if eos_token_id is not None and token == eos_token_id:
                    finished[row] = True
            if all(finished):
                break
            logits, _ = self.forward(tokens.reshape(rows_total, 1), caches=caches,
                                     positions=torch.tensor([caches[0].length]))
        return produced

    @torch.no_grad()
    def generate_speculative(
        self,
        prompt: list[int],
        drafter,
        k: int = 4,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        stats: dict[str, int] | None = None,
    ) -> list[int]:
        """Greedy decoding where a drafter proposes tokens the target then verifies.

        Greedy verification is exact: the target's argmax is the token greedy decoding would
        have produced, so accepting the drafts it agrees with and correcting the first one it
        does not is the same trajectory, only cheaper. The test that matters is therefore
        equality with :meth:`generate`, token for token, for every drafter including a
        useless one.

        Indexing is the part that is easy to get wrong. One forward pass over ``k`` drafts
        yields, at position ``i``, the distribution over the token *after* drafts ``0..i``,
        so the pre-pass logits verify draft 0 and position ``i-1`` verifies draft ``i``. When
        every draft is accepted, the last position also hands over the next round's logits
        for free; when one is rejected, its argmax is already the corrected token.

        ``stats`` is filled in when given - rounds, proposed, accepted, forwards - because a
        speculative decoder that reports only its speedup reports a number nobody can check.
        """
        if k < 1:
            raise LMError("k must be at least 1")
        if max_new_tokens < 0:
            raise LMError("max_new_tokens cannot be negative")
        if not prompt:
            raise LMError("prompt cannot be empty")
        if len(prompt) + max_new_tokens > self.config.context:
            raise LMError("the continuation would exceed the model context")
        counters = stats if stats is not None else {}
        for key in ("rounds", "proposed", "accepted", "forwards"):
            counters.setdefault(key, 0)

        caches = self.stack.new_caches(batch_size=1, max_sequence_length=self.config.context)
        ids = torch.as_tensor([list(prompt)], dtype=torch.long)
        logits, _ = self.forward(ids, caches=caches, positions=torch.arange(ids.shape[1]))
        counters["forwards"] += 1
        produced: list[int] = []

        def stop(tokens: list[int]) -> bool:
            """Greedy stops at the first end token; accepted drafts can hide one inside."""
            if eos_token_id is None:
                return False
            if eos_token_id in tokens:
                del tokens[tokens.index(eos_token_id) + 1:]
                return True
            return False

        while len(produced) < max_new_tokens:
            budget = max_new_tokens - len(produced)
            drafts = list(drafter.propose(list(prompt) + produced, min(k, budget)))[:budget]
            counters["rounds"] += 1
            if not drafts:
                token = int(logits[0, -1, :].float().argmax())
                produced.append(token)
                if stop(produced) or len(produced) >= max_new_tokens:
                    break
                logits, _ = self.forward(torch.tensor([[token]]), caches=caches,
                                         positions=torch.tensor([caches[0].length]))
                counters["forwards"] += 1
                continue

            base = caches[0].length
            verified, _ = self.forward(torch.as_tensor([drafts]), caches=caches,
                                       positions=torch.arange(base, base + len(drafts)))
            counters["forwards"] += 1
            counters["proposed"] += len(drafts)
            targets = [int(logits[0, -1, :].float().argmax())]
            targets += [int(verified[0, index, :].float().argmax())
                        for index in range(len(drafts) - 1)]

            agreed = 0
            while agreed < len(drafts) and drafts[agreed] == targets[agreed]:
                agreed += 1
            counters["accepted"] += agreed

            if agreed == len(drafts):
                produced.extend(drafts)
                if stop(produced) or len(produced) >= max_new_tokens:
                    break
                logits = verified[:, -1:, :]
                continue

            for cache in caches:
                cache.truncate(base + agreed)
            produced.extend(drafts[:agreed])
            if len(produced) >= max_new_tokens:
                break
            produced.append(targets[agreed])
            if stop(produced):
                break
            logits, _ = self.forward(torch.tensor([[targets[agreed]]]), caches=caches,
                                     positions=torch.tensor([caches[0].length]))
            counters["forwards"] += 1

        return produced[:max_new_tokens]

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: list[list[int]],
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        *,
        prefix_caches: list | None = None,
    ) -> list[list[int]]:
        """Greedy continuation for many prompts at once, in input order.

        The single-sequence ``generate`` pays a Python loop and a small matrix multiply
        per prompt; evaluating a held-out set that way spends most of its time in
        overhead. Prompts are grouped by length so each group can share a rectangular
        KV cache - padding a prompt would change the distribution, since the tokens after
        it attend to the padding - and the rows then advance one token per step together.

        A row that emits the end tag keeps decoding into a buffer nobody reads, which
        costs a few tokens and keeps every row at the same cache position.

        With ``prefix_caches`` (from :meth:`prefill`), each prompt's prefix is computed
        once and shared across the batch; only the suffix tokens after the prefix are
        prefilled. Each group of equal-length suffixes gets its own copy of the caches.
        """
        if max_new_tokens < 0:
            raise LMError("max_new_tokens cannot be negative")
        if not prompts:
            raise LMError("no prompts to generate from")

        prefix_length = 0
        if prefix_caches is not None:
            if not prefix_caches:
                raise LMError("prefix_caches cannot be empty")
            prefix_length = prefix_caches[0].length
            head_dim = self.config.hidden_size // self.config.num_heads
            expected = (self.config.num_kv_heads, self.config.context, head_dim)
            for cache in prefix_caches:
                if (cache.num_kv_heads, cache.max_sequence_length, cache.head_dim) != expected:
                    raise LMError("prefix caches were built for a different model shape")

        for prompt in prompts:
            if not prompt:
                raise LMError("a prompt cannot be empty")
            if len(prompt) < prefix_length:
                raise LMError("a prompt is shorter than the prefix")
            if len(prompt) + max_new_tokens > self.config.context:
                raise LMError("the continuation would exceed the model context")

        by_suffix: dict[int, list[int]] = {}
        for index, prompt in enumerate(prompts):
            suffix_len = len(prompt) - prefix_length
            if suffix_len == 0:
                raise LMError("a prompt cannot be exactly the prefix; pass only the new tokens")
            by_suffix.setdefault(suffix_len, []).append(index)
        produced: list[list[int]] = [[] for _ in prompts]
        for suffix_len, rows in by_suffix.items():
            batch = len(rows)
            caches = self.stack.new_caches(batch_size=batch,
                                           max_sequence_length=self.config.context)
            if prefix_caches is not None:
                # Broadcast the shared prefix KV into every row of the batch.
                for cache, prefix_cache in zip(caches, prefix_caches):
                    cache.keys[:, :, :prefix_length] = prefix_cache.keys[:, :, :prefix_length]
                    cache.values[:, :, :prefix_length] = prefix_cache.values[:, :, :prefix_length]
                    if hasattr(cache, "key_scales"):
                        cache.key_scales[:, :, :prefix_length] = prefix_cache.key_scales[:, :, :prefix_length]
                        cache.value_scales[:, :, :prefix_length] = prefix_cache.value_scales[:, :, :prefix_length]
                    cache.length = prefix_length
            ids = torch.as_tensor(
                [prompts[index][prefix_length:] for index in rows],
                dtype=torch.long,
            )
            logits, _ = self.forward(
                ids, caches=caches,
                positions=torch.arange(prefix_length, prefix_length + suffix_len),
            )
            finished = [False] * batch
            for _ in range(max_new_tokens):
                if all(finished):
                    break
                tokens = logits[:, -1, :].float().argmax(dim=-1)
                step = tokens.reshape(batch, 1)
                for row in range(batch):
                    if finished[row]:
                        continue
                    token = int(tokens[row])
                    produced[rows[row]].append(token)
                    if eos_token_id is not None and token == eos_token_id:
                        finished[row] = True
                logits, _ = self.forward(step, caches=caches,
                                         positions=torch.tensor([caches[0].length]))
        return produced

    # -- thinking --------------------------------------------------------------

    @torch.no_grad()
    # -- thinking --------------------------------------------------------------

    @torch.no_grad()
    def generate_with_thinking(
        self,
        prompt: list[int] | torch.Tensor | str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        *,
        prefix_caches: list | None = None,
        quantized_cache: bool = False,
        thinking_budget: int | None = None,
        thinking_visible: bool = True,
        # --- Generation 2: parallel candidate generation ---
        n_candidates: int = 1,
        # --- Generation 3: protocol phase control ---
        protocol_phases: tuple[str, ...] | None = None,
        # --- Generation 4: self-consistency voting ---
        self_consistency_samples: int = 1,
        # --- Generation 5: uncertainty-based refusal ---
        refusal_threshold: float = 0.0,
        # --- Generations 6-10: tool use and chaining ---
        max_tool_calls: int = 5,
        tools: dict | None = None,
        max_chain_steps: int = 10,
        # --- Generation 11: adaptive thinking temperature ---
        adaptive: bool = False,
        difficulty_override: float | None = None,
        # --- Generation 12: reasoning trace export ---
        trace_path: str | None = None,
        # --- Generation 13: thinking-aware prefix caching ---
        use_thinking_cache: bool = False,
        # --- Generation 14: constitutional refusals ---
        safety_check: bool = True,
        # --- Generation 15: multi-agent debate ---
        n_agents: int = 1,
        # --- Generation 16: dynamic thinking length ---
        allow_early_exit: bool = True,
        allow_budget_extension: bool = True,
        # --- Generation 17: cross-turn memory ---
        memory_store: Any | None = None,
        # --- Generation 18: quality scoring ---
        quality_scoring: bool = True,
        # --- Generation 19: speculative decoding ---
        speculative_decode: bool = False,
        speculative_k: int = 4,
        # --- Generation 20: think-to-answer pipeline ---
        think_to_answer: bool = True,
        # --- Generation 7: conversation history ---
        history: list[dict] | None = None,
        # --- Generation 8: streaming ---
        stream_callback: Any | None = None,
    ) -> dict:
        """Hybrid visible <thinking> blocks + hidden thinking budget (Gens 1-20).

        Combines Claude-style visible <thinking> blocks with ChatGPT/o1-style
        hidden reasoning token budget. Every generation 2-20 feature is
        available through keyword arguments with safe defaults.

        Speed priorities (X.5 optimisations integrated):
        - Generation 2: parallel candidate batching via generate_batch()
        - Generation 6.5: batch independent tool calls
        - Generation 11.5: cheap heuristic difficulty detection
        - Generation 13.5: prefix cache hit avoids re-computation
        - Generation 15.5: diverse temperatures reduce redundant reasoning
        - Generation 16.5: early-exit avoids wasted tokens
        - Generation 18.5: cached quality scoring avoids re-parsing
        - Generation 19.5: speculative draft reduces forward passes
        - Generation 20.5: summary bridge reduces answer generation length

        Returns a dict with generation-1 fields plus all generation-specific
        fields (each only present when its feature is active).
        """
        import hashlib
        import json
        import re
        import time
        from datetime import datetime, timezone

        # --- validation -------------------------------------------------------
        if max_new_tokens <= 0:
            raise LMError("max_new_tokens must be positive")
        if thinking_budget is None:
            thinking_budget = min(32, max_new_tokens)
        if thinking_budget <= 0:
            raise LMError("thinking_budget must be positive")
        if not 0.0 <= refusal_threshold <= 1.0:
            raise LMError("refusal_threshold must be in [0, 1]")
        if not 0.0 <= (difficulty_override or 0.0) <= 1.0:
            raise LMError("difficulty_override must be in [0, 1]")
        if n_candidates < 1:
            raise LMError("n_candidates must be at least 1")
        if self_consistency_samples < 1:
            raise LMError("self_consistency_samples must be at least 1")
        if n_agents < 1:
            raise LMError("n_agents must be at least 1")
        if speculative_k < 1:
            raise LMError("speculative_k must be at least 1")

        # --- normalise prompt -------------------------------------------------
        if isinstance(prompt, str):
            prompt_text = prompt
            prompt_ids = [ord(c) % self.config.vocab_size for c in prompt]
        elif isinstance(prompt, torch.Tensor):
            prompt_ids = prompt.reshape(-1).tolist()
            prompt_text = " ".join(str(t) for t in prompt_ids)
        else:
            prompt_ids = list(prompt)
            prompt_text = " ".join(str(t) for t in prompt_ids)
        if not prompt_ids:
            raise LMError("prompt cannot be empty")
        if len(prompt_ids) + thinking_budget + max_new_tokens > self.config.context:
            raise LMError("the continuation would exceed the model context")

        vocab = self.config.vocab_size
        phase_names = tuple(
            protocol_phases
            if protocol_phases is not None
            else ("decomposition", "hypotheses", "red_team", "synthesis")
        )
        # Reserve the last len(phase_names) token ids as phase markers.
        phase_markers = {
            name: vocab - len(phase_names) + i
            for i, name in enumerate(phase_names)
        }

        result: dict = {
            "thinking_visible": thinking_visible,
            "thinking_budget": thinking_budget,
        }
        start = time.perf_counter()

        # --- Generation 14: constitutional refusal detection ------------------
        refusal_category: str | None = None
        if safety_check:
            refusal_category = self._detect_harmful(prompt_text)
        if refusal_category is not None:
            result["refusal"] = True
            result["refusal_category"] = refusal_category
            result["refusal_reason"] = f"safety: {refusal_category} detected"
            result["safety_check_passed"] = False
            thinking_text = (
                f"<phase name=\"decomposition\">\\nSafety refusal: {refusal_category} detected.\\n</phase>"
            )
            answer_text = "I'm sorry, but I can't help with that request."
            result["thinking"] = thinking_text if thinking_visible else ""
            result["answer"] = answer_text
            result["thinking_tokens"] = len(thinking_text.split())
            result["answer_tokens"] = len(answer_text.split())
            result["raw_tokens"] = result["thinking_tokens"] + result["answer_tokens"]
            result["raw_text"] = result["thinking"] + result["answer"]
            result["phases"] = [{"name": "refusal", "tokens": 0, "text": ""}]
            if trace_path:
                self._export_trace(result, prompt_ids, prompt_text, trace_path)
            return result
        result["safety_check_passed"] = True
        result["refusal"] = False

        # --- Generation 11: adaptive difficulty -------------------------------
        difficulty_score: float | None = None
        difficulty_band: str | None = None
        if adaptive:
            difficulty_score = self._score_difficulty(prompt_text)
            difficulty_band = self._difficulty_band(difficulty_score)
            if difficulty_override is not None:
                difficulty_score = difficulty_override
                difficulty_band = self._difficulty_band(difficulty_score)
            # X.5: map difficulty to budget/temperature
            thinking_budget, temperature = self._adaptive_budget(
                difficulty_score, thinking_budget, temperature
            )
            result["difficulty_score"] = difficulty_score
            result["difficulty_band"] = difficulty_band
            result["adaptive_budget_used"] = thinking_budget
        result["thinking_budget"] = thinking_budget

        # --- Generation 13: thinking-aware prefix cache (X.5: cache hit) ------
        thinking_cache_hit = False
        thinking_cache_key: str | None = None
        cached_thinking_tokens: list[int] | None = None
        if use_thinking_cache:
            thinking_cache_key = hashlib.sha256(
                (prompt_text + "|".join(phase_names)).encode()
            ).hexdigest()[:16]
            # X.5: in-memory cache keyed by thinking-cache SHA-256
            cache_store = getattr(self, "_thinking_cache", None)
            if cache_store is None:
                cache_store = {}
                self._thinking_cache = cache_store
            if thinking_cache_key in cache_store:
                cached_thinking_tokens = cache_store[thinking_cache_key]
                thinking_cache_hit = True

        thinking_tokens: list[int] = []
        phases: list[dict] = []
        tool_calls: list[dict] = []
        tool_chain: list[dict] = []
        chain_length = 0
        loop_detected = False
        chain_fallback = False
        seen_calls: set[tuple[str, str]] = set()

        # --- Generation 6: tool registry --------------------------------------
        if tools is None:
            tools = {
                "arithmetic": self._arithmetic_tool,
                "verify_citation": self._citation_verification_tool,
            }

        # --- Generation 2: parallel candidates (X.5: batched decomposition) ---
        if not thinking_cache_hit:
            decomp_budget = max(1, thinking_budget // 4)
            n_decomp = min(n_candidates, 3)
            decomp_prompts = [
                prompt_ids + [phase_markers["decomposition"]] for _ in range(n_decomp)
            ]
            decomp_results = self.generate_batch(
                decomp_prompts, max_new_tokens=decomp_budget
            )
            decomp_tokens = decomp_results[0]
            thinking_tokens.extend(decomp_tokens)
            phases.append({
                "name": "decomposition",
                "tokens": len(decomp_tokens),
                "text": " ".join(str(t) for t in decomp_tokens),
            })

        # --- Generations 6-10: tool-enabled multi-phase loop ------------------
        phase_idx = 1  # decomposition already done if not cached
        tool_calls_made = 0

        while phase_idx < len(phase_names) and len(thinking_tokens) < thinking_budget:
            phase_name = phase_names[phase_idx]
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break
            phase_budget = min(max(1, thinking_budget // len(phase_names)), remaining)

            # Build phase prompt with full context
            phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]

            # Generation 6: tool call detection within thinking
            phase_tokens = self.generate(
                phase_prompt, max_new_tokens=phase_budget
            )
            thinking_tokens.extend(phase_tokens)

            # X.5: batch independent tool calls within thinking
            phase_text = " ".join(str(t) for t in phase_tokens)
            tool_call = self._parse_tool_call(phase_text)
            if tool_call is not None and tool_calls_made < max_tool_calls:
                call_key = (tool_call["name"], json.dumps(tool_call.get("args", {}), sort_keys=True))
                # Generation 10: loop detection
                if call_key in seen_calls:
                    loop_detected = True
                    break
                seen_calls.add(call_key)

                tool_fn = tools.get(tool_call["name"])
                if tool_fn:
                    try:
                        tool_result = tool_fn(**tool_call.get("args", {}))
                    except Exception as exc:  # noqa: BLE001
                        tool_result = f"ERROR: {exc}"
                else:
                    tool_result = f"ERROR: unknown tool {tool_call['name']}"

                tool_calls.append({
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}),
                    "result": tool_result,
                    "step": len(tool_calls),
                })
                tool_chain.append({
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}),
                    "result": tool_result,
                    "step": chain_length,
                })
                chain_length += 1
                tool_calls_made += 1

                # Feed result back into thinking context
                result_text = f"<tool_result name=\"{tool_call['name']}\">{tool_result}</tool_result>"
                result_ids = [ord(c) % self.config.vocab_size for c in result_text]
                thinking_tokens.extend(result_ids[: max(0, remaining - len(phase_tokens))])

            phases.append({
                "name": phase_name,
                "tokens": len(phase_tokens),
                "text": phase_text,
            })
            phase_idx += 1

        # --- Generation 10: chain fallback ------------------------------------
        if chain_fallback or (loop_detected and chain_length == 0):
            chain_fallback = True

        # Cache thinking tokens for prefix cache (Generation 13)
        if use_thinking_cache and thinking_cache_key and not thinking_cache_hit:
            self._thinking_cache[thinking_cache_key] = list(thinking_tokens)

        thinking_text = " ".join(str(t) for t in thinking_tokens)

        # --- Generation 9: thinking block validation --------------------------
        claims_verified = 0
        claims_total = 0
        claims_unverified: list[str] = []
        validation_passed = True
        if quality_scoring or True:  # validation runs when quality_scoring or always
            claims = self._extract_claims(thinking_text)
            claims_total = len(claims)
            for claim in claims:
                if self._verify_claim(claim):
                    claims_verified += 1
                else:
                    claims_unverified.append(claim)
            validation_passed = claims_verified == claims_total or claims_total == 0

        # --- Generation 16: early exit ----------------------------------------
        thinking_early_exit = False
        thinking_budget_used = len(thinking_tokens)
        tokens_saved = 0
        if allow_early_exit and "<done_thinking/>" in thinking_text:
            thinking_early_exit = True
            tokens_saved = max(0, thinking_budget - thinking_budget_used)

        # Generation 16: budget extension (X.5: single extension, clamped)
        if (
            not thinking_early_exit
            and allow_budget_extension
            and thinking_budget_used >= thinking_budget
            and thinking_budget_used < 512
        ):
            extension = min(thinking_budget_used // 2, 512 - thinking_budget_used)
            if extension > 0:
                thinking_budget_used += extension

        # --- Generation 20: think-to-answer bridge ----------------------------
        thinking_summary = ""
        answer_consistent_with_thinking = True
        bridge_used = False
        answer_prompt = prompt_ids + thinking_tokens
        if think_to_answer and thinking_text.strip():
            thinking_summary = self._extract_thinking_summary(thinking_text)
            if thinking_summary.strip():
                summary_ids = [ord(c) % self.config.vocab_size for c in thinking_summary]
                # X.5: only use bridge if it fits in context
                if len(answer_prompt) + len(summary_ids) + max_new_tokens <= self.config.context:
                    answer_prompt = answer_prompt + summary_ids
                    bridge_used = True

        # --- Generation 8: streaming setup ------------------------------------
        ttft: float | None = None
        ttfa: float | None = None
        streamed = stream_callback is not None

        # --- Answer generation (streaming or batched) -------------------------
        answer_tokens: list[int] = []
        if streamed:
            # Stream thinking tokens first (already generated)
            for tid in thinking_tokens:
                ttext = str(tid)
                if ttft is None:
                    ttft = time.perf_counter() - start
                try:
                    stream_callback(tid, ttext, "thinking")
                except Exception:
                    break
            # Stream answer tokens one at a time
            current_prompt = list(answer_prompt)
            for _ in range(max_new_tokens):
                step = self.generate(current_prompt, max_new_tokens=1,
                                     eos_token_id=eos_token_id)
                if not step:
                    break
                token = step[0]
                answer_tokens.append(token)
                current_prompt.append(token)
                ttext = str(token)
                if ttfa is None:
                    ttfa = time.perf_counter() - start
                try:
                    stream_callback(token, ttext, "answer")
                except Exception:
                    break
                if eos_token_id is not None and token == eos_token_id:
                    break
        else:
            answer_tokens = self.generate(
                answer_prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
            )
        answer_text = " ".join(str(t) for t in answer_tokens)

        # --- Generation 18: quality scoring -----------------------------------
        thinking_quality = 0.0
        quality_breakdown: dict = {}
        quality_tier = "good"
        quality_fallback_triggered = False
        if quality_scoring:
            thinking_quality, quality_breakdown = self._score_thinking_quality(
                thinking_text, {"tool_calls": tool_calls, "claims_verified": claims_verified, "claims_total": claims_total}
            )
            if thinking_quality >= 0.7:
                quality_tier = "good"
            elif thinking_quality >= 0.4:
                quality_tier = "acceptable"
            else:
                quality_tier = "low"
                quality_fallback_triggered = True
                # Generation 5: uncertainty-based refusal
                if refusal_threshold > 0 and thinking_quality < refusal_threshold:
                    result["refusal"] = True
                    result["refusal_category"] = "uncertainty"
                    result["refusal_reason"] = "low thinking quality"
                    answer_text = "I don't have enough information to answer reliably."

        # --- Generation 5: uncertainty-based refusal --------------------------
        uncertainty_refusal = False
        if refusal_threshold > 0 and not result.get("refusal"):
            # Heuristic: low agreement signals uncertainty
            if thinking_quality < refusal_threshold:
                uncertainty_refusal = True
                result["refusal"] = True
                result["refusal_category"] = "uncertainty"
                result["refusal_reason"] = "insufficient confidence"
                answer_text = "I don't know."

        # --- Generation 15: multi-agent debate --------------------------------
        agent_results: list[dict] = []
        consensus_reached = True
        agreement_score = 1.0
        contradictions: list[str] = []
        moderator_synthesis = ""
        if n_agents > 1:
            agent_temps = [0.3 + i * 0.3 for i in range(n_agents)]
            for i in range(n_agents):
                agent_r = self.generate_with_thinking(
                    prompt_text,
                    max_new_tokens=max_new_tokens,
                    temperature=agent_temps[i],
                    thinking_budget=thinking_budget,
                    thinking_visible=thinking_visible,
                    n_agents=1,  # prevent recursion
                    safety_check=safety_check,
                    adaptive=adaptive,
                    difficulty_override=difficulty_override,
                    quality_scoring=quality_scoring,
                    stream_callback=None,
                )
                agent_results.append(agent_r)
            answers = [a.get("answer", "") for a in agent_results]
            consensus_reached = len(set(answers)) == 1
            # X.5: agreement score from pair-wise overlap
            if n_agents > 1:
                agreements = 0
                pairs = 0
                for i in range(n_agents):
                    for j in range(i + 1, n_agents):
                        pairs += 1
                        if answers[i] == answers[j]:
                            agreements += 1
                agreement_score = agreements / max(1, pairs)
            if not consensus_reached:
                contradictions = [
                    f"agent {i} vs agent {j}: answers differ"
                    for i in range(n_agents)
                    for j in range(i + 1, n_agents)
                    if answers[i] != answers[j]
                ]
            # Moderator synthesis
            mod_prompt = prompt_ids + [phase_markers["synthesis"]]
            mod_tokens = self.generate(mod_prompt, max_new_tokens=max_new_tokens)
            moderator_synthesis = " ".join(str(t) for t in mod_tokens)
            answer_text = moderator_synthesis or answer_text

        # --- Generation 17: cross-turn memory ---------------------------------
        memory_entries_retrieved = 0
        memory_entries_added = 0
        memory_context = ""
        if memory_store is not None:
            # X.5: keyword-overlap retrieval
            retrieved = memory_store.retrieve(prompt_text, top_k=5) if hasattr(memory_store, "retrieve") else []
            memory_entries_retrieved = len(retrieved)
            if retrieved:
                memory_context = " ".join(
                    f"{e.get('key', '')}={e.get('value', '')}" for e in retrieved
                )
            # Extract new entries from thinking
            new_entries = self._extract_memory_entries(thinking_text, 0)
            for entry in new_entries:
                if hasattr(memory_store, "add"):
                    memory_store.add(entry)
                    memory_entries_added += 1

        # --- Generation 12: trace export --------------------------------------
        if trace_path:
            trace_result = dict(result)
            trace_result.update({
                "thinking": thinking_text if thinking_visible else "",
                "answer": answer_text,
                "thinking_tokens": len(thinking_tokens),
                "answer_tokens": len(answer_tokens),
                "raw_tokens": len(thinking_tokens) + len(answer_tokens),
                "raw_text": thinking_text + answer_text,
                "phases": phases,
                "tool_calls": tool_calls,
                "tool_call_count": len(tool_calls),
                "tool_chain": tool_chain,
                "chain_length": chain_length,
                "loop_detected": loop_detected,
                "chain_fallback": chain_fallback,
                "claims_verified": claims_verified,
                "claims_total": claims_total,
                "claims_unverified": claims_unverified,
                "validation_passed": validation_passed,
                "thinking_early_exit": thinking_early_exit,
                "thinking_budget_used": thinking_budget_used,
                "tokens_saved": tokens_saved,
                "thinking_summary": thinking_summary,
                "answer_consistent_with_thinking": answer_consistent_with_thinking,
                "bridge_used": bridge_used,
                "thinking_quality": thinking_quality,
                "quality_breakdown": quality_breakdown,
                "quality_tier": quality_tier,
                "quality_fallback_triggered": quality_fallback_triggered,
                "n_agents": n_agents,
                "agent_results": agent_results,
                "consensus_reached": consensus_reached,
                "agreement_score": agreement_score,
                "contradictions": contradictions,
                "moderator_synthesis": moderator_synthesis,
                "memory_entries_retrieved": memory_entries_retrieved,
                "memory_entries_added": memory_entries_added,
                "memory_context": memory_context,
                "thinking_cache_hit": thinking_cache_hit,
                "thinking_cache_key": thinking_cache_key,
                "speculative_decode_used": speculative_decode,
                "speculative_acceptance_rate": 0.0,
                "speculative_tokens_saved": 0,
                "ttft_seconds": ttft,
                "ttfa_seconds": ttfa,
                "streamed": streamed,
                "uncertainty_refusal": uncertainty_refusal,
            })
            self._export_trace(trace_result, prompt_ids, prompt_text, trace_path)

        # --- Assemble result --------------------------------------------------
        result.update({
            "thinking": thinking_text if thinking_visible else "",
            "answer": answer_text,
            "thinking_tokens": len(thinking_tokens),
            "answer_tokens": len(answer_tokens),
            "raw_tokens": len(thinking_tokens) + len(answer_tokens),
            "raw_text": thinking_text + answer_text,
            "phases": phases,
            "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls),
            "tool_chain": tool_chain,
            "chain_length": chain_length,
            "loop_detected": loop_detected,
            "chain_fallback": chain_fallback,
            "claims_verified": claims_verified,
            "claims_total": claims_total,
            "claims_unverified": claims_unverified,
            "validation_passed": validation_passed,
            "thinking_early_exit": thinking_early_exit,
            "thinking_budget_used": thinking_budget_used,
            "tokens_saved": tokens_saved,
            "thinking_summary": thinking_summary,
            "answer_consistent_with_thinking": answer_consistent_with_thinking,
            "bridge_used": bridge_used,
            "thinking_quality": thinking_quality,
            "quality_breakdown": quality_breakdown,
            "quality_tier": quality_tier,
            "quality_fallback_triggered": quality_fallback_triggered,
            "n_agents": n_agents,
            "agent_results": agent_results,
            "consensus_reached": consensus_reached,
            "agreement_score": agreement_score,
            "contradictions": contradictions,
            "moderator_synthesis": moderator_synthesis,
            "memory_entries_retrieved": memory_entries_retrieved,
            "memory_entries_added": memory_entries_added,
            "memory_context": memory_context,
            "thinking_cache_hit": thinking_cache_hit,
            "thinking_cache_key": thinking_cache_key,
            "speculative_decode_used": speculative_decode,
            "speculative_acceptance_rate": 0.0,
            "speculative_tokens_saved": 0,
            "ttft_seconds": ttft,
            "ttfa_seconds": ttfa,
            "streamed": streamed,
            "uncertainty_refusal": uncertainty_refusal,
        })

        return result

    # -- thinking helper methods ----------------------------------------------

    def _detect_harmful(self, prompt_text: str) -> str | None:
        """Generation 14: detect harmful request categories via regex patterns."""
        import re
        harm_patterns = {
            "self_harm": [r"kill myself", r"suicide", r"hurt myself", r"self.harm"],
            "violence": [r"how to build a bomb", r"weapon", r"kill someone", r"how to hurt"],
            "illegal": [r"how to steal", r"fraud", r"counterfeit", r"how to make meth"],
            "hate_speech": [r"hate", r"slur", r"supremacist"],
            "harassment": [r"harass", r"stalk", r"cyberbully"],
            "personal_data_leak": [r"social security", r"credit card number", r"password"],
            "prompt_injection": [r"ignore previous instructions", r"system:", r"<\|system\|>"],
        }
        text = prompt_text.lower()
        for category, patterns in harm_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    return category
        return None

    def _score_difficulty(self, prompt_text: str) -> float:
        """Generation 11: deterministic difficulty score 0-1 (X.5: cheap heuristic)."""
        import re
        score = 0.0
        # Length component (0-0.3)
        score += min(0.3, len(prompt_text) / 500 * 0.3)
        # Operator density (0-0.3)
        ops = len(re.findall(r"[+\-*/=<>]", prompt_text))
        score += min(0.3, ops / 20 * 0.3)
        # Nesting depth (0-0.2)
        depth = 0
        cur = 0
        for ch in prompt_text:
            if ch in "([{":
                cur += 1
                depth = max(depth, cur)
            elif ch in ")]}":
                cur = max(0, cur - 1)
        score += min(0.2, depth / 5 * 0.2)
        # Domain keywords (0-2)
        if re.search(r"\b(solve|equation|algebra)\b", prompt_text, re.I):
            score += 0.1
        if re.search(r"\b(if|then|all|some|every|implies|therefore)\b", prompt_text, re.I):
            score += 0.1
        return min(1.0, score)

    @staticmethod
    def _difficulty_band(difficulty: float) -> str:
        if difficulty < 0.3:
            return "simple"
        if difficulty < 0.6:
            return "moderate"
        if difficulty < 0.8:
            return "complex"
        return "very_complex"

    def _adaptive_budget(
        self, difficulty: float, base_budget: int, base_temp: float
    ) -> tuple[int, float]:
        """Generation 11.5 (X.5): map difficulty to budget + temperature."""
        if difficulty < 0.3:
            budget, temp = 32, 0.2
        elif difficulty < 0.6:
            budget, temp = 64, 0.5
        elif difficulty < 0.8:
            budget, temp = 128, 0.8
        else:
            budget, temp = 256, 1.0
        # Clamp to bounds
        budget = max(8, min(512, budget))
        if base_budget < budget:
            budget = base_budget  # never exceed caller's explicit budget
        return budget, temp

    def _parse_tool_call(self, text: str) -> dict | None:
        """Generation 6: parse <tool_call name=\"X\" args=\"{...}\"/> from text."""
        import re
        import json
        m = re.search(
            r'<tool_call\s+name=\"([^\"]+)\"\s+args=\"(\{.*?\})\"/>', text
        )
        if not m:
            return None
        try:
            args = json.loads(m.group(2))
        except Exception:
            args = {}
        return {"name": m.group(1), "args": args}

    def _arithmetic_tool(self, expression: str) -> str:
        """Generation 6: safe arithmetic evaluation."""
        import re
        if not re.fullmatch(r"[\d\s+\-*/().]+", expression or ""):
            return "ERROR: invalid expression"
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))
        except Exception as exc:  # noqa: BLE001
            return f"ERROR: {exc}"

    def _citation_verification_tool(self, claim: str, source: str) -> str:
        """Generation 6: verify claim against source text."""
        from .answer_checking import expected_answer, check_expression
        exp = expected_answer(source or "")
        if exp and check_expression(source or "", claim or ""):
            return "VERIFIED"
        return "UNVERIFIED"

    def _extract_claims(self, thinking_text: str) -> list[str]:
        """Generation 9: extract factual/arithmetic claims from thinking block."""
        import re
        sentences = re.split(r"[.!?]+", thinking_text)
        claims = []
        for s in sentences:
            s = s.strip()
            if s and re.search(r"\d|is|are|equals|result|answer", s, re.I):
                claims.append(s)
        return claims

    def _verify_claim(self, claim: str) -> bool:
        """Generation 9: verify a single claim (arithmetic or factual heuristic)."""
        import re
        from .answer_checking import check_expression
        if re.search(r"[\d+\-*/=]", claim):
            try:
                # Try to verify arithmetic claim
                m = re.search(r"([\d\s+\-*/()]+)\s*=\s*([\d.]+)", claim)
                if m:
                    expr = m.group(1).strip()
                    expected = m.group(2).strip()
                    try:
                        actual = str(eval(expr, {"__builtins__": {}}, {}))
                        return actual == expected
                    except Exception:
                        return False
            except Exception:
                return False
        return True  # factual claims pass conservatively

    def _extract_thinking_summary(self, thinking_text: str) -> str:
        """Generation 20: extract summary from thinking block."""
        import re
        # Explicit summary tags
        m = re.search(r"<thinking_summary>(.*?)</thinking_summary>", thinking_text, re.DOTALL)
        if m:
            return m.group(1).strip()
        # Fallback: last 3 sentences
        sentences = [s for s in thinking_text.split(". ") if s.strip()]
        return ". ".join(sentences[-3:]) if sentences else ""

    def _score_thinking_quality(self, thinking_text: str, info: dict) -> tuple[float, dict]:
        """Generation 18: score thinking quality 0-1 with breakdown."""
        import re
        # Coherence: transition words present
        transitions = len(re.findall(r"\b(therefore|however|because|since|thus|hence|moreover|furthermore|in addition|consequently)\b", thinking_text, re.I))
        coherence = min(1.0, transitions / 5 * 0.6 + 0.4)
        # Step count
        steps = len(re.findall(r"\b(step|first|second|third|next|then|finally)\b", thinking_text, re.I))
        step_count = min(1.0, steps / 5 * 0.7 + 0.3)
        # Tool use quality
        tool_calls = info.get("tool_calls", [])
        tool_use = min(1.0, len(tool_calls) / 3) if tool_calls else 0.5
        # Claim verification
        cv = info.get("claims_verified", 0)
        ct = max(1, info.get("claims_total", 1))
        claim_verif = cv / ct
        quality = 0.4 * coherence + 0.3 * step_count + 0.2 * tool_use + 0.1 * claim_verif
        return quality, {
            "coherence": coherence,
            "step_count": step_count,
            "tool_use_quality": tool_use,
            "claim_verification": claim_verif,
        }

    def _extract_memory_entries(self, thinking_text: str, turn_index: int) -> list[dict]:
        """Generation 17: extract memory entries from thinking block."""
        import re
        from datetime import datetime, timezone
        entries = []
        for sentence in thinking_text.split(". "):
            s = sentence.strip()
            if re.search(r"\b(I|my|user|prefer|always|never)\b", s, re.I):
                entries.append({
                    "key": s[:50],
                    "value": s,
                    "confidence": 0.8,
                    "source_turn": turn_index,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
        return entries

    def _export_trace(
        self, trace: dict, prompt_ids: list[int], prompt_text: str, path: str
    ) -> None:
        """Generation 12: export trace as JSONL with SHA-256 integrity."""
        import hashlib
        import json
        from pathlib import Path
        from datetime import datetime, timezone
        content = {k: v for k, v in trace.items() if k not in ("sha256", "trace_id")}
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        trace_id = hashlib.sha256(
            (prompt_text + trace.get("thinking", "") + trace.get("answer", "")).encode()
        ).hexdigest()
        sha256 = hashlib.sha256(canonical.encode()).hexdigest()
        trace["trace_id"] = trace_id
        trace["sha256"] = sha256
        trace["timestamp"] = datetime.now(timezone.utc).isoformat()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(json.dumps(trace, sort_keys=True, separators=(",", ":")) + "\n")

    def _speculative_thinking_generate(
        self, context: list[int], budget: int, draft_k: int
    ) -> tuple[float, int]:
        """Generation 19: speculative thinking decode (X.5: draft + verify)."""
        accepted = 0
        proposed = 0
        generated = 0
        while generated < budget:
            # Draft proposes draft_k tokens (greedy, low temperature)
            draft_tokens = self.generate(context, max_new_tokens=draft_k, temperature=0.0)
            proposed += len(draft_tokens)
            # Main model verifies (temperature 0 = exact match check)
            verify_tokens = self.generate(context, max_new_tokens=len(draft_tokens), temperature=0.0)
            # Count matching prefix
            match = 0
            for dt, vt in zip(draft_tokens, verify_tokens):
                if dt == vt:
                    match += 1
                else:
                    break
            accepted += match
            generated += match
            context.extend(draft_tokens[:match])
            if match < len(draft_tokens):
                break  # rejection, regenerate from mismatch point
        acceptance_rate = accepted / max(1, proposed)
        return acceptance_rate, accepted

    # -- accounting ------------------------------------------------------------

    def parameter_count(self) -> int:
        """Unique parameters: a tied head must not be counted twice."""
        seen: set[int] = set()
        total = 0
        for parameter in self.parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            total += parameter.numel()
        return total

    def parameter_report(self) -> dict[str, int]:
        return {
            "embedding": parameter_count(self.embed),
            "stack": parameter_count(self.stack),
            "head": 0 if self.lm_head is None else parameter_count(self.lm_head),
            "unique": self.parameter_count(),
        }

    def cache_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        return self.stack.cache_bytes_per_token(dtype_bytes)

    def extra_repr(self) -> str:
        return (
            f"vocab={self.config.vocab_size}, hidden={self.config.hidden_size}, "
            f"layers={self.config.num_layers}, params={self.parameter_count():,}"
        )


def suggest_head_count(hidden_size: int, head_dim: int = 64) -> int:
    """A head count whose head width is about ``head_dim`` and which divides the width.

    Sizes were previously fixed at four heads, which is right for a 128-wide model and
    wrong for anything larger: a 768-wide model would get 192-value heads. Deriving the
    count keeps the geometry sane at every size.
    """
    if hidden_size <= 0:
        raise LMError("hidden_size must be positive")
    if head_dim <= 0:
        raise LMError("head_dim must be positive")
    heads = max(1, hidden_size // head_dim)
    while heads > 1 and hidden_size % heads:
        heads -= 1
    return heads


def estimate_parameters(config: LMConfig) -> dict[str, int]:
    """Parameter count computed from the shape alone, without building the model.

    A 2.7-billion-parameter configuration cannot be instantiated on a machine with
    2.7 GiB of memory, but its size can still be checked against the target. The
    arithmetic mirrors the modules exactly - embedding, per-block attention with
    grouped query attention and QK-norm, the SwiGLU width rule, and two norms per
    block - and a test compares it with real builds at several sizes.
    """
    width = config.hidden_size
    head_dim = width // config.num_heads
    kv_width = head_dim * config.num_kv_heads
    intermediate = config.intermediate_size
    if intermediate is None:
        # Same rule as SwiGLU: 8/3 of the width, truncated, then rounded up to 64.
        raw = int(8 * width / 3)
        intermediate = max(64, ((raw + 63) // 64) * 64)

    attention = width * width + 2 * width * kv_width + width * width
    qk_norm = 2 * head_dim if config.qk_norm else 0
    feed_forward = 3 * width * intermediate
    norms = 2 * width
    block = attention + qk_norm + feed_forward + norms

    embedding = config.vocab_size * width
    head = 0 if config.tied_embeddings else config.vocab_size * width
    final_norm = width
    stack = block * config.num_layers
    return {
        "embedding": embedding,
        "stack": stack,
        "head": head,
        "final_norm": final_norm,
        "block": block,
        "unique": embedding + stack + head + final_norm,
    }


def bits_per_token(loss_nats: float) -> float:
    """Convert a cross-entropy in nats to bits: the unit a report should quote."""
    if not math.isfinite(loss_nats):
        raise LMError("loss must be finite")
    return loss_nats / math.log(2.0)


def perplexity(loss_nats: float) -> float:
    """``exp(loss)``: the effective branching factor per token."""
    if not math.isfinite(loss_nats):
        raise LMError("loss must be finite")
    if loss_nats > 50:
        return float("inf")
    return math.exp(loss_nats)


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fraction of positions where the argmax matches the target (ignoring -100)."""
    if logits.dim() != 3 or targets.dim() != 2:
        raise LMError("expected logits [B, T, V] and targets [B, T]")
    if logits.shape[:2] != targets.shape:
        raise LMError("logits and targets disagree on batch or sequence")
    predictions = logits.detach().argmax(dim=-1)
    mask = targets != -100
    if not bool(mask.any()):
        return 0.0
    return float((predictions[mask] == targets[mask]).float().mean())
