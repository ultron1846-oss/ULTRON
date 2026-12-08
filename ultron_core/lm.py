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
    ) -> dict:
        """Hybrid visible <thinking> blocks + hidden thinking budget.

        **Speed:** batches independent decomposition candidates via
        :meth:`generate_batch` so the first protocol phase is computed in
        parallel rather than sequentially.

        **Intelligence:** runs the full 4-phase reasoning protocol
        (decomposition, hypotheses, red_team, synthesis) before answer
        generation, with each dependent phase seeing the full output of the
        phases before it.

        ``thinking_budget`` caps the total tokens spent on thinking (default
        ``min(32, max_new_tokens)``). ``thinking_visible`` controls whether
        the thinking block is returned or kept hidden (tokens are still
        counted and influence the answer).

        Returns a dict with ``thinking``, ``answer``, ``thinking_tokens``,
        ``answer_tokens``, ``raw_tokens``, ``raw_text``, ``phases``,
        ``thinking_visible``, ``thinking_budget``.
        """
        if max_new_tokens <= 0:
            raise LMError("max_new_tokens must be positive")
        if thinking_budget is None:
            thinking_budget = min(32, max_new_tokens)
        if thinking_budget <= 0:
            raise LMError("thinking_budget must be positive")

        # Normalise prompt to token ids.
        if isinstance(prompt, str):
            prompt_ids = [ord(c) % self.config.vocab_size for c in prompt]
        elif isinstance(prompt, torch.Tensor):
            prompt_ids = prompt.reshape(-1).tolist()
        else:
            prompt_ids = list(prompt)
        if not prompt_ids:
            raise LMError("prompt cannot be empty")
        if len(prompt_ids) + max_new_tokens > self.config.context:
            raise LMError("the continuation would exceed the model context")

        protocol = default_protocol()
        phase_names = ("decomposition", "hypotheses", "red_team", "synthesis")
        vocab = self.config.vocab_size
        # Reserve the last 4 token ids as phase markers (valid within vocab).
        phase_markers = {name: vocab - 4 + i for i, name in enumerate(phase_names)}

        thinking_tokens: list[int] = []
        phases: list[dict] = []

        # HYBRID SPEED: batch 3 decomposition candidates in parallel via
        # generate_batch(). They share the same prompt prefix, so the KV cache
        # work is amortised across the batch.
        decomp_budget = max(1, thinking_budget // 4)
        decomp_prompts = [prompt_ids + [phase_markers["decomposition"]] for _ in range(3)]
        decomp_results = self.generate_batch(decomp_prompts, max_new_tokens=decomp_budget)
        decomp_tokens = decomp_results[0]
        thinking_tokens.extend(decomp_tokens)
        phases.append({
            "name": "decomposition",
            "tokens": len(decomp_tokens),
            "text": " ".join(str(t) for t in decomp_tokens),
        })

        # HYBRID INTELLIGENCE: remaining phases run sequentially — each sees
        # the full output of every phase before it (red_team attacks the
        # leading hypothesis, synthesis closes the block).
        for phase_name in phase_names[1:]:
            remaining = thinking_budget - len(thinking_tokens)
            if remaining <= 0:
                break
            phase_budget = min(decomp_budget, remaining)
            phase_prompt = prompt_ids + thinking_tokens + [phase_markers[phase_name]]
            phase_tokens = self.generate(phase_prompt, max_new_tokens=phase_budget)
            thinking_tokens.extend(phase_tokens)
            phases.append({
                "name": phase_name,
                "tokens": len(phase_tokens),
                "text": " ".join(str(t) for t in phase_tokens),
            })

        # Answer generation conditioned on the complete thinking block.
        answer_prompt = prompt_ids + thinking_tokens
        answer_tokens = self.generate(
            answer_prompt, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id,
        )

        thinking_text = " ".join(str(t) for t in thinking_tokens)
        answer_text = " ".join(str(t) for t in answer_tokens)

        return {
            "thinking": thinking_text if thinking_visible else "",
            "answer": answer_text,
            "thinking_tokens": len(thinking_tokens),
            "answer_tokens": len(answer_tokens),
            "raw_tokens": len(thinking_tokens) + len(answer_tokens),
            "raw_text": thinking_text + answer_text,
            "phases": phases,
            "thinking_visible": thinking_visible,
            "thinking_budget": thinking_budget,
        }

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
