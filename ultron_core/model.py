from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from .config import NeuroSparseConfig
from .routing import SparseRouter, load_balance_loss, router_z_loss
from .memory import FastWeightMemory
from .predictive import PredictiveRefiner


class SparseExpert(nn.Module):
    def __init__(self, h: int, multiplier: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h, h * multiplier),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h * multiplier, h),
        )

    def forward(self, x):
        return self.net(x)


def _dispatch_sparse_experts(flat, weights, indices, experts):
    """Dispatch fixed top-k assignments after one expert-id sort.

    CUDA's one-argument torch.where/nonzero needs a dynamic output shape and
    synchronizes with the host. Sorting the fixed-size top-k assignment list
    lets the CUDA path replace one dynamic selection per expert with one
    small counts transfer per block. The CPU path keeps the simpler reference
    implementation because it does not pay device synchronization costs.
    """
    token_count, top_k = indices.shape
    assignment_experts = indices.reshape(-1)
    assignment_tokens = torch.arange(
        token_count, device=flat.device
    ).repeat_interleave(top_k)
    assignment_weights = weights.reshape(-1)

    order = torch.argsort(assignment_experts, stable=True)
    sorted_experts = assignment_experts.index_select(0, order)
    sorted_tokens = assignment_tokens.index_select(0, order)
    sorted_weights = assignment_weights.index_select(0, order)
    counts = torch.bincount(sorted_experts, minlength=len(experts)).cpu().tolist()

    dispatched = torch.zeros_like(flat)
    offset = 0
    for expert, count in zip(experts, counts):
        stop = offset + count
        if count:
            token_pos = sorted_tokens[offset:stop]
            values = expert(flat.index_select(0, token_pos))
            values = values * sorted_weights[offset:stop].unsqueeze(-1)
            dispatched.index_add_(0, token_pos, values)
        offset = stop
    return dispatched



def _causal_attention_with_mha_weights(
    attention, x, *, causal_mask=None, key_padding_mask=None,
    past_key_value=None, use_cache=False,
):
    """Run existing MHA projection weights through SDPA's causal fast path.

    Unpadded batches avoid allocating an S×S triangular mask. With padding,
    combine causal and key-validity masks; SDPA uses True=allowed, unlike MHA.
    Parameter names remain MultiheadAttention-compatible for existing checkpoints.

    ``past_key_value`` is a ``(key, value)`` pair already split into heads, with
    shape ``[batch, heads, past_sequence, head_dim]``. When supplied, the new
    chunk attends to the cached keys as well, so a decode step costs
    ``O(sequence)`` instead of ``O(sequence²)``. ``use_cache=True`` additionally
    returns the extended pair so the caller can keep appending.
    """
    batch, sequence, embed_dim = x.shape
    if attention.in_proj_weight is None:
        raise RuntimeError("ULTRON attention requires fused Q/K/V projection weights")
    qkv = F.linear(x, attention.in_proj_weight, attention.in_proj_bias)
    query, key, value = qkv.chunk(3, dim=-1)
    head_dim = embed_dim // attention.num_heads

    def split_heads(tensor):
        return tensor.reshape(batch, sequence, attention.num_heads, head_dim).transpose(1, 2)

    query, key, value = split_heads(query), split_heads(key), split_heads(value)
    past_length = 0
    if past_key_value is not None:
        if key_padding_mask is not None:
            raise ValueError(
                "key/value caching requires an unpadded batch: cached padding "
                "positions would be attended to by later steps"
            )
        past_key, past_value = past_key_value
        if not isinstance(past_key, torch.Tensor) or not isinstance(past_value, torch.Tensor):
            raise TypeError("past_key_value must be a pair of tensors")
        if (
            past_key.ndim != 4
            or past_key.shape[0] != batch
            or past_key.shape[1] != attention.num_heads
            or past_key.shape[3] != head_dim
            or past_value.shape != past_key.shape
        ):
            raise ValueError(
                "past_key_value must have shape [batch, heads, past_sequence, head_dim] "
                "matching the attention layer, with key and value equal"
            )
        if past_key.device != x.device or past_value.device != x.device:
            raise ValueError("past_key_value must be on the same device as the input")
        if past_key.dtype != key.dtype or past_value.dtype != value.dtype:
            raise ValueError("past_key_value must share the input dtype")
        past_length = past_key.shape[2]
        key = torch.cat((past_key, key), dim=2)
        value = torch.cat((past_value, value), dim=2)
    key_length = key.shape[2]
    present = (key, value) if use_cache else None

    if key_padding_mask is None:
        if past_length == 0:
            sdpa_mask = None
            is_causal = True
        elif sequence == 1:
            # A single new query may attend to every cached key: no mask needed.
            sdpa_mask = None
            is_causal = False
        else:
            # Chunked continuation: query i sits at absolute position
            # past_length + i and may see keys up to that position.
            query_positions = torch.arange(
                past_length, past_length + sequence, device=x.device
            ).unsqueeze(1)
            key_positions = torch.arange(key_length, device=x.device).unsqueeze(0)
            sdpa_mask = key_positions <= query_positions
            is_causal = False
    else:
        if causal_mask is None:
            causal_mask = torch.ones(
                (sequence, key_length), dtype=torch.bool, device=x.device
            ).triu(diagonal=past_length + 1)
        elif past_length:
            # A caller-built mask covers this chunk's keys only; cached keys are
            # in the past and therefore always visible.
            causal_mask = torch.cat((
                torch.zeros(sequence, past_length, dtype=torch.bool, device=x.device),
                causal_mask,
            ), dim=1)
        key_valid = ~key_padding_mask
        if past_length:
            key_valid = torch.cat((
                torch.ones(batch, past_length, dtype=torch.bool, device=x.device),
                key_valid,
            ), dim=1)
        sdpa_mask = key_valid[:, None, None, :] & (~causal_mask)[None, None, :, :]
        is_causal = False

    attended = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=sdpa_mask,
        dropout_p=attention.dropout if attention.training else 0.0,
        is_causal=is_causal,
    )
    attended = attended.transpose(1, 2).contiguous().reshape(batch, sequence, embed_dim)
    output = F.linear(attended, attention.out_proj.weight, attention.out_proj.bias)
    # Caching is opt-in so that every existing call site keeps a bare tensor.
    return (output, present) if use_cache else output


class NeuroSparseBlock(nn.Module):
    def __init__(self, c: NeuroSparseConfig):
        super().__init__()
        h = c.hidden_size
        self.attention_norm = nn.LayerNorm(h)
        self.attention = nn.MultiheadAttention(
            embed_dim=h,
            num_heads=c.num_attention_heads,
            dropout=c.dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(h)
        self.router = SparseRouter(h, c.num_experts, c.top_k)
        self.experts = nn.ModuleList([
            SparseExpert(h, c.expert_multiplier, c.dropout)
            for _ in range(c.num_experts)
        ])
        self.memory = FastWeightMemory(h, c.fast_memory_slots)
        self.refiner = PredictiveRefiner(h, c.max_refinements, c.halt_threshold)
        self.dropout = nn.Dropout(c.dropout)

    def forward(
        self, x, write_memory=False, causal_mask=None, key_padding_mask=None,
        write_mask=None, use_memory=True, use_refinement=True,
        past_key_value=None, use_cache=False,
    ):
        """Return ``(hidden, balance, error, steps, present, z_loss)``.

        ``present`` is ``None`` unless ``use_cache=True``. ``z_loss`` is the
        router's logit-norm penalty for this block, kept separate from the
        balance term so a run can report each auxiliary loss on its own.
        """
        # Pre-normalized causal self-attention is the sequence-mixing path.
        # True entries in PyTorch's boolean attention mask are disallowed.
        attention_input = self.attention_norm(x)
        attention_result = _causal_attention_with_mha_weights(
            self.attention, attention_input,
            causal_mask=causal_mask, key_padding_mask=key_padding_mask,
            past_key_value=past_key_value, use_cache=use_cache,
        )
        if use_cache:
            attention_output, present = attention_result
        else:
            attention_output, present = attention_result, None
        # Left-padded query rows can have no causally visible valid key. PyTorch
        # may return NaNs for those padded queries; they are never model targets.
        if key_padding_mask is not None:
            attention_output = attention_output.masked_fill(
                key_padding_mask.unsqueeze(-1), 0.0
            )
        x = x + self.dropout(attention_output)

        residual = x
        normalized = self.norm(x)
        logits, weights, indices = self.router(normalized)
        flat = normalized.reshape(-1, normalized.shape[-1])
        idx = indices.reshape(-1, indices.shape[-1])
        wt = weights.reshape(-1, weights.shape[-1])
        if flat.device.type == "cuda":
            dispatched = _dispatch_sparse_experts(flat, wt, idx, self.experts)
        else:
            # On CPU, retain the straightforward path; sorting assignments
            # would add overhead without removing host/device synchronization.
            dispatched = torch.zeros_like(flat)
            for expert_id, expert in enumerate(self.experts):
                token_pos, slot_pos = torch.where(idx == expert_id)
                if token_pos.numel() == 0:
                    continue
                values = expert(flat.index_select(0, token_pos)) * wt[token_pos, slot_pos].unsqueeze(-1)
                dispatched.index_add_(0, token_pos, values)

        if use_memory:
            memory_output = self.memory(x, write=write_memory, write_mask=write_mask)
        else:
            # Ablation path: bypass memory reads and writes entirely.
            memory_output = torch.zeros_like(x)
        mixed = dispatched.reshape_as(x) + memory_output
        if use_refinement:
            refined, error, steps = self.refiner(mixed, valid_mask=write_mask)
        else:
            # A disabled refiner contributes neither extra compute nor auxiliary loss.
            refined = mixed
            error = mixed.new_zeros(())
            steps = torch.zeros((), dtype=torch.long, device=mixed.device)
        # Router top-k guarantees valid, unique indices. Exclude padded rows
        # from the auxiliary balance objective as the main loss does.
        valid_rows = None if write_mask is None else write_mask.reshape(-1)
        balance = load_balance_loss(
            logits.reshape(-1, logits.shape[-1]),
            idx,
            valid_mask=valid_rows,
            validate_indices=False,
        )
        z_loss = router_z_loss(
            logits.reshape(-1, logits.shape[-1]), valid_mask=valid_rows
        )
        return residual + self.dropout(refined), balance, error, steps, present, z_loss


class NeuroSparseModel(nn.Module):
    def __init__(self, config: NeuroSparseConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embedding = nn.Embedding(
            config.max_sequence_length, config.hidden_size
        )
        self.blocks = nn.ModuleList([
            NeuroSparseBlock(config) for _ in range(config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.activation_checkpointing = False

    def set_activation_checkpointing(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("activation_checkpointing must be boolean")
        self.activation_checkpointing = enabled

    def reset_memory(self) -> None:
        """Clear mutable fast/episodic memory before processing a new independent example."""
        for block in self.blocks:
            block.memory.reset_memory()

    def forward(
        self,
        input_ids: torch.Tensor,
        write_memory: bool = False,
        attention_mask: torch.Tensor | None = None,
        *,
        use_memory: bool = True,
        use_refinement: bool = True,
        past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ):
        """Run the model, optionally continuing from a key/value cache.

        With ``past_key_values`` supplied, ``input_ids`` holds only the new
        tokens and position embeddings start after the cached prefix. When
        ``use_cache=True`` the returned mapping gains ``present_key_values``, a
        per-layer list of ``(key, value)`` tensors ready to be passed back in.
        """
        if not isinstance(use_memory, bool) or not isinstance(use_refinement, bool):
            raise TypeError("use_memory and use_refinement must be booleans")
        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean")
        if use_cache and self.activation_checkpointing and self.training:
            raise ValueError(
                "activation checkpointing recomputes blocks and cannot return a key/value cache"
            )
        if write_memory and not use_memory:
            raise ValueError("write_memory=True requires use_memory=True")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, sequence]")
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("batch and sequence dimensions must be non-empty")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must be integer")
        sequence_length = input_ids.shape[1]
        if write_memory and self.training and input_ids.shape[0] != 1:
            raise ValueError(
                "training-time memory writes require batch_size=1 because memory state "
                "is shared; reset_memory() between independent examples"
            )
        past_length = 0
        if past_key_values is not None:
            if isinstance(past_key_values, (str, bytes)):
                raise TypeError("past_key_values must be a sequence of (key, value) pairs")
            past_key_values = list(past_key_values)
            if len(past_key_values) != len(self.blocks):
                raise ValueError(
                    "past_key_values must contain one (key, value) pair per block"
                )
            if past_key_values:
                first_key = past_key_values[0][0]
                if not isinstance(first_key, torch.Tensor) or first_key.ndim != 4:
                    raise ValueError(
                        "each cached key must have shape [batch, heads, sequence, head_dim]"
                    )
                past_length = first_key.shape[2]
        if past_length + sequence_length > self.config.max_sequence_length:
            raise ValueError("sequence length exceeds max_sequence_length")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor):
                raise TypeError("attention_mask must be a boolean tensor")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must use torch.bool")
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same [batch, sequence] shape as input_ids")
            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must be on the same device")
            if not bool(attention_mask.any(dim=1).all()):
                raise ValueError("every sequence must contain at least one non-padding token")
            key_padding_mask = ~attention_mask
            write_mask = attention_mask
        else:
            key_padding_mask = None
            write_mask = None
        # CPU range checks are cheap; on CUDA, avoid synchronizing the device
        # just to inspect scalar min/max values. Embedding validates indices.
        if input_ids.device.type == "cpu" and (
            input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size
        ):
            raise ValueError("token id outside vocabulary")

        positions = torch.arange(
            past_length, past_length + sequence_length, device=input_ids.device
        )
        x = self.embedding(input_ids.long()) + self.position_embedding(positions).unsqueeze(0)
        # Unpadded batches use SDPA's causal flag and need no dense mask.
        causal_mask = None
        if key_padding_mask is not None:
            causal_mask = torch.ones(
                (sequence_length, sequence_length),
                dtype=torch.bool,
                device=input_ids.device,
            ).triu(diagonal=1)

        balances, errors, steps, presents, z_losses = [], [], [], [], []
        for layer_index, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[layer_index]
            if (self.activation_checkpointing and self.training
                    and torch.is_grad_enabled() and not write_memory):
                # Recompute block activations during backward to reduce saved
                # activation memory. Mutable memory writes remain unsupported.
                def block_forward(hidden, current_block=block):
                    # Checkpointing takes and returns tensors only: the cache slot
                    # is always None here, and the router penalty is a tensor the
                    # loss consumes, so it travels with the other four outputs.
                    hidden_out, balance, error, count, _present, z_loss = current_block(
                        hidden, write_memory=False, causal_mask=causal_mask,
                        key_padding_mask=key_padding_mask, write_mask=write_mask,
                        use_memory=use_memory, use_refinement=use_refinement,
                    )
                    return hidden_out, balance, error, count, z_loss
                x, balance, error, count, z_loss = activation_checkpoint(
                    block_forward, x, use_reentrant=False
                )
                present = None
            else:
                x, balance, error, count, present, z_loss = block(
                    x, write_memory=write_memory, causal_mask=causal_mask,
                    key_padding_mask=key_padding_mask, write_mask=write_mask,
                    use_memory=use_memory, use_refinement=use_refinement,
                    past_key_value=layer_past, use_cache=use_cache,
                )
            presents.append(present)
            balances.append(balance)
            errors.append(error)
            steps.append(count.to(x.dtype))
            z_losses.append(z_loss)
        logits = self.lm_head(self.final_norm(x))
        output = {
            "logits": logits,
            "load_balance_loss": torch.stack(balances).mean(),
            "prediction_error": torch.stack(errors).mean(),
            "refinement_steps": torch.stack(steps).float().mean(),
            "router_z_loss": torch.stack(z_losses).mean(),
        }
        if use_cache:
            output["present_key_values"] = presents
        return output

    def active_parameter_fraction(self) -> float:
        # Expert-only selection ratio; not full-model active parameter fraction.
        return self.config.top_k / self.config.num_experts
