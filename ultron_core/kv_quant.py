"""The KV cache at a byte a value instead of four.

A decoder's cache grows with every token, and at serving time it is often the larger of the
two memory terms. Storing keys and values as int8 with one scale per position cuts the cache
to a quarter of its float32 size on paper; the question this module exists to answer is
whether attention still works when the bytes come back.

The scheme is deliberately the simplest one that is honest about its error: per position and
per head, ``scale = max|v| / 127``, ``q = round(v / scale)``, and the reconstruction error is
at most half a step, which is reported rather than assumed. A more elaborate grouping would
buy accuracy the measurements do not currently need; see ``docs/GENERATIONS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

__all__ = [
    "QuantizedKVCacheError",
    "QuantizedKVCache",
    "quantize",
    "INT8_LEVELS",
]

#: Symmetric signed levels: values are stored in [-127, 127] so the range stays symmetric
#: and a zero row quantises to zero.
INT8_LEVELS = 127


class QuantizedKVCacheError(ValueError):
    """The cache was asked for more positions than it has, or built with nonsense."""


def quantize(values: torch.Tensor, levels: int = INT8_LEVELS) -> tuple[torch.Tensor, float]:
    """Quantise the last dimension's magnitude per position, returning the values and step.

    The step is returned so callers can state the error bound instead of implying exactness:
    ``abs(float32 - int8) <= step / 2``, and a zero row has zero error by construction.
    """
    if levels < 1:
        raise QuantizedKVCacheError(f"levels must be positive, got {levels!r}")
    magnitude = values.abs().amax(dim=-1, keepdim=True)
    scale = magnitude / levels
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantised = torch.round(values / safe).clamp(-levels, levels)
    restored = quantised * safe
    step = float(scale.max()) if scale.numel() else 0.0
    return restored, step


@dataclass
class QuantizedKVCache:
    """A KV cache holding int8 values with one float32 scale per position and head."""

    batch_size: int
    num_kv_heads: int
    max_sequence_length: int
    head_dim: int
    levels: int = INT8_LEVELS
    device: torch.device | str = "cpu"
    keys: torch.Tensor = field(init=False)
    values: torch.Tensor = field(init=False)
    key_scales: torch.Tensor = field(init=False)
    value_scales: torch.Tensor = field(init=False)
    length: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        for name, value in (("batch_size", self.batch_size),
                            ("num_kv_heads", self.num_kv_heads),
                            ("max_sequence_length", self.max_sequence_length),
                            ("head_dim", self.head_dim)):
            if value <= 0:
                raise QuantizedKVCacheError(f"{name} must be positive, got {value!r}")
        if self.levels < 1:
            raise QuantizedKVCacheError(f"levels must be positive, got {self.levels!r}")
        shape = (self.batch_size, self.num_kv_heads, self.max_sequence_length, self.head_dim)
        self.keys = torch.zeros(shape, dtype=torch.int8, device=self.device)
        self.values = torch.zeros(shape, dtype=torch.int8, device=self.device)
        scale_shape = (self.batch_size, self.num_kv_heads, self.max_sequence_length, 1)
        self.key_scales = torch.ones(scale_shape, dtype=torch.float16, device=self.device)
        self.value_scales = torch.ones(scale_shape, dtype=torch.float16, device=self.device)

    @property
    def dtype(self) -> torch.dtype:
        """The dtype the attention sees; the storage is int8, the read is float32."""
        return torch.float32

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store one or more positions at int8 and return the whole valid prefix, dequantised."""
        steps = keys.shape[-2]
        end = self.length + steps
        if end > self.max_sequence_length:
            raise QuantizedKVCacheError(
                f"cache holds {self.max_sequence_length} positions; {end} requested")
        for value, storage, scale_store in ((keys, self.keys, self.key_scales),
                                            (values, self.values, self.value_scales)):
            magnitude = value.abs().amax(dim=-1, keepdim=True)
            scale = magnitude / self.levels
            safe = torch.where(scale > 0, scale, torch.ones_like(scale))
            storage[:, :, self.length:end] = torch.round(value / safe).clamp(
                -self.levels, self.levels).to(torch.int8)
            scale_store[:, :, self.length:end] = safe
        self.length = end
        return self._dequantise(None, end)

    def _dequantise(self, _: None, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        keys = self.keys[:, :, :end].to(torch.float32) * self.key_scales[:, :, :end].float()
        values = self.values[:, :, :end].to(torch.float32) * self.value_scales[:, :, :end].float()
        return keys, values

    def truncate(self, length: int) -> None:
        """Give back positions after a rejected draft, as the float32 cache does."""
        if not 0 <= length <= self.length:
            raise QuantizedKVCacheError(
                f"cannot truncate {self.length} positions to {length}")
        self.length = length

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        """Bytes actually held: the int8 buffers plus their half-precision scales.

        The scale type is part of the design, not a detail: one float32 scale per position
        costs as much as four int8 values, which at a head dimension of four erases the
        saving entirely. Half precision halves that overhead, and a scale only has to
        distinguish 127 levels of a magnitude the next position also reports.
        """
        positions = self.length
        element = 1
        scale_bytes = 2
        data = 2 * self.batch_size * self.num_kv_heads * positions * self.head_dim * element
        scales = 2 * self.batch_size * self.num_kv_heads * positions * scale_bytes
        return data + scales

    def float32_equivalent_bytes(self) -> int:
        """What the same positions would cost in a float32 cache, for the comparison."""
        return 2 * self.batch_size * self.num_kv_heads * self.length * self.head_dim * 4

    @property
    def compression_ratio(self) -> float:
        stored = self.nbytes()
        return self.float32_equivalent_bytes() / stored if stored else 0.0
