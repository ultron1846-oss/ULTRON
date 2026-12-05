"""Weight-only quantisation with the error it costs measured, not assumed.

A 7B model in bf16 is 14 GB, which is the difference between one GPU and two. The
standard fix is weight-only quantisation: keep the activations in bf16, store the
weights in 8 or 4 bits plus a scale per channel (or per group of channels), and
dequantise inside the matmul. Nothing about the architecture changes.

The trade is exact and measurable, which is the point of this module:

* **Bytes.** ``bits`` per weight instead of 16, plus ``32 / group_size`` bits of
  scale per weight. At 4 bits with groups of 128 that is 4.25 bits, a 3.76x
  reduction; the arithmetic is in :func:`quantized_bits_per_weight`.
* **Error.** Rounding to a grid with step ``scale`` gives at most ``scale / 2``
  error per weight. Per-channel scales make ``scale`` proportional to each
  channel's own range instead of the tensor's, which is why per-channel beats
  per-tensor by a wide margin on weights with a few loud channels. Both are
  computed by :func:`quantize` and reported by :func:`quantization_error`.
* **Groups.** Smaller groups shrink the error further at a small byte cost; the
  tests assert the ordering (group 32 < group 128 < per-tensor) rather than a
  specific number, because the constant depends on the weight distribution.

Deliberately absent: any quantised *kernel*. Torch's CPU path would dequantise and
call fp32 matmul, which is slower than bf16, so this module makes claims about
memory and error - both hardware-independent - and says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

__all__ = [
    "QuantizationError",
    "QuantizedTensor",
    "QuantizedLinear",
    "quantize",
    "dequantize",
    "quantization_error",
    "quantized_bits_per_weight",
    "compression_factor",
    "kv_cache_quantization_bytes",
    "symmetric_scale",
    "clip_outliers",
    "ErrorReport",
]


class QuantizationError(ValueError):
    """A quantisation request is invalid."""


def symmetric_scale(weight: torch.Tensor, dim: int, eps: float = 1e-8) -> torch.Tensor:
    """``max(|w|) / qmax`` along ``dim``: the tightest symmetric grid for the data."""
    if weight.numel() == 0:
        raise QuantizationError("cannot quantise an empty tensor")
    return weight.detach().abs().amax(dim=dim, keepdim=True).clamp_min(eps)


def _qmax(bits: int) -> int:
    if bits not in (2, 3, 4, 5, 6, 8):
        raise QuantizationError(f"unsupported bit width {bits}")
    return 2 ** (bits - 1) - 1


@dataclass(frozen=True)
class QuantizedTensor:
    """Integer codes plus the scales (and optional zeros) to undo the mapping."""

    codes: torch.Tensor
    scales: torch.Tensor
    bits: int
    group_size: int | None = None
    shape: tuple[int, ...] = ()

    @property
    def original_shape(self) -> tuple[int, ...]:
        return self.shape or tuple(self.codes.shape)

    def nbytes(self) -> int:
        """Bytes the codes need, at ``bits`` each, rounded up per row of codes."""
        values = self.codes.numel()
        code_bytes = (values * self.bits + 7) // 8
        return int(code_bytes + self.scales.numel() * self.scales.element_size())

    def dequantize(self) -> torch.Tensor:
        return dequantize(self)


def quantize(
    weight: torch.Tensor,
    bits: int = 8,
    *,
    group_size: int | None = None,
    per_channel: bool = True,
) -> QuantizedTensor:
    """Round ``weight`` onto a symmetric integer grid.

    ``per_channel=False`` uses a single scale for the whole tensor (the cheap,
    lossy option); ``group_size`` splits the last dimension into blocks with their
    own scale, which is what 4-bit formats like GGUF's ``Q4_K`` do.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise QuantizationError(f"unsupported bit width {bits}")
    if weight.numel() == 0:
        raise QuantizationError("cannot quantise an empty tensor")
    if group_size is not None and group_size <= 0:
        raise QuantizationError("group_size must be positive")
    value = weight.detach().float()
    qmax = _qmax(bits)

    if group_size is not None:
        if value.shape[-1] % group_size:
            raise QuantizationError(
                f"last dimension {value.shape[-1]} is not a multiple of group_size {group_size}"
            )
        grouped = value.reshape(*value.shape[:-1], -1, group_size)
        scales = symmetric_scale(grouped, dim=-1) / qmax
        codes = (grouped / scales).round().clamp(-qmax - 1, qmax).to(torch.int8)
        return QuantizedTensor(
            codes=codes, scales=scales, bits=bits, group_size=group_size, shape=tuple(weight.shape)
        )

    if per_channel:
        scales = symmetric_scale(value, dim=-1) / qmax
    else:
        scales = value.abs().max().clamp_min(1e-8).reshape(1) / qmax
    codes = (value / scales).round().clamp(-qmax - 1, qmax).to(torch.int8)
    return QuantizedTensor(codes=codes, scales=scales, bits=bits, shape=tuple(weight.shape))


def dequantize(tensor: QuantizedTensor) -> torch.Tensor:
    """Rebuild the float tensor the codes stand for."""
    codes = tensor.codes.float()
    if tensor.group_size is not None:
        grouped = codes * tensor.scales
        return grouped.reshape(*tensor.original_shape)
    return codes * tensor.scales


@dataclass(frozen=True)
class ErrorReport:
    """What a quantisation step cost in accuracy."""

    max_abs: float
    mean_abs: float
    relative_frobenius: float
    signal_to_noise_db: float
    bits: int

    def as_dict(self) -> dict[str, float]:
        return {
            "max_abs": self.max_abs,
            "mean_abs": self.mean_abs,
            "relative_frobenius": self.relative_frobenius,
            "signal_to_noise_db": self.signal_to_noise_db,
            "bits": float(self.bits),
        }


def quantization_error(weight: torch.Tensor, quantized: QuantizedTensor) -> ErrorReport:
    """Compare a tensor with its dequantised self, in absolute and relative terms."""
    reference = weight.detach().float()
    rebuilt = dequantize(quantized).float()
    difference = (reference - rebuilt).abs()
    denominator = reference.norm().clamp_min(1e-12)
    relative = float(difference.norm() / denominator)
    signal = float(reference.norm().pow(2))
    noise = float((reference - rebuilt).norm().pow(2))
    snr = 10.0 * torch.log10(torch.tensor(max(signal, 1e-30) / max(noise, 1e-30)))
    return ErrorReport(
        max_abs=float(difference.max()),
        mean_abs=float(difference.mean()),
        relative_frobenius=relative,
        signal_to_noise_db=float(snr),
        bits=quantized.bits,
    )


def quantized_bits_per_weight(bits: int, group_size: int | None = None) -> float:
    """Bits per weight including the scale: ``bits + 32 / group_size``."""
    _qmax(bits)
    if group_size is None:
        return float(bits)
    if group_size <= 0:
        raise QuantizationError("group_size must be positive")
    return bits + 32.0 / group_size


def compression_factor(bits: int, group_size: int | None = None, reference_bits: int = 16) -> float:
    """How many times smaller the weights are than ``reference_bits``-bit floats."""
    if reference_bits <= 0:
        raise QuantizationError("reference_bits must be positive")
    return reference_bits / quantized_bits_per_weight(bits, group_size)


def clip_outliers(weight: torch.Tensor, z: float = 6.0, dim: int = -1) -> torch.Tensor:
    """Clamp extreme values to ``z`` robust standard deviations before quantising.

    A single weight 20 standard deviations out stretches the scale for its whole
    channel and coarsens every other weight in it. Clipping costs a little accuracy
    on that one weight and buys resolution for thousands of others.

    The spread is estimated from the median absolute deviation, not the standard
    deviation: one outlier inflates ``std`` by enough that a ``4 sigma`` clamp sits
    at 36 for a unit-variance row, which clamps nothing. ``1.4826 * MAD`` estimates
    the same spread for Gaussian data and is unmoved by the value being clamped.
    """
    if z <= 0:
        raise QuantizationError("z must be positive")
    value = weight.detach().float()
    median = value.median(dim=dim, keepdim=True).values
    mad = (value - median).abs().median(dim=dim, keepdim=True).values.clamp_min(1e-12)
    spread = 1.4826 * mad
    return value.clamp(min=median - z * spread, max=median + z * spread)


class QuantizedLinear(nn.Module):
    """A linear layer whose weights live as integer codes.

    The forward dequantises, so on CPU it is *not* faster than bf16 - the claim is
    memory only. The module keeps a reference to the original float weight so a
    test can bound the output error against the unquantised layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 8,
        group_size: int | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise QuantizationError("layer sizes must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.register_buffer("scales", torch.ones(out_features, 1), persistent=True)
        self.register_buffer("codes", torch.zeros(out_features, in_features, dtype=torch.int8),
                             persistent=True)
        self.quantize_()

    @torch.no_grad()
    def quantize_(self, weight: torch.Tensor | None = None) -> None:
        """(Re)quantise from ``weight`` or from the current float parameters."""
        source = self.weight.detach() if weight is None else weight
        packed = quantize(source, self.bits, group_size=self.group_size)
        if packed.group_size is None:
            self.codes = packed.codes
            self.scales = packed.scales
        else:
            self.codes = packed.codes.reshape(self.out_features, -1)
            self.scales = packed.scales.reshape(self.out_features, -1)


    def dequantized_weight(self) -> torch.Tensor:
        if self.group_size is None:
            return self.codes.float() * self.scales
        grouped = self.codes.view(self.out_features, -1, self.group_size).float() * self.scales.unsqueeze(-1)
        return grouped.reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.dequantized_weight().to(x.dtype))

    def nbytes(self) -> int:
        """Bytes the packed weights occupy, scales included."""
        code_bytes = (self.codes.numel() * self.bits + 7) // 8
        return int(code_bytes + self.scales.numel() * self.scales.element_size())

    def reference_nbytes(self) -> int:
        return self.weight.numel() * 2  # bf16


def kv_cache_quantization_bytes(
    layers: int, kv_heads: int, head_dim: int, sequence: int, bits: int = 8, batch: int = 1
) -> int:
    """Cache bytes when the keys and values are stored at ``bits`` instead of 16.

    KV quantisation is a different trade from weight quantisation: it shrinks the
    cache, which allows longer contexts and more concurrent sequences, and it
    perturbs the *attention scores* rather than the weights, so the error shows up
    as a small change in the softmax rather than in every logit.
    """
    for name, value in (("layers", layers), ("kv_heads", kv_heads), ("head_dim", head_dim),
                        ("sequence", sequence), ("batch", batch)):
        if value <= 0:
            raise QuantizationError(f"{name} must be positive")
    _qmax(bits)
    values = 2 * layers * kv_heads * sequence * head_dim * batch
    code_bytes = (values * bits + 7) // 8
    scale_bytes = 2 * layers * sequence * 4  # one fp32 scale per row per side
    return int(code_bytes + scale_bytes)
