"""Cost a model too large to train here, with arithmetic instead of adjectives.

The repository trains a ~1M-parameter model because that is what two CPU cores can
optimise. This tool answers the obvious next question - "what would a few billion
parameters actually take?" - by costing reference configurations exactly:

* parameter counts, verified two ways (analytic and a meta-device build);
* the mixed-precision and fp32 optimiser footprints, in GiB;
* FLOPs per token and the total for a Chinchilla-sized run;
* accelerator-hours at a stated effective throughput, and CPU-years at the throughput
  this container measured;
* whether the run fits the memory this machine reports.

Usage
-----
    python3 tools/scale_report.py                      # the 1b / 3b / 7b presets
    python3 tools/scale_report.py --presets 3b         # one of them
    python3 tools/scale_report.py --sweep-dir /tmp/ultron-sweep   # + measured fit

Nothing here allocates a large tensor: the models are built on the meta device.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.scale import (  # noqa: E402
    PRESETS,
    ScaleError,
    ScalingPoint,
    available_memory_bytes,
    chinchilla_tokens,
    feasibility,
    fit_scaling_law,
    predicted_loss,
    training_flops,
    training_footprint,
    verify_parameter_count,
)

#: Effective throughput per accelerator, deliberately modest: an H100's bf16 peak is
#: about 990 TFLOP/s and a well-tuned run sustains roughly 40% of it.
ACCELERATOR_TFLOPS = 400.0
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_YEAR = 365.25 * 24 * SECONDS_PER_HOUR


def cost_row(name: str, config, measured_tokens_per_second: tuple[float, float]) -> dict:
    analytic, torch_count = verify_parameter_count(config)
    if analytic != torch_count:
        raise ScaleError(f"parameter counts disagree for {name}: {analytic} vs {torch_count}")
    tokens = chinchilla_tokens(analytic)
    flops = training_flops(config, tokens)
    mixed = training_footprint(config, 1, config.context)
    plain = training_footprint(config, 1, config.context, weights_bytes=4,
                              master_bytes=4, gradient_bytes=4, moment_bytes=4)
    verdict = feasibility(config, 1, config.context)

    # CPU throughput extrapolated from a measured run: cost per token scales with
    # parameters for the dense matmuls, so tokens/second scales roughly inversely.
    reference_rate, reference_parameters = measured_tokens_per_second
    cpu_tokens_per_second = reference_rate * reference_parameters / analytic
    cpu_years = tokens / cpu_tokens_per_second / SECONDS_PER_YEAR
    accelerator_hours = flops / (ACCELERATOR_TFLOPS * 1e12) / SECONDS_PER_HOUR

    return {
        "preset": name,
        "parameters": analytic,
        "tokens": tokens,
        "flops": flops,
        "flops_per_token": flops // tokens,
        "mixed_precision_gib": mixed.total / 2**30,
        "weights_gib": mixed.weights / 2**30,
        "optimiser_gib": mixed.optimiser / 2**30,
        "fp32_gib": plain.total / 2**30,
        "fits_this_machine": verdict["verdict"] == "fits",
        "machine_ratio": verdict["ratio"],
        "accelerator_hours": accelerator_hours,
        "cpu_years": cpu_years,
    }


def markdown(rows: list[dict], available_gib: float) -> str:
    lines = [
        f"Memory on this machine: **{available_gib:.1f} GiB** available.",
        "",
        "| Preset | Parameters | Chinchilla tokens | Training FLOPs | bf16 state | fp32 state "
        "| Accelerator-hours @ 400 TFLOP/s | CPU-years here | Fits here |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['preset']} | {row['parameters']:,} | {row['tokens']:,} | "
            f"{row['flops']:.2e} | {row['mixed_precision_gib']:.1f} GiB | "
            f"{row['fp32_gib']:.1f} GiB | {row['accelerator_hours']:,.0f} | "
            f"{row['cpu_years']:,.0f} | {'yes' if row['fits_this_machine'] else 'no'} |"
        )
    return "\n".join(lines)


def sweep_fit(directory: Path) -> dict | None:
    """Fit the measured runs, if a sweep directory is present."""
    points = []
    for path in sorted(directory.glob("*/metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        points.append(ScalingPoint(
            parameters=float(data["model"]["unique"]),
            tokens=float(data["summary"]["tokens"]),
            loss=float(data["validation_loss"]),
        ))
    if len(points) < 3:
        return None
    fit = fit_scaling_law(points)
    fit["sources"] = [str(path.parent.name) for path in sorted(directory.glob("*/metrics.json"))]
    return fit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", default=list(PRESETS),
                        choices=sorted(PRESETS))
    parser.add_argument("--throughput", nargs=2, type=float, metavar=("TOKENS_PER_S", "PARAMETERS"),
                        default=(6156.7, 886_144),
                        help="a measured (tokens/second, parameters) pair to extrapolate from")
    parser.add_argument("--sweep-dir", default=None,
                        help="directory of train_ultron.py outputs to fit a scaling law to")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)

    rows = [cost_row(name, PRESETS[name], tuple(args.throughput)) for name in args.presets]
    fit = sweep_fit(Path(args.sweep_dir)) if args.sweep_dir else None
    payload = {"rows": rows, "available_gib": available_memory_bytes() / 2**30, "fit": fit}

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(markdown(rows, payload["available_gib"]))
    if fit is not None:
        print()
        print(f"Measured runs fitted: {', '.join(fit['sources'])}")
        print(f"L(N) = {fit['irreducible_loss']:.3f} + {fit['coefficient']:.1f}·N^-"
              f"{fit['exponent']:.3f}, R² = {fit['r_squared']:.4f}, "
              f"RMS residual {fit['rms_residual']:.4f} nats")
        if fit["at_search_boundary"]:
            print("The exponent sat on the edge of the search range, so these few points "
                  "do not determine it and nothing is extrapolated.")
        else:
            print("Predicted held-out loss at 1B parameters (a guess, not a measurement): "
                  f"{predicted_loss(fit, 1e9):.2f} nats/token")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
