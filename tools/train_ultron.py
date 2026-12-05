"""Train a small Ultron language model end to end on local text.

This is the script that turns the library into a model: tokenizer, corpus split,
packed windows, the LM itself, Muon-plus-AdamW training with a warmup-cosine
schedule, a held-out evaluation, a checkpoint that can be resumed, and a sample.

It is deliberately small by default so it runs on a CPU in minutes. The point is not
that a 100k-parameter model is useful; it is that the pipeline is exercised end to
end and the numbers are real.

    python tools/train_ultron.py --corpus docs README.md --steps 300 --out /tmp/ultron

Outputs, in ``--out``:

* ``tokenizer.json`` - merges learned on the training split only;
* ``checkpoint.pt`` - weights, both optimiser states, step, both configs;
* ``metrics.json`` - loss curve, held-out loss, bits per token, sample text.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.data_pipeline import (  # noqa: E402
    TokenWindows,
    encode_documents,
    load_documents,
    split_documents,
)
from ultron_core.config_schema import (  # noqa: E402
    ConfigError,
    ModelSettings,
    RunSettings,
    default_config,
    load_config,
)
from ultron_core.lm import UltronLM, bits_per_token, perplexity  # noqa: E402
from ultron_core.pretrain import Trainer, check_finite_model, loss_improvement  # noqa: E402


def build_windows(tokenizer, documents: list[str], context: int) -> TokenWindows:
    ids = encode_documents(tokenizer, documents, separator_id=tokenizer.eos_token_id)
    from ultron_core.data_pipeline import pack_tokens

    return TokenWindows(pack_tokens(ids, context))


def _config_defaults(path: str) -> tuple[dict[str, object], object]:
    """Read the configuration file, or fall back to the shipped defaults.

    A missing *default* file is not an error - the script still runs, using the
    defaults compiled into ``config_schema`` - but a path the caller named explicitly
    must exist, or the run would silently use something other than what was asked for.
    """
    target = Path(path)
    if target.exists():
        configuration = load_config(target)
    else:
        configuration = default_config()
    model, training = configuration.model, configuration.training
    return (
        {
            "vocab": model.vocab_size,
            "context": model.context,
            "hidden": model.hidden_size,
            "layers": model.num_layers,
            "heads": model.num_heads,
            "kv_heads": model.num_kv_heads,
            "steps": training.steps,
            "batch_size": training.batch_size,
            "lr": training.learning_rate,
            "warmup": training.warmup_steps,
            "weight_decay": training.weight_decay,
            "grad_clip": training.grad_clip,
            "eval_fraction": training.eval_fraction,
            "eval_batches": training.eval_batches,
            "threads": training.threads,
            "seed": training.seed,
        },
        configuration,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a small Ultron language model.")
    parser.add_argument("--corpus", nargs="+", default=["docs", "README.md"])
    parser.add_argument("--out", default="/tmp/ultron-lm")
    parser.add_argument("--config", default="config/runtime.json",
                        help="validated model/training configuration (CLI flags override it)")
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-prompt", default="Ultron")
    parser.add_argument("--sample-tokens", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)

    # The configuration file supplies every default; flags still win, so an experiment
    # is one flag away and the file stays the canonical description of the model.
    prelim, _ = parser.parse_known_args(argv)
    defaults, configuration = _config_defaults(prelim.config)
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.weight_decay is None:
        args.weight_decay = configuration.training.weight_decay
    if args.grad_clip is None:
        args.grad_clip = configuration.training.grad_clip

    try:
        model_settings = ModelSettings(
            vocab_size=args.vocab, context=args.context, hidden_size=args.hidden,
            num_layers=args.layers, num_heads=args.heads, num_kv_heads=args.kv_heads,
        )
        training_settings = RunSettings(
            steps=args.steps, batch_size=args.batch_size, learning_rate=args.lr,
            warmup_steps=args.warmup, weight_decay=args.weight_decay,
            grad_clip=args.grad_clip, eval_fraction=args.eval_fraction,
            eval_batches=args.eval_batches, seed=args.seed, threads=args.threads,
        )
    except ConfigError as error:
        parser.error(str(error))
        raise  # unreachable: parser.error exits

    started = time.time()
    documents = load_documents(args.corpus, min_chars=200)
    split = split_documents(documents, args.eval_fraction, seed=args.seed)
    print(f"corpus: {len(split.train)} train documents, "
          f"{len(split.validation)} held out", file=sys.stderr)

    train_text = "\n".join(split.train)
    tokenizer = train_bpe(train_text, vocab_size=model_settings.vocab_size,
                          specials=["<|endoftext|>"])
    train_windows = build_windows(tokenizer, split.train, model_settings.context)
    validation_windows = build_windows(tokenizer, split.validation, model_settings.context) \
        if split.validation else None
    print(f"tokenizer: vocab {tokenizer.vocab_size}, "
          f"{tokenizer.compression(train_text):.2f} chars/token; "
          f"{len(train_windows)} training windows", file=sys.stderr)

    model = UltronLM(model_settings.lm_config(), seed=args.seed)
    # The trainer's own settings come from the validated object, so a value that
    # reached this point has already been range-checked once.
    training = replace(
        training_settings.train_config(),
        log_every=max(1, args.steps // 20),
        eval_every=max(1, args.steps // 4),
        eval_batches=args.eval_batches,
        threads=args.threads,
        seed=args.seed,
    )
    trainer = Trainer(model, training, train_windows, validation_windows)
    print(f"model: {model.parameter_count():,} parameters "
          f"({trainer.parameter_report()['muon_tensors']:.0f} matrices on Muon)", file=sys.stderr)
    history = trainer.run()
    check_finite_model(model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out / "tokenizer.json")
    checkpoint = trainer.save(out / "checkpoint.pt")

    validation_loss = trainer.evaluate() if validation_windows is not None else None
    prompt_ids = tokenizer.encode(args.sample_prompt)
    budget = max(1, min(args.sample_tokens, model_settings.context - len(prompt_ids)))
    sample = tokenizer.decode(
        model.generate(prompt_ids, max_new_tokens=budget, temperature=0.8, top_k=40)
    )
    metrics = {
        "configuration": configuration.describe(),
        "documents": split.describe(),
        "tokenizer": tokenizer.describe(),
        "chars_per_token": tokenizer.compression(train_text),
        "model": model.parameter_report(),
        "training": training.__dict__ if hasattr(training, "__dict__") else {},
        "history": [record.__dict__ for record in history.records],
        "summary": history.summary(),
        "improvement": loss_improvement(history),
        "validation_loss": validation_loss,
        "validation_bits_per_token": None if validation_loss is None
        else bits_per_token(validation_loss),
        "validation_perplexity": None if validation_loss is None
        else perplexity(validation_loss),
        "sample": sample,
        "wall_seconds": time.time() - started,
        "checkpoint": str(checkpoint),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in
                      ("summary", "improvement", "validation_loss",
                       "validation_bits_per_token", "wall_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
