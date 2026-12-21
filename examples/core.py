"""Encode a synthetic input or score one JSON record with a trained GRIP model."""

import argparse
import json
from pathlib import Path

SYNTHETIC_RECORD = {"epitope_sequence": "AAAAAAAA", "mhc": "ACDEFGHIK"}


def run(args):
    from grip_models import load_config, prepare_record

    if args.record is None:
        record = dict(SYNTHETIC_RECORD)
    else:
        with args.record.open(encoding="utf-8") as stream:
            record = json.load(stream)

    config = load_config(args.config)
    if args.command == "encode":
        batch = prepare_record(record, config)
        return {
            "input_source": "synthetic_example" if args.record is None else "record_file",
            "component_lengths": {
                name.removesuffix("_lengths"): int(value.item())
                for name, value in batch.items()
                if name.endswith("_lengths")
            },
            "tensor_count": len(batch),
        }

    from grip_models import BaseEnergyModel, load_weights, score_record

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")
    model = BaseEnergyModel(config)
    load_weights(
        model,
        args.checkpoint,
        sha256=args.sha256,
        state_dict_key=args.state_dict_key,
    )
    model.to(args.device).eval()
    return score_record(model, record, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode", help="encode a record without weights")
    score = commands.add_parser("score", help="score a record with local weights")
    for command in (encode, score):
        command.add_argument(
            "--record",
            type=Path,
            required=command is score,
            help="JSON file containing a single input record",
        )
        command.add_argument(
            "--config",
            type=Path,
            help="matching JSON configuration",
        )
    score.add_argument("--checkpoint", type=Path, required=True, help="local weights")
    score.add_argument(
        "--sha256",
        required=True,
        help="expected SHA-256 digest of the local checkpoint",
    )
    score.add_argument("--state-dict-key", help="key for a nested state dictionary")
    score.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    args = parser.parse_args(argv)
    try:
        output = json.dumps(run(args), indent=2, allow_nan=False)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
