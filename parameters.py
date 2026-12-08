"""Command-line argument definitions and YAML configuration merging for PCI."""

import argparse
import sys
from typing import Optional, Sequence

from utils import load_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prototype-Conditioned Imagination (PCI) for Compositional Zero-Shot Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Configuration & I/O
    io_group = parser.add_argument_group("Configuration & I/O")
    io_group.add_argument("--yml_path", type=str, default="config/PCM/cgqa.yml", help="Path to YAML config file.")
    io_group.add_argument("--dataset", type=str, default="cgqa", help="Dataset name (ut-zappos, mit-states, cgqa, clothing16k).")
    io_group.add_argument("--dataset_path", type=str, default="data/cgqa", help="Root directory of the dataset.")
    io_group.add_argument("--save_path", type=str, default="results", help="Directory for checkpoints and logs.")
    io_group.add_argument("--test_save_path", type=str, default=None, help="Optional directory for evaluation outputs.")
    io_group.add_argument("--load_model", type=str, default=None, help="Path to a pretrained checkpoint (.pt).")

    # Model
    model_group = parser.add_argument_group("Model")
    model_group.add_argument("--model_name", type=str, default="PCM", choices=["BAD", "PCM"], help="Model stage to run.")
    model_group.add_argument("--clip_model", type=str, default="ViT-L-14", help="CLIP backbone name.")
    model_group.add_argument("--context_length", type=int, default=8, help="CLIP text context length.")
    model_group.add_argument("--attr_dropout", type=float, default=0.3, help="Dropout rate on soft primitive embeddings.")

    # Training
    train_group = parser.add_argument_group("Training")
    train_group.add_argument("--lr", type=float, default=8e-5, help="Base learning rate.")
    train_group.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay.")
    train_group.add_argument("--train_batch_size", type=int, default=64, help="Training batch size.")
    train_group.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    train_group.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes.")
    train_group.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility.")
    train_group.add_argument("--gpu_index", type=int, default=0, help="CUDA device index.")
    train_group.add_argument("--same_prim_sample", action="store_true", help="Sample pairs sharing a primitive.")

    # Evaluation
    eval_group = parser.add_argument_group("Evaluation")
    eval_group.add_argument("--eval_batch_size", type=int, default=256, help="Evaluation batch size.")
    eval_group.add_argument("--text_encoder_batch_size", type=int, default=1024, help="Chunk size for text encoding.")
    eval_group.add_argument("--open_world", action="store_true", help="Evaluate under the Open-World protocol.")
    eval_group.add_argument("--bias", type=float, default=0.0, help="Evaluation calibration bias.")
    eval_group.add_argument("--topk", type=int, default=1, help="Top-k accuracy.")
    eval_group.add_argument("--threshold", type=float, default=None, help="Open-World feasibility threshold.")
    eval_group.add_argument("--threshold_low", type=float, default=None, help="Lower bound for threshold search.")
    eval_group.add_argument("--threshold_high", type=float, default=None, help="Upper bound for threshold search.")
    eval_group.add_argument("--threshold_trials", type=int, default=50, help="Number of feasibility threshold trials.")
    eval_group.add_argument("--save_predictions", action="store_true", help="Export per-sample predictions CSV.")

    return parser


parser = build_parser()


def parse_config(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments, apply YAML defaults, and preserve explicit CLI overrides."""
    cli_tokens = list(sys.argv[1:] if argv is None else argv)
    config = parser.parse_args(cli_tokens)

    option_to_dest = {
        opt: action.dest
        for action in parser._actions
        for opt in action.option_strings
    }
    explicit_dests = set()
    for token in cli_tokens:
        opt = token.split("=", 1)[0]
        if opt in option_to_dest:
            explicit_dests.add(option_to_dest[opt])

    cli_overrides = {dest: getattr(config, dest) for dest in explicit_dests}

    if config.yml_path:
        load_args(config.yml_path, config)

    for dest, value in cli_overrides.items():
        if dest != "yml_path":
            setattr(config, dest, value)

    return config
