"""Shared utilities for seeding, configuration loading, optimization, checkpointing, and logging."""

import datetime
import json
import logging
import os
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import yaml

from tools.optimization import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

try:
    import wandb
except ImportError:
    wandb = None

DIR_PATH = os.path.dirname(os.path.realpath(__file__))


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_args(filename: str, args: Any) -> Any:
    """Load grouped key-value pairs from a YAML file onto an argparse.Namespace."""
    with open(filename, "r", encoding="utf-8") as stream:
        data_loaded = yaml.safe_load(stream) or {}
    for _, group in data_loaded.items():
        if isinstance(group, dict):
            for key, val in group.items():
                setattr(args, key, val)
    return args


def write_json(filename: str, content: Dict[str, Any]) -> None:
    """Write a dictionary to a formatted JSON file."""
    parent = os.path.dirname(filename)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as fp:
        json.dump(content, fp, indent=2, default=str)


def load_json(filename: str) -> Dict[str, Any]:
    """Read and parse a JSON file."""
    with open(filename, "r", encoding="utf-8") as fp:
        return json.load(fp)


def get_optimizer(model: torch.nn.Module, config: Any, logger: logging.Logger) -> torch.optim.Optimizer:
    """Build optimizer with separate PEFT learning rate or Stage-II frozen-backbone filtering."""
    ft_layer_names = getattr(config, "FT_Layer", None)

    if ft_layer_names:
        ft_params = []
        for param in model.parameters():
            param.requires_grad = False
        for name, param in model.named_parameters():
            if any(layer in name for layer in ft_layer_names):
                param.requires_grad = True
                ft_params.append(param)
        param_groups = [{"params": ft_params, "lr": config.lr}]
        logger.info("========== Stage-II Trainable Parameters ==========")
        for name, param in model.named_parameters():
            if param.requires_grad:
                logger.info(f"  {name:60s} {str(tuple(param.shape)):>18s} {param.numel():>10,d}")
        logger.info("===================================================")
    else:
        regular_params, special_params = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if "peft_tuner" in name or "lora" in name:
                    special_params.append(param)
                else:
                    regular_params.append(param)
        peft_lr = getattr(config, "peft_lr", config.lr)
        param_groups = [
            {"params": regular_params, "lr": config.lr},
            {"params": special_params, "lr": peft_lr},
        ]

    opt_name = config.optimizer
    if opt_name == "Adam":
        optimizer = torch.optim.Adam(param_groups, weight_decay=config.weight_decay)
    elif opt_name == "SGD":
        optimizer = torch.optim.SGD(param_groups, lr=config.lr, weight_decay=config.weight_decay)
    elif opt_name == "AdamW":
        optimizer = torch.optim.AdamW(
            param_groups, lr=config.lr, weight_decay=config.weight_decay, betas=(0.9, 0.999)
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    logger.info(f"Optimizer: {opt_name} | base lr={config.lr} | weight_decay={config.weight_decay}")
    return optimizer


def get_scheduler(optimizer: torch.optim.Optimizer, config: Any, num_batches: int = -1):
    """Build learning-rate scheduler according to config.scheduler."""
    if config.scheduler == "StepLR":
        if getattr(config, "train_trigger", "epoch") == "step":
            step_size_in_steps = config.step_size
        else:
            step_size_in_steps = config.step_size * num_batches
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size_in_steps, gamma=config.gamma
        )

    if config.scheduler in ("linear_w_warmup", "cosine_w_warmup"):
        if num_batches == -1:
            raise ValueError("num_batches must be provided for warmup schedulers.")
        num_training_steps = num_batches * config.epochs
        num_warmup_steps = int(config.warmup_proportion * num_training_steps)
        if config.scheduler == "linear_w_warmup":
            return get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
            )
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
        )

    raise ValueError(f"Unsupported scheduler: {config.scheduler}")


def step_scheduler(scheduler, config: Any, bid: int, num_batches: int):
    """Advance scheduler at the appropriate step/epoch boundary."""
    if config.scheduler == "StepLR":
        if bid + 1 == num_batches:
            scheduler.step()
    elif config.scheduler in ("linear_w_warmup", "cosine_w_warmup"):
        scheduler.step()
    return scheduler


def load_model(
    model: torch.nn.Module,
    pretrain_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> torch.nn.Module:
    """Load compatible parameters from a checkpoint into `model` (supports Stage-I -> Stage-II)."""
    log = logger.info if logger is not None else print
    warn = logger.warning if logger is not None else print

    if not pretrain_path:
        warn("No checkpoint path provided; skipping weight loading.")
        return model

    if not os.path.isfile(pretrain_path):
        raise FileNotFoundError(f"Checkpoint not found: {pretrain_path}")

    state_dict = torch.load(pretrain_path, map_location="cpu")
    model_dict = model.state_dict()

    matched = {}
    mismatched = []
    for key, tensor in state_dict.items():
        if key not in model_dict:
            mismatched.append((key, "key not in target model"))
        elif tensor.shape != model_dict[key].shape:
            mismatched.append((key, f"shape {tuple(tensor.shape)} != {tuple(model_dict[key].shape)}"))
        else:
            matched[key] = tensor

    if mismatched:
        warn(f"Skipped {len(mismatched)} mismatched checkpoint keys:")
        for key, reason in mismatched[:10]:
            warn(f"  - {key}: {reason}")
        if len(mismatched) > 10:
            warn(f"  ... and {len(mismatched) - 10} more.")

    if matched:
        model_dict.update(matched)
        model.load_state_dict(model_dict)
        log(f"Loaded {len(matched)}/{len(model_dict)} parameter tensors from '{pretrain_path}'.")
    else:
        warn(f"No parameters matched from '{pretrain_path}'.")

    return model


def print_model_parameters(model: torch.nn.Module, logger: logging.Logger) -> None:
    """Log total, trainable, and frozen parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    model_size_mb = total_params * 4 / (1024 ** 2)
    ratio = 100.0 * trainable_params / max(total_params, 1)
    logger.info(f"Total parameters: {total_params:,} ({model_size_mb:.2f} MB fp32)")
    logger.info(
        f"Trainable: {trainable_params:,} ({ratio:.2f}%) | Frozen: {frozen_params:,}"
    )


def setup_logger(save_dir: str, log_name: Optional[str] = None) -> Tuple[logging.Logger, str]:
    """Configure a dual file + console logger."""
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger("pci")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if not log_name or not log_name.strip():
        log_name = f"run-{ts}.log"
    if not log_name.endswith(".log"):
        log_name += ".log"

    log_path = os.path.join(save_dir, log_name)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info(f"Logging to {log_path}")
    return logger, log_path


def set_loss_buffers(loss_buffers: Dict[str, list], loss_out: Dict[str, Any]):
    """Append step losses to rolling buffers and return the primary optimization loss."""
    first_key = next(iter(loss_out.keys()))
    loss_total = loss_out[first_key]
    for key, val in loss_out.items():
        if isinstance(val, torch.Tensor):
            loss_buffers[key].append(val.detach().cpu().item())
        else:
            loss_buffers[key].append(float(val))
    return loss_buffers, loss_total


def set_loss_postfix(loss_buffers: Dict[str, list], postfix: Dict[str, Any]) -> Dict[str, Any]:
    """Compute moving average (last 50 steps) for tqdm progress bar display."""
    for key, arr in loss_buffers.items():
        if arr:
            postfix[key] = f"{float(np.mean(arr[-50:])):.4f}"
    return postfix


def set_wandb_log(loss_buffers: Dict[str, list], optimizer: torch.optim.Optimizer, epoch: int, global_step: int) -> None:
    """Log scalar training metrics to Weights & Biases when installed and enabled."""
    if wandb is None:
        return
    log_dict = {key: arr[-1] for key, arr in loss_buffers.items() if arr}
    log_dict["lr"] = optimizer.param_groups[0]["lr"]
    log_dict["epoch"] = epoch + 1
    log_dict["global_step"] = global_step
    wandb.log(log_dict, step=global_step)
