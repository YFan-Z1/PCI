"""Training loops (step-based & epoch-based) and evaluation helpers for PCI."""

from collections import defaultdict
import os
from typing import Dict, Optional, Tuple

import numpy as np
from tabulate import tabulate
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import test as evaluator_mod
from utils import (
    get_scheduler,
    set_loss_buffers,
    set_loss_postfix,
    set_wandb_log,
    step_scheduler,
)

GREEN = "\033[92m"
RESET = "\033[0m"

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16": torch.float16,
}

METRIC_DISPLAY_NAMES = (
    ("best_seen", "Seen Accuracy"),
    ("best_unseen", "Unseen Accuracy"),
    ("best_hm", "Harmonic Mean"),
    ("AUC", "AUC"),
    ("attr_acc", "Attribute Accuracy"),
    ("obj_acc", "Object Accuracy"),
)


class EMA:
    """Exponential Moving Average tracker over trainable model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.model = model
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self.register()

    def register(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.shadow[name] = ((1.0 - self.decay) * param.data + self.decay * self.shadow[name]).clone()

    def apply_shadow(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.shadow = state_dict


def format_metrics_table(
    stats: Dict[str, float],
    loss_avg: float,
    extra_info: str = "",
) -> Tuple[Dict[str, float], str]:
    """Format CZSL evaluation statistics into a printable ASCII grid table."""
    table_rows = []
    summary = {}
    for idx in range(0, len(METRIC_DISPLAY_NAMES), 3):
        row = []
        for offset in range(3):
            if idx + offset < len(METRIC_DISPLAY_NAMES):
                key, label = METRIC_DISPLAY_NAMES[idx + offset]
                value = float(stats[key])
                row.append(f"{label}: {value:.4f}")
                summary[key] = round(value, 4)
            else:
                row.append("")
        table_rows.append(row)

    table_rows.append([f"Loss: {float(loss_avg):.4f}", extra_info, ""])
    summary["loss"] = float(loss_avg)
    return summary, tabulate(table_rows, tablefmt="grid")


def apply_open_world_feasibility(
    all_logits: torch.Tensor,
    dataset,
    config,
) -> torch.Tensor:
    """Apply GloVe feasibility calibration for Open-World evaluation (skipped for Clothing16K)."""
    best_th = getattr(config, "threshold", None)
    if config.open_world and config.dataset != "clothing16k" and best_th is not None:
        feasibility_path = f"data/feasibility_{config.dataset}.pt"
        unseen_scores = torch.load(feasibility_path, map_location="cpu")["feasibility"]
        all_logits = evaluator_mod.threshold_with_feasibility(
            all_logits,
            dataset.seen_mask,
            threshold=best_th,
            feasibility=unseen_scores,
        )
    return all_logits


def train_model_step(
    model,
    optimizer,
    config,
    train_dataset,
    test_dataset,
    device,
    logger=None,
    wandb_available: bool = False,
) -> None:
    """Step-triggered training loop with AMP support and periodic evaluation."""
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model.to(device)
    model.train()

    best_metric, best_step = 0.0, 0
    total_steps = config.max_steps
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.step_size, gamma=config.gamma
    )
    logger.info(
        f"Step training | scheduler=StepLR(step_size={config.step_size}, gamma={config.gamma}) | "
        f"max_steps={total_steps}"
    )

    precision = getattr(config, "precision", "bf16")
    use_amp = getattr(config, "use_amp", True) and device.type == "cuda"
    use_grad_scaler = use_amp and precision == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_grad_scaler)
    logger.info(
        f"Precision={precision} | autocast={use_amp} | grad_scaler={use_grad_scaler}"
    )

    attr2idx, obj2idx = train_dataset.attr2idx, train_dataset.obj2idx
    train_pairs = torch.tensor(
        [(attr2idx[a], obj2idx[o]) for a, o in train_dataset.train_pairs],
        device=device,
    )

    data_iter = iter(train_dataloader)
    progress_bar = tqdm(total=total_steps, desc="Training", ncols=180)
    loss_buffers = defaultdict(list)

    optimizer.zero_grad(set_to_none=True)
    for global_step in range(total_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataloader)
            batch = next(data_iter)

        with torch.amp.autocast(
            device_type=device.type, enabled=use_amp, dtype=DTYPE_MAP[precision]
        ):
            logits = model(batch, train_pairs)
            loss_out = model.loss_calu(logits, batch, train_pairs)
            loss_buffers, loss_total = set_loss_buffers(loss_buffers, loss_out)

        scaled_loss = loss_total / config.gradient_accumulation_steps
        if use_grad_scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = (
            (global_step + 1) % config.gradient_accumulation_steps == 0
            or (global_step + 1) == total_steps
        )
        if should_step:
            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()

        if wandb_available:
            set_wandb_log(loss_buffers, optimizer, epoch=0, global_step=global_step)

        if global_step > 0 and global_step % config.eval_steps == 0:
            model.eval()
            with torch.no_grad():
                if getattr(config, "search_type", False):
                    step_test_result, test_table, best_weight = evaluate_with_search(
                        model, test_dataset, config, device
                    )
                    logger.info(
                        f"[Step {global_step}] Weight search best {config.search_type}_weight="
                        f"{best_weight} | AUC={step_test_result.get('AUC', 0.0):.4f}"
                    )
                else:
                    step_test_result, test_table = evaluate(model, test_dataset, config, device)
            model.train()

            step_auc = step_test_result.get("AUC", 0.0)
            if step_auc > best_metric:
                best_metric = step_auc
                best_step = global_step
                torch.save(model.state_dict(), os.path.join(config.save_path, "best_model.pt"))
                logger.info(
                    f"[BEST UPDATE] step={best_step} | AUC={best_metric:.6f}\n{test_table}"
                )

        postfix = set_loss_postfix(loss_buffers, {})
        postfix["AUC"] = f"{GREEN}{best_metric * 100:.2f}{RESET}"
        progress_bar.set_postfix(postfix)
        progress_bar.update(1)

    progress_bar.close()


def train_model_epoch(
    model,
    optimizer,
    config,
    train_dataset,
    test_dataset,
    device,
    logger=None,
    wandb_available: bool = False,
) -> None:
    """Epoch-triggered training loop with optional EMA tracking."""
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model.to(device)
    model.train()

    use_ema = getattr(config, "use_ema_update", False)
    ema = EMA(model=model, decay=config.ema_mu) if use_ema else None

    best_metric, best_epoch = 0.0, 0
    scheduler = get_scheduler(optimizer, config, len(train_dataloader))
    attr2idx, obj2idx = train_dataset.attr2idx, train_dataset.obj2idx
    train_pairs = torch.tensor(
        [(attr2idx[a], obj2idx[o]) for a, o in train_dataset.train_pairs],
        device=device,
    )

    global_step = 0
    epoch_start = getattr(config, "epoch_start", 0)
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epoch_start, config.epochs):
        progress_bar = tqdm(total=len(train_dataloader), desc=f"Epoch {epoch + 1:3d}", ncols=170)
        loss_buffers = defaultdict(list)
        epoch_losses = []

        for bid, batch in enumerate(train_dataloader):
            logits = model(batch, train_pairs)
            loss_out = model.loss_calu(logits, batch, train_pairs)
            loss_buffers, loss_total = set_loss_buffers(loss_buffers, loss_out)
            epoch_losses.append(loss_total.detach().cpu().item())

            scaled_loss = loss_total / config.gradient_accumulation_steps
            scaled_loss.backward()

            if (bid + 1) % config.gradient_accumulation_steps == 0 or (bid + 1) == len(train_dataloader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if use_ema:
                    ema.update()

            scheduler = step_scheduler(scheduler, config, bid, len(train_dataloader))
            progress_bar.set_postfix(set_loss_postfix(loss_buffers, {}))
            progress_bar.update(1)

            if wandb_available:
                set_wandb_log(loss_buffers, optimizer, epoch, global_step)
            global_step += 1

        progress_bar.close()
        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        logger.info(f"Epoch {epoch + 1} | train_loss={avg_loss:.6f}")

        model.eval()
        with torch.no_grad():
            if use_ema:
                ema.apply_shadow()
                test_result, test_table = evaluate(model, test_dataset, config, device)
                ema.restore()
            else:
                test_result, test_table = evaluate(model, test_dataset, config, device)
        model.train()

        if test_result.get("AUC", 0.0) > best_metric:
            best_metric = test_result["AUC"]
            best_epoch = epoch + 1
            if use_ema:
                torch.save(ema.state_dict(), os.path.join(config.save_path, "best_model_ema.pt"))
                torch.save(model.state_dict(), os.path.join(config.save_path, "best_model_original.pt"))
            else:
                torch.save(model.state_dict(), os.path.join(config.save_path, "best_model.pt"))
            logger.info(f"[BEST UPDATE] epoch={best_epoch} | AUC={best_metric:.6f}\n{test_table}")


def evaluate(model, dataset, config, device) -> Tuple[Dict[str, float], str]:
    """Run Closed-World or Open-World evaluation and return metric summary & table."""
    model.eval()
    evaluator = evaluator_mod.Evaluator(dataset, model=None, device=device)
    all_logits, all_attr_gt, all_obj_gt, all_pair_gt, loss_avg = evaluator_mod.predict_logits(
        model, dataset, config
    )
    all_logits = apply_open_world_feasibility(all_logits, dataset, config)
    test_stats = evaluator_mod.test(
        dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config
    )
    return format_metrics_table(test_stats, loss_avg)


def evaluate_with_search(model, dataset, config, device) -> Tuple[Dict[str, float], str, float]:
    """Sweep inference pathway weight (`alpha_c` or `alpha_ic`) and return best metrics."""
    model.eval()
    if config.search_type == "comp":
        weight_list = config.comp_inference_weight_list
        original_weight = config.comp_inference_weight
    else:
        weight_list = config.pair_inference_weight_list
        original_weight = config.pair_inference_weight

    best_summary: Optional[Dict[str, float]] = None
    best_weight = original_weight
    best_table = ""

    try:
        for w in weight_list:
            if config.search_type == "comp":
                model.config.comp_inference_weight = w
            elif config.search_type == "pair":
                model.config.pair_inference_weight = w

            all_logits, all_attr_gt, all_obj_gt, all_pair_gt, loss_avg = evaluator_mod.predict_logits(
                model, dataset, config
            )
            all_logits = apply_open_world_feasibility(all_logits, dataset, config)
            evaluator = evaluator_mod.Evaluator(dataset, model=None, device=device)
            stats = evaluator_mod.test(
                dataset, evaluator, all_logits, all_attr_gt, all_obj_gt, all_pair_gt, config
            )

            if best_summary is None or stats["AUC"] > best_summary["AUC"]:
                best_weight = w
                best_summary, best_table = format_metrics_table(
                    stats, loss_avg, extra_info=f"Best Weight: {w}"
                )
    finally:
        if config.search_type == "comp":
            model.config.comp_inference_weight = original_weight
        elif config.search_type == "pair":
            model.config.pair_inference_weight = original_weight

    return best_summary, best_table, best_weight
