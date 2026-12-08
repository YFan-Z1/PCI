"""Training entry point for Prototype-Conditioned Imagination (PCI)."""

import os
import pickle

import torch

from dataset import CompositionDataset
from model.model_factory_final import get_model
from parameters import parse_config
from training_utils import train_model_epoch, train_model_step
from utils import (
    get_optimizer,
    load_model,
    print_model_parameters,
    set_seed,
    setup_logger,
    write_json,
)

torch.multiprocessing.set_sharing_strategy("file_system")


def main() -> None:
    config = parse_config()
    set_seed(config.seed)

    os.makedirs(config.save_path, exist_ok=True)
    with open(os.path.join(config.save_path, "config.pkl"), "wb") as fp:
        pickle.dump(config, fp)
    write_json(os.path.join(config.save_path, "config.json"), vars(config))

    logger, _ = setup_logger(config.save_path, "exp-report.log")

    train_dataset = CompositionDataset(
        config.dataset_path,
        phase="train",
        split="compositional-split-natural",
        n_px=config.n_px,
        same_prim_sample=getattr(config, "same_prim_sample", False),
    )
    test_dataset = CompositionDataset(
        config.dataset_path,
        phase="test",
        split="compositional-split-natural",
        n_px=config.n_px,
        open_world=config.open_world,
    )

    classes = [cla.replace(".", " ").lower() for cla in train_dataset.objs]
    attributes = [attr.replace(".", " ").lower() for attr in train_dataset.attrs]
    offset = len(attributes)

    device = torch.device(f"cuda:{config.gpu_index}" if torch.cuda.is_available() else "cpu")
    protocol = "Open-World" if config.open_world else "Closed-World"
    logger.info(
        f"Training {config.model_name} on {config.dataset} ({protocol}) | "
        f"device={device} | seed={config.seed}"
    )

    model = get_model(
        config,
        attributes=attributes,
        classes=classes,
        offset=offset,
        device=device,
        logger=logger,
    )
    if getattr(config, "load_model", None):
        load_model(model, config.load_model, logger=logger)

    optimizer = get_optimizer(model, config, logger)
    print_model_parameters(model, logger)

    use_wandb = getattr(config, "use_wandb", False)
    train_trigger = getattr(config, "train_trigger", "step")
    if train_trigger == "step":
        train_model_step(
            model,
            optimizer,
            config,
            train_dataset,
            test_dataset,
            device,
            logger=logger,
            wandb_available=use_wandb,
        )
    elif train_trigger == "epoch":
        train_model_epoch(
            model,
            optimizer,
            config,
            train_dataset,
            test_dataset,
            device,
            logger=logger,
            wandb_available=use_wandb,
        )
    else:
        raise ValueError(f"Unsupported train_trigger: '{train_trigger}' (expected 'step' or 'epoch').")

    logger.info("Training completed.")


if __name__ == "__main__":
    main()
