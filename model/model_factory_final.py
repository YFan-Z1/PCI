"""Model factory registry for Prototype-Conditioned Imagination (PCI)."""

from typing import Dict, List, Type, Union

import torch
import torch.nn as nn

from model.PCI.BAD import BAD
from model.PCI.PCM import PCM

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "BAD": BAD,
    "PCM": PCM,
}


def get_model(
    config,
    attributes: List[str],
    classes: List[str],
    offset: int,
    logger,
    device: Union[str, torch.device] = "cuda:0",
) -> nn.Module:
    """Instantiate a registered PCI model stage and move it to `device`."""
    model_name = config.model_name
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise NotImplementedError(
            f"Unrecognized model_name '{model_name}'. Available models: [{available}]."
        )

    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(
        config,
        attributes=attributes,
        classes=classes,
        offset=offset,
        device=device,
        logger=logger,
    )
    return model.to(device)
