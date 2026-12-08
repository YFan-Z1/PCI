"""AdaptFormer bottleneck adapter module for parameter-efficient CLIP visual tuning."""

import math
import torch
import torch.nn as nn


class Adapter(nn.Module):
    """Parallel bottleneck adapter (adapted from AdaptFormer: https://github.com/ShoufaChen/AdaptFormer)."""

    def __init__(
        self,
        d_model: int = None,
        bottleneck: int = None,
        dropout: float = 0.0,
        init_option: str = "lora",
        adapter_scalar: str = "0.1",
        adapter_layernorm_option: str = "none",
    ):
        super().__init__()
        self.n_embd = d_model
        self.down_size = bottleneck
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = (
            nn.LayerNorm(self.n_embd)
            if adapter_layernorm_option in ("in", "out")
            else None
        )
        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.n_embd)
        self.dropout = dropout
        self.init_option = init_option
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        if self.init_option == "bert":
            raise NotImplementedError("BERT initialization is not supported for Adapter.")
        if self.init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x: torch.Tensor, add_residual: bool = False, residual: torch.Tensor = None) -> torch.Tensor:
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == "in":
            x = self.adapter_layer_norm_before(x)
        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down) * self.scale
        if self.adapter_layernorm_option == "out":
            up = self.adapter_layer_norm_before(up)
        return (up + residual) if add_residual else up
