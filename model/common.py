"""Shared building blocks for PCI: CustomTextEncoder, Disentangler, and FiLM modulation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomTextEncoder(nn.Module):
    """Frozen CLIP text encoder wrapper supporting soft learnable prompt token embeddings."""

    def __init__(self, clip_model, tokenizer, config, dtype=torch.float16, logger=None):
        super().__init__()
        self.dtype = dtype
        self.config = config
        self.tokenizer = tokenizer
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding.to(dtype)
        self.ln_final = clip_model.ln_final.to(dtype)
        self.text_projection = clip_model.text_projection.to(dtype)
        self.token_embedding = clip_model.token_embedding.to(dtype)

    def tokenize(self, text):
        return torch.cat([self.tokenizer(tok) for tok in text])

    def encode_text(self, text, enable_pos_emb: bool = True):
        token_ids = self.tokenize(text)
        if getattr(self.config, "ft_text_encoder", False) and hasattr(self, "forward_adapter"):
            text_features = self.forward_adapter(token_ids, None, enable_pos_emb)
        else:
            text_features, _ = self.forward(token_ids, None, enable_pos_emb)
        return text_features

    def forward(self, token_ids, token_tensors=None, enable_pos_emb: bool = True):
        if token_tensors is not None:
            text_features = token_tensors.to(self.dtype)
        else:
            text_features = self.token_embedding(token_ids).to(self.dtype)

        text_features = text_features.type(self.dtype)
        x = (
            text_features + self.positional_embedding.type(self.dtype)
            if enable_pos_emb
            else text_features
        )
        x = x.permute(1, 0, 2)
        text_feature = self.transformer(x)
        x = text_feature.permute(1, 0, 2)
        x_post_ln = self.ln_final(x)
        tf = x_post_ln[torch.arange(x_post_ln.shape[0]), token_ids.argmax(dim=-1)] @ self.text_projection
        return tf, text_feature


class Disentangler(nn.Module):
    """Primitive projection head mapping global visual features to attribute/object subspaces."""

    def __init__(self, emb_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, emb_dim)
        self.bn1_fc = nn.BatchNorm1d(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1_fc(self.fc1(x)))
        x = F.dropout(x, training=self.training)
        return x


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation (FiLM) conditioned on selected attribute prototypes."""

    def __init__(
        self,
        cond_dim: int,
        feat_dim: int,
        config,
        hidden: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden = hidden or max(cond_dim, feat_dim // 2)
        self.feat_dim = feat_dim
        self.config = config
        self.gamma_net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.BatchNorm1d(hidden),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feat_dim),
        )
        self.beta_net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.BatchNorm1d(hidden),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feat_dim),
        )
        if self.config.dataset == "cgqa":
            self.fused_feat_coff = nn.Parameter(torch.ones(1) * 0.5)

    def forward(
        self,
        prototype: torch.Tensor,
        attr_feat: torch.Tensor,
        obj_feat: torch.Tensor,
        pair_feat: torch.Tensor = None,
        temp: float = 0.07,
    ) -> torch.Tensor:
        if prototype.ndim == 2:
            logit = torch.einsum("kd,bd->bk", prototype, attr_feat)
            score = F.gumbel_softmax(logit, tau=temp, hard=True, dim=-1)
            proto_attr = torch.einsum("bk,kd->bd", score, prototype)
        else:
            logit = torch.einsum("bkd,bd->bk", prototype, attr_feat)
            score = F.gumbel_softmax(logit, tau=temp, hard=True, dim=-1)
            proto_attr = torch.einsum("bk,bkd->bd", score, prototype)

        gamma = self.gamma_net(proto_attr)
        beta = self.beta_net(proto_attr)
        mod_obj = gamma * obj_feat.detach() + beta
        if self.config.dataset == "cgqa":
            mod_obj = (1 - self.fused_feat_coff) * mod_obj + self.fused_feat_coff * pair_feat
        return mod_obj
