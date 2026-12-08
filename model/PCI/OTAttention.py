import torch
import torch.nn as nn
import torch.nn.functional as F
from clip_modules.clip_model import QuickGELU
import ot

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, k, v, return_weights=False):
        B, N, C = q.shape
        B, M, C = k.shape
        q = self.q_proj(q).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if return_weights:
            return x, attn
        return x


class OTCrossAttention(nn.Module):
    def __init__(self, dim, qkv_bias=False, qk_scale=None, proj_drop=0., eta=0.1,
                 use_second_decision=True):
        super().__init__()
        self.scale = qk_scale or dim ** -0.5
        self.eta = eta
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.temperature = nn.Parameter(torch.ones(1))
        self.mixed_param = nn.Parameter(torch.ones(1) * 0.7)   # ori is 0.7
        self.use_second_decision = use_second_decision
        if use_second_decision:
            self.threshold = nn.Parameter(torch.ones(1) * 0.0)

    def compute_ot_plan(self, A, theta_prior=None, epsilon=1e-8, reg=0.5):  # ori reg is o.5
        B, N, L = A.shape
        if theta_prior is None:
            theta = A.sum(dim=-1)
            theta = F.softmax(theta, dim=-1).clamp_min(epsilon)  # (B, N)
        else:
            theta = theta_prior
        omega = torch.full((B, L), 1.0 / L, device=A.device).clamp_min(epsilon)  # (B, L)
        C = 1.0 - A
        C = C.clamp_min(epsilon)
        Cmin = C.view(B, -1).amin(dim=1).view(B, 1, 1)
        Cmax = C.view(B, -1).amax(dim=1).view(B, 1, 1)
        C = (C - Cmin) / (Cmax - Cmin + epsilon)
        T_list = []
        for i in range(B):
            T_i = ot.bregman.sinkhorn_log(
                theta[i], omega[i], C[i], reg=reg, numItermax=200, stopThr=5e-3)
            T_list.append(T_i)
        T = torch.stack(T_list, dim=0)
        return T.clamp_min(epsilon) / T.sum(dim=-1, keepdim=True)

    def compute_mixed_theta_prior(self, text_feats, img_cls, normalize_text=True, temp=1., eps=1e-8):
        if normalize_text:
            text_feats = F.normalize(text_feats, dim=-1)
            img_cls = F.normalize(img_cls, dim=-1)
        B, N, D = text_feats.shape
        sim = torch.einsum('bmd,bd->bm', text_feats, img_cls)
        theta_img = F.softmax(sim / temp, dim=-1).clamp_min(eps)
        theta_img = theta_img / theta_img.sum(dim=-1, keepdim=True)
        uniform = torch.full((B, N), 1.0 / N, device=text_feats.device, dtype=text_feats.dtype)
        theta = self.mixed_param * theta_img + (1.0 - self.mixed_param) * uniform
        theta = theta.clamp_min(eps)
        theta = theta / theta.sum(dim=-1, keepdim=True)
        return theta

    def forward(self, q, k, v):
        cls_token = k[:, 0]
        theta_prior = self.compute_mixed_theta_prior(q, cls_token, normalize_text=True)
        k, v = k[:, 1:], v[:, 1:]
        q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_vanilla = F.softmax(attn / self.temperature, dim=-1)
        pi_star = self.compute_ot_plan(attn_vanilla, theta_prior=theta_prior)
        attn_weights = pi_star
        x = attn_weights @ v
        if self.use_second_decision:
            score = (pi_star * attn_vanilla).sum(dim=-1)
            mask = (score > self.threshold).float().unsqueeze(-1)
            x = mask * x + (1 - mask) * q
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn_vanilla, pi_star


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, mlp_ratio=2.0, use_ot_strategy=False, use_second_decision=True):
        super().__init__()
        self.use_ot_strategy = use_ot_strategy
        if not use_ot_strategy:
            self.cross_attn = MultiHeadAttention(d_model, nhead, proj_drop=dropout)
        else:
            self.cross_attn = OTCrossAttention(d_model, proj_drop=dropout, use_second_decision=use_second_decision)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * int(mlp_ratio)),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * int(mlp_ratio), d_model)
        )

    def forward(self, q, kv, return_weights=False):
        if not self.use_ot_strategy:
            if return_weights:
                output, attn = self.cross_attn(q, kv, kv, return_weights=return_weights)
                q = q + output
                q = q + self.dropout(self.mlp(self.norm(q)))
                return q, attn
            else:
                q = q + self.cross_attn(q, kv, kv, return_weights=return_weights)
                q = q + self.dropout(self.mlp(self.norm(q)))
                return q
        else:
            output, attn_vanilla, pi_star = self.cross_attn(q, kv, kv)
            q = q + output
            q = q + self.dropout(self.mlp(self.norm(q)))
            return q, attn_vanilla, pi_star