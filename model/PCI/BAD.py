"""Stage I: Bidirectional Alignment and Disentanglement (BAD)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.PCI.OTAttention import CrossAttentionLayer
from model.ThreeBranch import ThreeBranch
from model.common_utils import compute_base_logits, custom_visual_feat, expand_tensor
from model.losses import MaxSup, compute_ot_loss


class BAD(ThreeBranch):
    """Bidirectional Alignment and Disentanglement with Visual Enrichment and OT-based SD."""

    def __init__(self, config, attributes, classes, offset, device, logger):
        super().__init__(config, attributes, classes, offset, device, logger)
        output_dim = self.clip.visual.output_dim
        num_heads = output_dim // 64
        mlp_ratio = getattr(self.clip_cfg, "mlp_ratio", 2.0)

        self.patch_norm = nn.LayerNorm(output_dim)
        self.attr_enhance = nn.ModuleList([
            CrossAttentionLayer(output_dim, num_heads, self.clip_cfg.dropout, mlp_ratio=mlp_ratio)
            for _ in range(self.clip_cfg.num_visual_layers)
        ])
        self.obj_enhance = nn.ModuleList([
            CrossAttentionLayer(output_dim, num_heads, self.clip_cfg.dropout, mlp_ratio=mlp_ratio)
            for _ in range(self.clip_cfg.num_visual_layers)
        ])
        self.text_attr_enhance = nn.ModuleList([
            CrossAttentionLayer(
                output_dim,
                num_heads,
                self.clip_cfg.dropout,
                mlp_ratio=mlp_ratio,
                use_ot_strategy=self.clip_cfg.use_ot_strategy,
                use_second_decision=self.clip_cfg.second_decision,
            )
            for _ in range(self.clip_cfg.num_text_layers)
        ])
        self.beta_attr = nn.Parameter(torch.ones(1) * 0.1)
        self.text_obj_enhance = nn.ModuleList([
            CrossAttentionLayer(
                output_dim,
                num_heads,
                self.clip_cfg.dropout,
                mlp_ratio=mlp_ratio,
                use_ot_strategy=self.clip_cfg.use_ot_strategy,
                use_second_decision=self.clip_cfg.second_decision,
            )
            for _ in range(self.clip_cfg.num_text_layers)
        ])
        self.beta_obj = nn.Parameter(torch.ones(1) * 0.1)

        use_maxsup = getattr(self.config, "maxsup_smooth", False)
        self.criterion = nn.CrossEntropyLoss() if not use_maxsup else MaxSup(self.config.smoothing)

    def loss_calu(self, logits, target, idx):
        loss_fn = self.criterion
        _, batch_attr, batch_obj, batch_pair = target
        pair_logits, attr_logits, obj_logits, vanilla, pi_star = logits

        batch_attr = batch_attr.to(self.device)
        batch_obj = batch_obj.to(self.device)
        batch_pair = batch_pair.to(self.device)

        loss_pair = loss_fn(pair_logits, batch_pair) * self.config.pair_loss_weight
        loss_attr = loss_fn(attr_logits, batch_attr) * self.config.attr_loss_weight
        loss_obj = loss_fn(obj_logits, batch_obj) * self.config.obj_loss_weight
        loss_ot = compute_ot_loss(vanilla, pi_star) * self.config.ot_loss_weight
        loss = loss_attr + loss_obj + loss_pair + loss_ot

        if self.training:
            return {
                "loss": loss,
                "attr": loss_attr,
                "obj": loss_obj,
                "pair": loss_pair,
                "ot": loss_ot,
            }
        return loss

    def logit_infer(self, logits, idx):
        pair_logits, attr_logits, obj_logits = logits[:3]
        idx = idx.to(device=pair_logits.device, dtype=torch.long)
        a_idx, o_idx = idx[:, 0], idx[:, 1]

        attr_pred = F.softmax(attr_logits, dim=-1)
        obj_pred = F.softmax(obj_logits, dim=-1)
        attr_score = attr_pred.index_select(dim=1, index=a_idx)
        obj_score = obj_pred.index_select(dim=1, index=o_idx)

        return (
            pair_logits * self.config.pair_inference_weight
            + attr_score * obj_score * (self.config.prim_inference_weight ** 2)
        )

    def forward_for_open(self, batch, text_feats):
        batch_img = batch[0].to(self.device)
        b = batch_img.shape[0]
        batch_img = self.encode_image(batch_img.type(self.clip.dtype))
        cls_token, patch_token = batch_img[:, 0, :], batch_img[:, 1:, :]
        attr_feat = self.attr_disentangler(cls_token)
        obj_feat = self.obj_disentangler(cls_token)

        text_attr_feat = expand_tensor(text_feats["attr"], b)
        text_obj_feat = expand_tensor(text_feats["obj"], b)

        # Visual Enrichment (VE)
        patch_token = self.patch_norm(patch_token)
        attr_feat = torch.cat([attr_feat.unsqueeze(1), patch_token], dim=1)
        for layer in self.attr_enhance:
            attr_feat = layer(attr_feat, text_attr_feat)
        feat_a = attr_feat[:, 0]

        obj_feat = torch.cat([obj_feat.unsqueeze(1), patch_token], dim=1)
        for layer in self.obj_enhance:
            obj_feat = layer(obj_feat, text_obj_feat)
        feat_o = obj_feat[:, 0]
        visual_feats = custom_visual_feat(cls_token, feat_a, feat_o)

        # Semantic Disentanglement (SD)
        weights_vanilla, weights_star = [], []
        for layer in self.text_attr_enhance:
            text_attr_feat, attn_vanilla, pi_star = layer(text_attr_feat, attr_feat)
            weights_vanilla.append(attn_vanilla)
            weights_star.append(pi_star)
        text_attr_feat = text_feats["attr"].unsqueeze(0).expand(b, -1, -1) + self.beta_attr * text_attr_feat
        text_attr_feat = text_attr_feat / text_attr_feat.norm(dim=-1, keepdim=True)

        for layer in self.text_obj_enhance:
            text_obj_feat, attn_vanilla, pi_star = layer(text_obj_feat, obj_feat)
            weights_vanilla.append(attn_vanilla)
            weights_star.append(pi_star)
        text_obj_feat = text_feats["obj"].unsqueeze(0).expand(b, -1, -1) + self.beta_obj * text_obj_feat
        text_obj_feat = text_obj_feat / text_obj_feat.norm(dim=-1, keepdim=True)

        logit_scale = self.clip.logit_scale.exp()
        logits = [
            torch.einsum("bd,kd->bk", visual_feats["pair"], text_feats["pair"] * logit_scale),
            torch.einsum("bd,bkd->bk", visual_feats["attr"], text_attr_feat * logit_scale),
            torch.einsum("bd,bkd->bk", visual_feats["obj"], text_obj_feat * logit_scale),
            weights_vanilla,
            weights_star,
        ]
        return logits

    def forward(self, batch, idx):
        batch_img = batch[0].to(self.device)
        b = batch_img.shape[0]
        batch_img = self.encode_image(batch_img.type(self.clip.dtype))
        cls_token, patch_token = batch_img[:, 0, :], batch_img[:, 1:, :]
        attr_feat = self.attr_disentangler(cls_token)
        obj_feat = self.obj_disentangler(cls_token)

        text_feats = self._encode_comp_text_soft(idx)
        text_feats["attr"] = expand_tensor(text_feats["attr"], b)
        text_feats["obj"] = expand_tensor(text_feats["obj"], b)

        # Visual Enrichment (VE)
        patch_token = self.patch_norm(patch_token)
        attr_feat = torch.cat([attr_feat.unsqueeze(1), patch_token], dim=1)
        for layer in self.attr_enhance:
            attr_feat = layer(attr_feat, text_feats["attr"])
        feat_a = attr_feat[:, 0]

        obj_feat = torch.cat([obj_feat.unsqueeze(1), patch_token], dim=1)
        for layer in self.obj_enhance:
            obj_feat = layer(obj_feat, text_feats["obj"])
        feat_o = obj_feat[:, 0]
        visual_feats = custom_visual_feat(cls_token, feat_a, feat_o)

        # Semantic Disentanglement (SD)
        text_attr_feat = text_feats["attr"]
        weights_vanilla, weights_star = [], []
        for layer in self.text_attr_enhance:
            text_attr_feat, attn_vanilla, pi_star = layer(text_attr_feat, attr_feat)
            weights_vanilla.append(attn_vanilla)
            weights_star.append(pi_star)
        text_attr_feat = text_feats["attr"] + self.beta_attr * text_attr_feat
        text_feats["attr"] = text_attr_feat / text_attr_feat.norm(dim=-1, keepdim=True)

        text_obj_feat = text_feats["obj"]
        for layer in self.text_obj_enhance:
            text_obj_feat, attn_vanilla, pi_star = layer(text_obj_feat, obj_feat)
            weights_vanilla.append(attn_vanilla)
            weights_star.append(pi_star)
        text_obj_feat = text_feats["obj"] + self.beta_obj * text_obj_feat
        text_feats["obj"] = text_obj_feat / text_obj_feat.norm(dim=-1, keepdim=True)

        logits = compute_base_logits(visual_feats, text_feats, self.clip.logit_scale)
        logits.append(weights_vanilla)
        logits.append(weights_star)
        return logits
