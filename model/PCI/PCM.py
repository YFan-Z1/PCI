"""Stage II: Prototype-driven Compositional Modulation (PCM)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.PCI.OTAttention import CrossAttentionLayer
from model.ThreeBranch import ThreeBranch
from model.common import FiLM
from model.common_utils import compute_base_logits, custom_visual_feat, expand_tensor
from model.losses import MaxSup, compute_align_loss, compute_ortho_loss, compute_ot_loss


class PCM(ThreeBranch):
    """Prototype-driven Compositional Modulation built atop frozen Stage-I BAD features."""

    def __init__(self, config, attributes, classes, offset, device, logger):
        super().__init__(config, attributes, classes, offset, device, logger)
        output_dim = self.clip.visual.output_dim
        num_heads = output_dim // 64
        mlp_ratio = getattr(self.clip_cfg, "mlp_ratio", 2.0)

        # Stage-I BAD pathways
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

        # Stage-II PCM prototype bank, Q-Former, and FiLM modulation
        self.prototype = nn.Embedding(len(self.attributes), output_dim).to(self.device)
        if self.clip_cfg.proto_use_ot:
            self.proto_former = nn.ModuleList([
                CrossAttentionLayer(
                    output_dim,
                    num_heads,
                    self.clip_cfg.pcm_dropout,
                    mlp_ratio=mlp_ratio,
                    use_ot_strategy=self.clip_cfg.proto_use_ot,
                    use_second_decision=self.clip_cfg.second_decision,
                )
                for _ in range(self.clip_cfg.num_q_former_layers)
            ])
        else:
            self.proto_former = nn.ModuleList([
                CrossAttentionLayer(
                    output_dim,
                    num_heads,
                    self.clip_cfg.pcm_dropout,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.clip_cfg.num_q_former_layers)
            ])
        self.proto_mod = FiLM(output_dim, output_dim, self.config)
        self.proto_alpha = nn.Parameter(torch.ones(1) * 0.2)

        use_maxsup = getattr(self.config, "maxsup_smooth", False)
        self.criterion = nn.CrossEntropyLoss() if not use_maxsup else MaxSup(self.config.smoothing)

    def prototype_learn(self, attr_feat):
        weights_vanilla, weights_star = [], []
        batch_size = attr_feat.shape[0]
        updated_prototype = self.prototype.weight.unsqueeze(0).expand(batch_size, -1, -1)
        for layer in self.proto_former:
            if self.clip_cfg.proto_use_ot:
                updated_prototype, attn_vanilla, pi_star = layer(updated_prototype, attr_feat)
                weights_vanilla.append(attn_vanilla)
                weights_star.append(pi_star)
            else:
                updated_prototype = layer(updated_prototype, attr_feat)
        if self.clip_cfg.proto_use_ot:
            return updated_prototype, weights_vanilla, weights_star
        return updated_prototype

    def loss_calu(self, predict, target, idx):
        loss_fn = self.criterion
        _, _, _, batch_pair = target
        _, _, _, comp_logits, vanilla, pi_star, feat_dict = predict
        prototype, attr_text = feat_dict["prototype"], feat_dict["attr_text_feat"]
        batch_target = batch_pair.to(self.device)

        loss_comp = loss_fn(comp_logits, batch_target) * self.config.comp_loss_weight
        loss_ot = compute_ot_loss(vanilla, pi_star) * self.config.ot_loss_weight
        loss_ortho = compute_ortho_loss(prototype) * self.config.ortho_loss_weight
        loss_align = compute_align_loss(prototype, attr_text) * self.config.align_loss_weight
        loss = loss_comp + loss_ortho + loss_align + loss_ot

        if self.training:
            return {
                "loss": loss,
                "comp": loss_comp,
                "ot": loss_ot,
                "orth": loss_ortho,
                "align": loss_align,
            }
        return loss

    def logit_infer(self, logits, idx):
        pair_logits, attr_logits, obj_logits, comp_logits = logits[:4]
        idx = idx.to(device=pair_logits.device, dtype=torch.long)
        a_idx, o_idx = idx[:, 0], idx[:, 1]

        attr_pred = F.softmax(attr_logits, dim=-1)
        obj_pred = F.softmax(obj_logits, dim=-1)
        attr_score = attr_pred.index_select(dim=1, index=a_idx)
        obj_score = obj_pred.index_select(dim=1, index=o_idx)

        return (
            pair_logits * self.config.pair_inference_weight
            + attr_score * obj_score * (self.config.prim_inference_weight ** 2)
            + comp_logits * self.config.comp_inference_weight
        )

    def _compute_imagined_composition(self, attr_feat, feat_a, feat_o, cls_token, pair_text_feat, weights_vanilla, weights_star):
        if self.clip_cfg.proto_use_ot:
            updated_prototype, weights_vanilla, weights_star = self.prototype_learn(attr_feat[:, 1:])
        else:
            updated_prototype = self.prototype_learn(attr_feat[:, 1:])

        updated_prototype = (
            (1 - self.proto_alpha) * updated_prototype
            + self.proto_alpha * self.prototype.weight.unsqueeze(0)
        )
        if self.config.dataset == "cgqa":
            compose_feat = self.proto_mod(updated_prototype, feat_a, feat_o, cls_token.detach())
        else:
            compose_feat = self.proto_mod(updated_prototype, feat_a, feat_o)

        compose_feat = compose_feat / compose_feat.norm(dim=-1, keepdim=True)
        comp_logits = torch.einsum("bd,kd->bk", compose_feat, pair_text_feat * self.clip.logit_scale.exp())
        return comp_logits, weights_vanilla, weights_star

    def forward_for_open(self, batch, text_feats):
        batch_img = batch[0].to(self.device)
        b = batch_img.shape[0]
        batch_img = self.encode_image(batch_img.type(self.clip.dtype))
        cls_token, patch_token = batch_img[:, 0, :], batch_img[:, 1:, :]
        attr_feat = self.attr_disentangler(cls_token)
        obj_feat = self.obj_disentangler(cls_token)

        proto_target = text_feats["attr"]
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
        ]

        # Prototype-driven Compositional Modulation (PCM)
        comp_logits, weights_vanilla, weights_star = self._compute_imagined_composition(
            attr_feat, feat_a, feat_o, cls_token, text_feats["pair"], weights_vanilla, weights_star
        )
        logits.extend([
            comp_logits,
            weights_vanilla,
            weights_star,
            {"prototype": self.prototype.weight, "attr_text_feat": proto_target},
        ])
        return logits

    def forward(self, batch, idx):
        batch_img = batch[0].to(self.device)
        b = batch_img.shape[0]
        batch_img = self.encode_image(batch_img.type(self.clip.dtype))
        cls_token, patch_token = batch_img[:, 0, :], batch_img[:, 1:, :]
        attr_feat = self.attr_disentangler(cls_token)
        obj_feat = self.obj_disentangler(cls_token)

        text_feats = self._encode_comp_text_soft(idx)
        proto_target = text_feats["attr"]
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

        # Prototype-driven Compositional Modulation (PCM)
        comp_logits, weights_vanilla, weights_star = self._compute_imagined_composition(
            attr_feat, feat_a, feat_o, cls_token, text_feats["pair"], weights_vanilla, weights_star
        )
        logits.extend([
            comp_logits,
            weights_vanilla,
            weights_star,
            {"prototype": self.prototype.weight, "attr_text_feat": proto_target},
        ])
        return logits
