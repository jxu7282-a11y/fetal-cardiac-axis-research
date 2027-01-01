"""DARL model: task-specific 2x2 region adapters + gated bidirectional attention."""
from __future__ import annotations

import math

import torch
from torch import nn

STAGE_DIMS = (256, 128, 64)
D_MODEL = 128
N_HEADS = 4
TOKEN_GEOMETRY_DIM = 6
STRUCTURE_GEOMETRY_DIM = 10
RESIDUAL_BOUND_DEG = 8.0

CARD_STRUCTURE_INDICES = (1, 2)  # ID4, ID5 in STRUCTURES=(1,4,5,6)
REF_STRUCTURE_INDICES = (0, 3)   # ID1, ID6


def double_angle_torch(axis_deg: torch.Tensor) -> torch.Tensor:
    radians = torch.deg2rad(2.0 * axis_deg)
    return torch.stack([torch.cos(radians), torch.sin(radians)], dim=-1)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.to(torch.bool)
    if valid.any():
        return values[valid].mean()
    return values.sum() * 0.0


class StageAdapter(nn.Module):
    def __init__(self, in_dim: int, d_model: int = D_MODEL, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim + TOKEN_GEOMETRY_DIM, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, features: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.norm(features), geometry], dim=-1))


def pairwise_token_relation(
    query_geometry: torch.Tensor,
    key_geometry: torch.Tensor,
    query_valid: torch.Tensor,
    key_valid: torch.Tensor,
) -> torch.Tensor:
    """Pairwise [dx, dy, distance, cos2(phi), sin2(phi), area_diff]."""
    qx = query_geometry[..., 0][:, :, None]
    qy = query_geometry[..., 1][:, :, None]
    kx = key_geometry[..., 0][:, None, :]
    ky = key_geometry[..., 1][:, None, :]
    dx = qx - kx
    dy = qy - ky
    distance = torch.sqrt(dx.square() + dy.square() + 1e-8)
    phi = torch.atan2(dy, dx)
    cos2 = torch.cos(2.0 * phi)
    sin2 = torch.sin(2.0 * phi)
    area_diff = query_geometry[..., 4][:, :, None] - key_geometry[..., 4][:, None, :]
    relation = torch.stack([dx, dy, distance, cos2, sin2, area_diff], dim=-1)
    valid = query_valid[:, :, None] & key_valid[:, None, :]
    return relation * valid.unsqueeze(-1).to(relation.dtype)


class DirectionalCrossAttention(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.relation_bias = nn.Sequential(
            nn.Linear(6, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_heads),
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        key_tokens: torch.Tensor,
        query_valid: torch.Tensor,
        key_valid: torch.Tensor,
        relation: torch.Tensor,
    ) -> torch.Tensor:
        batch, q_len, _ = query_tokens.shape
        k_len = key_tokens.shape[1]
        q = self.q_proj(query_tokens).reshape(batch, q_len, self.n_heads, self.head_dim)
        k = self.k_proj(key_tokens).reshape(batch, k_len, self.n_heads, self.head_dim)
        v = self.v_proj(key_tokens).reshape(batch, k_len, self.n_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        logits = logits + self.relation_bias(relation).permute(0, 3, 1, 2)
        key_mask = key_valid[:, None, None, :].expand_as(logits)
        any_valid = key_mask.any(dim=-1, keepdim=True)
        safe = key_mask | (~any_valid)
        weights = torch.softmax(logits.masked_fill(~safe, -1e4), dim=-1)
        weights = weights * key_mask.to(weights.dtype)
        attended = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, q_len, self.d_model)
        return self.out_proj(attended)


class GatedBidirectionalCrossAttention(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, dropout: float = 0.1):
        super().__init__()
        self.card_to_ref = DirectionalCrossAttention(d_model, n_heads)
        self.ref_to_card = DirectionalCrossAttention(d_model, n_heads)
        self.gate_card = nn.Linear(2 * d_model + 3, d_model)
        self.gate_ref = nn.Linear(2 * d_model + 3, d_model)
        nn.init.constant_(self.gate_card.bias, -2.0)
        nn.init.constant_(self.gate_ref.bias, -2.0)
        self.norm_card = nn.LayerNorm(d_model)
        self.norm_ref = nn.LayerNorm(d_model)
        self.ffn_card = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_ref = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_norm_card = nn.LayerNorm(d_model)
        self.ffn_norm_ref = nn.LayerNorm(d_model)

    @staticmethod
    def _quality(geometry: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [geometry[..., 4:5], geometry[..., 5:6], valid.unsqueeze(-1).to(geometry.dtype)],
            dim=-1,
        )

    def forward(
        self,
        card_tokens: torch.Tensor,
        ref_tokens: torch.Tensor,
        card_geometry: torch.Tensor,
        ref_geometry: torch.Tensor,
        card_valid: torch.Tensor,
        ref_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        relation_c2r = pairwise_token_relation(card_geometry, ref_geometry, card_valid, ref_valid)
        relation_r2c = pairwise_token_relation(ref_geometry, card_geometry, ref_valid, card_valid)
        message_card = self.card_to_ref(
            card_tokens, ref_tokens, card_valid, ref_valid, relation_c2r
        )
        message_ref = self.ref_to_card(
            ref_tokens, card_tokens, ref_valid, card_valid, relation_r2c
        )
        quality_card = self._quality(card_geometry, card_valid)
        quality_ref = self._quality(ref_geometry, ref_valid)
        gate_card = torch.sigmoid(
            self.gate_card(torch.cat([card_tokens, message_card, quality_card], dim=-1))
        )
        gate_ref = torch.sigmoid(
            self.gate_ref(torch.cat([ref_tokens, message_ref, quality_ref], dim=-1))
        )
        card_tokens = self.norm_card(card_tokens + gate_card * message_card)
        ref_tokens = self.norm_ref(ref_tokens + gate_ref * message_ref)
        card_tokens = self.ffn_norm_card(card_tokens + self.ffn_card(card_tokens))
        ref_tokens = self.ffn_norm_ref(ref_tokens + self.ffn_ref(ref_tokens))
        return card_tokens, ref_tokens


class DARLNet(nn.Module):
    def __init__(self, variant: str = "E1", d_model: int = D_MODEL, n_heads: int = N_HEADS):
        super().__init__()
        if variant not in {"E1", "E2", "E3"}:
            raise ValueError(f"unknown variant: {variant}")
        self.variant = variant
        self.use_cross_task = variant in {"E2", "E3"}
        self.d_model = int(d_model)
        self.card_adapters = nn.ModuleList([StageAdapter(dim, d_model) for dim in STAGE_DIMS])
        self.ref_adapters = nn.ModuleList([StageAdapter(dim, d_model) for dim in STAGE_DIMS])
        self.stage_embedding = nn.Embedding(len(STAGE_DIMS), d_model)
        self.structure_embedding = nn.Embedding(4, d_model)
        self.gcta = (
            GatedBidirectionalCrossAttention(d_model, n_heads)
            if self.use_cross_task
            else None
        )
        self.pool_query_card = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_query_ref = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_norm = nn.LayerNorm(d_model)
        self.head_norm_card = nn.LayerNorm(d_model)
        self.head_norm_ref = nn.LayerNorm(d_model)
        self.residual_head_card = nn.Sequential(
            nn.Linear(d_model + 2 + STRUCTURE_GEOMETRY_DIM, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
        )
        self.residual_head_ref = nn.Sequential(
            nn.Linear(d_model + 2 + STRUCTURE_GEOMETRY_DIM, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.residual_head_card[-1].weight)
        nn.init.zeros_(self.residual_head_card[-1].bias)
        nn.init.zeros_(self.residual_head_ref[-1].weight)
        nn.init.zeros_(self.residual_head_ref[-1].bias)

    def _task_tokens(
        self,
        stage_tokens: tuple[torch.Tensor, ...],
        token_geometry: torch.Tensor,
        token_valid: torch.Tensor,
        structure_indices: tuple[int, int],
        adapters: nn.ModuleList,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        geometries = []
        valids = []
        batch = token_geometry.shape[0]
        for stage_index, (stage_tensor, adapter) in enumerate(zip(stage_tokens, adapters)):
            features = stage_tensor[:, structure_indices, :, :]
            geometry = token_geometry[:, structure_indices, :, :]
            valid = token_valid[:, structure_indices, :]
            flat_features = features.reshape(batch, 8, -1)
            flat_geometry = geometry.reshape(batch, 8, TOKEN_GEOMETRY_DIM)
            flat_valid = valid.reshape(batch, 8)
            encoded = adapter(flat_features, flat_geometry)
            stage_ids = torch.full(
                (batch, 8), stage_index, dtype=torch.long, device=encoded.device
            )
            structure_ids = torch.tensor(
                structure_indices, dtype=torch.long, device=encoded.device
            ).repeat_interleave(4)[None, :].expand(batch, -1)
            encoded = (
                encoded
                + self.stage_embedding(stage_ids)
                + self.structure_embedding(structure_ids)
            )
            outputs.append(encoded)
            geometries.append(flat_geometry)
            valids.append(flat_valid)
        return (
            torch.cat(outputs, dim=1),
            torch.cat(geometries, dim=1),
            torch.cat(valids, dim=1),
        )

    @staticmethod
    def _attention_pool(
        tokens: torch.Tensor,
        valid: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        batch = tokens.shape[0]
        query_expanded = query.expand(batch, -1, -1)
        scores = torch.einsum("bd,bld->bl", query_expanded[:, 0], tokens) / math.sqrt(
            float(tokens.shape[-1])
        )
        mask = valid.to(torch.bool)
        any_valid = mask.any(dim=1, keepdim=True)
        safe = mask | (~any_valid)
        weights = torch.softmax(scores.masked_fill(~safe, -1e4), dim=-1)
        weights = weights * mask.to(weights.dtype)
        return torch.einsum("bl,bld->bd", weights, tokens)

    def forward(
        self,
        tokens_s3: torch.Tensor,
        tokens_s4: torch.Tensor,
        tokens_s5: torch.Tensor,
        token_geometry: torch.Tensor,
        token_valid: torch.Tensor,
        structure_geometry: torch.Tensor,
        card_axis: torch.Tensor,
        hull_axis: torch.Tensor,
        card_valid: torch.Tensor,
        ref_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        card_tokens, card_geometry, card_token_valid = self._task_tokens(
            (tokens_s3, tokens_s4, tokens_s5),
            token_geometry,
            token_valid,
            CARD_STRUCTURE_INDICES,
            self.card_adapters,
        )
        ref_tokens, ref_geometry, ref_token_valid = self._task_tokens(
            (tokens_s3, tokens_s4, tokens_s5),
            token_geometry,
            token_valid,
            REF_STRUCTURE_INDICES,
            self.ref_adapters,
        )
        if self.gcta is not None:
            card_tokens, ref_tokens = self.gcta(
                card_tokens,
                ref_tokens,
                card_geometry,
                ref_geometry,
                card_token_valid,
                ref_token_valid,
            )

        card_desc = self.pool_norm(
            self._attention_pool(card_tokens, card_token_valid, self.pool_query_card)
        )
        ref_desc = self.pool_norm(
            self._attention_pool(ref_tokens, ref_token_valid, self.pool_query_ref)
        )

        card_valid = card_valid.to(torch.bool) & card_token_valid.any(dim=1)
        ref_valid = ref_valid.to(torch.bool) & ref_token_valid.any(dim=1)
        safe_card = torch.where(card_valid, card_axis, torch.zeros_like(card_axis))
        safe_ref = torch.where(ref_valid, hull_axis, torch.zeros_like(hull_axis))
        card_base2 = double_angle_torch(safe_card)
        ref_base2 = double_angle_torch(safe_ref)
        card_geom = 0.5 * (
            structure_geometry[:, CARD_STRUCTURE_INDICES[0]]
            + structure_geometry[:, CARD_STRUCTURE_INDICES[1]]
        )
        ref_geom = 0.5 * (
            structure_geometry[:, REF_STRUCTURE_INDICES[0]]
            + structure_geometry[:, REF_STRUCTURE_INDICES[1]]
        )
        raw_card = self.residual_head_card(
            torch.cat([self.head_norm_card(card_desc), card_base2, card_geom], dim=-1)
        ).squeeze(-1)
        raw_ref = self.residual_head_ref(
            torch.cat([self.head_norm_ref(ref_desc), ref_base2, ref_geom], dim=-1)
        ).squeeze(-1)
        delta_card = RESIDUAL_BOUND_DEG * torch.tanh(raw_card)
        delta_ref = RESIDUAL_BOUND_DEG * torch.tanh(raw_ref)
        delta_card = torch.where(card_valid, delta_card, torch.zeros_like(delta_card))
        delta_ref = torch.where(ref_valid, delta_ref, torch.zeros_like(delta_ref))
        pred_card = torch.remainder(safe_card + delta_card, 180.0)
        pred_ref = torch.remainder(safe_ref + delta_ref, 180.0)
        pred_card = torch.where(card_valid, pred_card, torch.full_like(pred_card, float("nan")))
        pred_ref = torch.where(ref_valid, pred_ref, torch.full_like(pred_ref, float("nan")))

        pred_card2 = double_angle_torch(torch.nan_to_num(pred_card))
        pred_ref2 = double_angle_torch(torch.nan_to_num(pred_ref))
        cos2_full = (pred_card2 * pred_ref2).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        pred_full = 0.5 * torch.rad2deg(torch.arccos(cos2_full))
        full_valid = card_valid & ref_valid
        pred_full = torch.where(full_valid, pred_full, torch.full_like(pred_full, float("nan")))
        return {
            "pred_card_axis": pred_card,
            "pred_ref_axis": pred_ref,
            "pred_full_angle": pred_full,
            "delta_card": delta_card,
            "delta_ref": delta_ref,
            "card_valid": card_valid,
            "ref_valid": ref_valid,
            "full_valid": full_valid,
            "card_double_angle": double_angle_torch(torch.nan_to_num(pred_card)),
            "ref_double_angle": double_angle_torch(torch.nan_to_num(pred_ref)),
        }


def darl_losses(
    output: dict[str, torch.Tensor],
    manual_card_axis: torch.Tensor,
    manual_ref_axis: torch.Tensor,
    manual_full_angle: torch.Tensor,
    variant: str,
) -> dict[str, torch.Tensor]:
    card_valid = output["card_valid"] & torch.isfinite(manual_card_axis)
    ref_valid = output["ref_valid"] & torch.isfinite(manual_ref_axis)
    full_valid = output["full_valid"] & torch.isfinite(manual_full_angle)
    card_target2 = double_angle_torch(torch.nan_to_num(manual_card_axis))
    ref_target2 = double_angle_torch(torch.nan_to_num(manual_ref_axis))
    card_values = 1.0 - (output["card_double_angle"] * card_target2).sum(dim=-1)
    ref_values = 1.0 - (output["ref_double_angle"] * ref_target2).sum(dim=-1)
    loss_card = _masked_mean(card_values, card_valid)
    loss_ref = _masked_mean(ref_values, ref_valid)
    reg_card = _masked_mean(output["delta_card"].square(), card_valid)
    reg_ref = _masked_mean(output["delta_ref"].square(), ref_valid)
    loss_reg = 0.01 * 0.5 * (reg_card + reg_ref)
    total = 0.5 * (loss_card + loss_ref) + loss_reg
    loss_full = output["delta_card"].sum() * 0.0
    if variant == "E3":
        full_values = 1.0 - torch.cos(
            torch.deg2rad(
                2.0
                * (
                    output["pred_full_angle"]
                    - torch.nan_to_num(manual_full_angle)
                )
            )
        )
        loss_full = _masked_mean(full_values, full_valid)
        total = total + 0.2 * loss_full
    return {
        "total": total,
        "card": loss_card,
        "ref": loss_ref,
        "reg": loss_reg,
        "full": loss_full,
    }


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


__all__ = [
    "DARLNet", "darl_losses", "double_angle_torch", "count_parameters",
    "GatedBidirectionalCrossAttention", "StageAdapter",
]
