"""Reference-axis learning modules.

ACRAN (Anatomy-Correspondence Reference Axis Network) takes two point sets
from the predicted ID1 and ID6 masks, updates them with anatomy-conditioned
cross-attention, and learns how each point correspondence departs from the
uniform correspondence. The uniform correspondence is anchored exactly to the
B0 centroid-to-centroid direction, so the network learns double-angle axis
deviations relative to B0 rather than a free angle regression.

``GlobalFeatureBaseline`` is a matched global-pooling ablation used only to
test whether point-level correspondence voting adds value beyond a generic
global feature regressor.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class StagewiseTokenEncoder(nn.Module):
    def __init__(
        self,
        stage_dims: tuple[int, ...],
        point_geometry_dim: int,
        structure_geometry_dim: int,
        d_model: int,
        dropout: float,
    ):
        super().__init__()
        self.stage_dims = tuple(int(value) for value in stage_dims)
        self.stage_norms = nn.ModuleList([nn.LayerNorm(dim) for dim in self.stage_dims])
        input_dim = sum(self.stage_dims) + point_geometry_dim + structure_geometry_dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        features: torch.Tensor,
        point_geometry: torch.Tensor,
        structure_geometry: torch.Tensor,
    ) -> torch.Tensor:
        chunks = torch.split(features, self.stage_dims, dim=-1)
        normalized = [
            norm(chunk) for norm, chunk in zip(self.stage_norms, chunks)
        ]
        expanded_structure = structure_geometry.unsqueeze(1).expand(
            -1, features.shape[1], -1
        )
        token_input = torch.cat(normalized + [point_geometry, expanded_structure], dim=-1)
        return self.norm(self.proj(token_input))


class AnatomyCrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.self_attn_id1 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.self_attn_id6 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_id1 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_id6 = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_self1 = nn.LayerNorm(d_model)
        self.norm_self6 = nn.LayerNorm(d_model)
        self.norm_cross1 = nn.LayerNorm(d_model)
        self.norm_cross6 = nn.LayerNorm(d_model)
        self.norm_ffn1 = nn.LayerNorm(d_model)
        self.norm_ffn6 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _run_attention(attention, query, key, value, key_padding_mask):
        all_masked = key_padding_mask.all(dim=1, keepdim=True)
        safe_mask = key_padding_mask & ~all_masked
        output, _ = attention(
            query,
            key,
            value,
            key_padding_mask=safe_mask,
            need_weights=False,
        )
        return output

    def forward(
        self,
        tokens_id1: torch.Tensor,
        tokens_id6: torch.Tensor,
        valid_id1: torch.Tensor,
        valid_id6: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        padding_id1 = ~valid_id1
        padding_id6 = ~valid_id6
        self_id1 = self._run_attention(
            self.self_attn_id1, tokens_id1, tokens_id1, tokens_id1, padding_id1
        )
        self_id6 = self._run_attention(
            self.self_attn_id6, tokens_id6, tokens_id6, tokens_id6, padding_id6
        )
        tokens_id1 = self.norm_self1(tokens_id1 + self.dropout(self_id1))
        tokens_id6 = self.norm_self6(tokens_id6 + self.dropout(self_id6))

        cross_id1 = self._run_attention(
            self.cross_attn_id1, tokens_id1, tokens_id6, tokens_id6, padding_id6
        )
        cross_id6 = self._run_attention(
            self.cross_attn_id6, tokens_id6, tokens_id1, tokens_id1, padding_id1
        )
        tokens_id1 = self.norm_cross1(tokens_id1 + self.dropout(cross_id1))
        tokens_id6 = self.norm_cross6(tokens_id6 + self.dropout(cross_id6))

        tokens_id1 = self.norm_ffn1(tokens_id1 + self.ffn(tokens_id1))
        tokens_id6 = self.norm_ffn6(tokens_id6 + self.ffn(tokens_id6))
        return tokens_id1, tokens_id6


def _masked_softmax(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(~valid, -1e9)
    weights = torch.softmax(masked, dim=-1)
    weights = weights * valid.to(weights.dtype)
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def _rotate_double_angle(base: torch.Tensor, deviation: torch.Tensor) -> torch.Tensor:
    """Rotate a double-angle vector by another double-angle deviation vector."""
    return torch.stack(
        [
            base[..., 0] * deviation[..., 0] - base[..., 1] * deviation[..., 1],
            base[..., 0] * deviation[..., 1] + base[..., 1] * deviation[..., 0],
        ],
        dim=-1,
    )


def _axial_deviation_votes(
    uniform_displacements: torch.Tensor,
    correspondence_displacements: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert correspondence departures from uniform into axial deviation votes."""
    uniform_norm = uniform_displacements.norm(dim=-1)
    new_norm = correspondence_displacements.norm(dim=-1)
    valid = valid & (uniform_norm > 1e-6) & (new_norm > 1e-6)
    uniform_theta = torch.atan2(uniform_displacements[..., 1], uniform_displacements[..., 0])
    new_theta = torch.atan2(
        correspondence_displacements[..., 1], correspondence_displacements[..., 0]
    )
    delta = new_theta - uniform_theta
    delta = torch.remainder(delta + math.pi / 2.0, math.pi) - math.pi / 2.0
    deviation = torch.stack([torch.cos(2.0 * delta), torch.sin(2.0 * delta)], dim=-1)
    return deviation * valid.unsqueeze(-1).to(deviation.dtype), valid


class ACRAN(nn.Module):
    """Anatomy-Correspondence Reference Axis Network."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = (256, 128, 64),
        point_geometry_dim: int = 6,
        structure_geometry_dim: int = 10,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.encoder_id1 = StagewiseTokenEncoder(
            stage_dims, point_geometry_dim, structure_geometry_dim, d_model, dropout
        )
        self.encoder_id6 = StagewiseTokenEncoder(
            stage_dims, point_geometry_dim, structure_geometry_dim, d_model, dropout
        )
        self.type_id1 = nn.Parameter(torch.zeros(d_model))
        self.type_id6 = nn.Parameter(torch.zeros(d_model))
        self.layers = nn.ModuleList(
            [AnatomyCrossAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.query_id1 = nn.Linear(d_model, d_model)
        self.key_id6 = nn.Linear(d_model, d_model)
        self.query_id6 = nn.Linear(d_model, d_model)
        self.key_id1 = nn.Linear(d_model, d_model)
        self.confidence_id1 = nn.Linear(d_model, 1)
        self.confidence_id6 = nn.Linear(d_model, 1)
        self.correspondence_gate = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        features_id1: torch.Tensor,
        features_id6: torch.Tensor,
        points_id1: torch.Tensor,
        points_id6: torch.Tensor,
        valid_id1: torch.Tensor,
        valid_id6: torch.Tensor,
        point_geo_id1: torch.Tensor,
        point_geo_id6: torch.Tensor,
        struct_geo_id1: torch.Tensor,
        struct_geo_id6: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        tokens_id1 = self.encoder_id1(features_id1, point_geo_id1, struct_geo_id1) + self.type_id1
        tokens_id6 = self.encoder_id6(features_id6, point_geo_id6, struct_geo_id6) + self.type_id6
        for layer in self.layers:
            tokens_id1, tokens_id6 = layer(tokens_id1, tokens_id6, valid_id1, valid_id6)

        has_id1 = valid_id1.any(dim=1)
        has_id6 = valid_id6.any(dim=1)
        b0_dx = struct_geo_id1[:, 0] - struct_geo_id6[:, 0]
        b0_dy = struct_geo_id1[:, 1] - struct_geo_id6[:, 1]
        b0_norm = torch.sqrt(b0_dx * b0_dx + b0_dy * b0_dy)
        b0_valid = has_id1 & has_id6 & (b0_norm > 1e-6)
        b0_theta = torch.atan2(b0_dy, b0_dx)
        b0_vector = torch.stack(
            [torch.cos(2.0 * b0_theta), torch.sin(2.0 * b0_theta)], dim=-1
        ) * b0_valid.unsqueeze(-1).to(b0_theta.dtype)

        scale = math.sqrt(float(self.d_model))
        q1 = self.query_id1(tokens_id1)
        k6 = self.key_id6(tokens_id6)
        q6 = self.query_id6(tokens_id6)
        k1 = self.key_id1(tokens_id1)

        logits_id1_to_id6 = self.correspondence_gate * torch.einsum("bid,bjd->bij", q1, k6) / scale
        weights_id1_to_id6 = _masked_softmax(logits_id1_to_id6, valid_id6[:, None, :])
        uniform_id6 = valid_id6.to(weights_id1_to_id6.dtype) / valid_id6.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        mean_id6 = torch.einsum("bj,bjd->bd", uniform_id6, points_id6)
        delta_weights_id1 = weights_id1_to_id6 - uniform_id6[:, None, :]
        delta_expected_id6 = torch.einsum("bij,bjd->bid", delta_weights_id1, points_id6)
        uniform_displacements_id1 = mean_id6[:, None, :] - points_id1
        displacements_id1 = uniform_displacements_id1 + delta_expected_id6
        valid_votes_id1 = valid_id1 & has_id6[:, None]
        deviation_id1, valid_votes_id1 = _axial_deviation_votes(
            uniform_displacements_id1, displacements_id1, valid_votes_id1
        )

        logits_id6_to_id1 = self.correspondence_gate * torch.einsum("bjd,bid->bji", q6, k1) / scale
        weights_id6_to_id1 = _masked_softmax(logits_id6_to_id1, valid_id1[:, None, :])
        uniform_id1 = valid_id1.to(weights_id6_to_id1.dtype) / valid_id1.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        mean_id1 = torch.einsum("bi,bid->bd", uniform_id1, points_id1)
        delta_weights_id6 = weights_id6_to_id1 - uniform_id1[:, None, :]
        delta_expected_id1 = torch.einsum("bji,bid->bjd", delta_weights_id6, points_id1)
        uniform_displacements_id6 = mean_id1[:, None, :] - points_id6
        displacements_id6 = uniform_displacements_id6 + delta_expected_id1
        valid_votes_id6 = valid_id6 & has_id1[:, None]
        deviation_id6, valid_votes_id6 = _axial_deviation_votes(
            uniform_displacements_id6, displacements_id6, valid_votes_id6
        )

        confidence_logits_id1 = self.confidence_id1(tokens_id1).squeeze(-1)
        confidence_logits_id6 = self.confidence_id6(tokens_id6).squeeze(-1)
        token_weights_id1 = _masked_softmax(confidence_logits_id1, valid_votes_id1)
        token_weights_id6 = _masked_softmax(confidence_logits_id6, valid_votes_id6)
        deviation_id1 = torch.einsum("bi,bid->bd", token_weights_id1, deviation_id1)
        deviation_id6 = torch.einsum("bi,bid->bd", token_weights_id6, deviation_id6)
        deviation_raw = 0.5 * (deviation_id1 + deviation_id6)
        deviation_norm = deviation_raw.norm(dim=-1, keepdim=True)
        valid_output = b0_valid & (deviation_norm.squeeze(-1) > 1e-6)
        deviation = deviation_raw / deviation_norm.clamp_min(1e-8)
        vector_raw = _rotate_double_angle(b0_vector, deviation_raw)
        vector = _rotate_double_angle(b0_vector, deviation)
        vector = vector * valid_output.unsqueeze(-1).to(vector.dtype)
        angle_deg = 0.5 * torch.rad2deg(torch.atan2(vector[:, 1], vector[:, 0])) % 180.0

        entropy_id1 = -(weights_id1_to_id6 * torch.log(weights_id1_to_id6.clamp_min(1e-8))).sum(dim=-1)
        entropy_id6 = -(weights_id6_to_id1 * torch.log(weights_id6_to_id1.clamp_min(1e-8))).sum(dim=-1)
        attention_entropy = 0.5 * (entropy_id1.mean(dim=-1) + entropy_id6.mean(dim=-1))
        votes_id1 = _rotate_double_angle(b0_vector[:, None, :], deviation_id1)
        votes_id6 = _rotate_double_angle(b0_vector[:, None, :], deviation_id6)
        return {
            "vector": vector,
            "vector_raw": vector_raw,
            "angle_deg": angle_deg,
            "valid": valid_output,
            "attention_entropy": attention_entropy,
            "votes_id1": votes_id1,
            "votes_id6": votes_id6,
        }


class GlobalFeatureBaseline(nn.Module):
    """Matched global-pooling Reference-axis ablation (not a candidate)."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = (256, 128, 64),
        point_geometry_dim: int = 6,
        structure_geometry_dim: int = 10,
        d_model: int = 128,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = StagewiseTokenEncoder(
            stage_dims, point_geometry_dim, structure_geometry_dim, d_model, dropout
        )
        input_dim = 2 * d_model + 2 * structure_geometry_dim
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    @staticmethod
    def _masked_mean(tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        weights = valid.to(tokens.dtype).unsqueeze(-1)
        total = (tokens * weights).sum(dim=1)
        count = weights.sum(dim=1).clamp_min(1.0)
        return total / count

    def forward(
        self,
        features_id1: torch.Tensor,
        features_id6: torch.Tensor,
        points_id1: torch.Tensor,
        points_id6: torch.Tensor,
        valid_id1: torch.Tensor,
        valid_id6: torch.Tensor,
        point_geo_id1: torch.Tensor,
        point_geo_id6: torch.Tensor,
        struct_geo_id1: torch.Tensor,
        struct_geo_id6: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del points_id1, points_id6
        tokens_id1 = self.encoder(features_id1, point_geo_id1, struct_geo_id1)
        tokens_id6 = self.encoder(features_id6, point_geo_id6, struct_geo_id6)
        pooled_id1 = self._masked_mean(tokens_id1, valid_id1)
        pooled_id6 = self._masked_mean(tokens_id6, valid_id6)
        raw = self.head(torch.cat([pooled_id1, pooled_id6, struct_geo_id1, struct_geo_id6], dim=-1))
        has_both = valid_id1.any(dim=1) & valid_id6.any(dim=1)
        vector_norm = raw.norm(dim=-1, keepdim=True)
        vector = raw / vector_norm.clamp_min(1e-8)
        valid_output = (vector_norm.squeeze(-1) > 1e-8) & has_both
        vector = vector * valid_output.unsqueeze(-1).to(vector.dtype)
        angle_deg = 0.5 * torch.rad2deg(torch.atan2(vector[:, 1], vector[:, 0])) % 180.0
        return {
            "vector": vector,
            "vector_raw": raw,
            "angle_deg": angle_deg,
            "valid": valid_output,
        }


def axial_target_vector(target_angle_deg: torch.Tensor) -> torch.Tensor:
    radians = torch.deg2rad(2.0 * target_angle_deg)
    return torch.stack([torch.cos(radians), torch.sin(radians)], dim=-1)


def axial_vector_loss(pred_vector: torch.Tensor, target_angle_deg: torch.Tensor) -> torch.Tensor:
    target = axial_target_vector(target_angle_deg).to(pred_vector.dtype)
    return (1.0 - (pred_vector * target).sum(dim=-1)).mean()


__all__ = [
    "ACRAN",
    "GlobalFeatureBaseline",
    "axial_vector_loss",
    "axial_target_vector",
]

