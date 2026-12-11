"""Classic DiT blocks with global FlashAttention over Gaussian scenes."""

import math

import gin
import torch
from torch import nn
from torch.nn import functional as F
from utils.spatial_coordinates import voxel_patch_layout

try:
    import flash_attn
except ImportError:
    flash_attn = None


class TimestepEmbedding(nn.Module):
    def __init__(self, channels, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, channels), nn.SiLU(), nn.Linear(channels, channels))

    def forward(self, time):
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, device=time.device).float() / half)
        angles = time.float()[:, None] * frequencies
        embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return self.mlp(embedding)


def apply_patch_rope(qkv, positions):
    """Rotate query and key channel pairs using patch indices or 3D voxel coordinates."""
    head_dim = qkv.shape[-1]
    if positions.ndim == 1:
        frequencies = torch.exp(-math.log(10000) * torch.arange(0, head_dim, 2, device=qkv.device, dtype=torch.float32) / head_dim)
        angles = positions.to(torch.float32)[:, None] * frequencies
    else:
        pairs = head_dim // 2
        sizes = [pairs // 3 + (axis < pairs % 3) for axis in range(3)]
        angles = torch.cat([positions[:, axis, None].float() * torch.exp(
            -math.log(10000) * torch.arange(size, device=qkv.device, dtype=torch.float32) / size)
                            for axis, size in enumerate(sizes)], dim=-1)
    cosine, sine = angles.cos()[:, None, :], angles.sin()[:, None, :]
    query_key = qkv[:, :2].float().reshape(qkv.shape[0], 2, qkv.shape[2], head_dim // 2, 2)
    real, imaginary = query_key.unbind(-1)
    rotated = torch.stack((real * cosine[:, None] - imaginary * sine[:, None],
                           real * sine[:, None] + imaginary * cosine[:, None]), dim=-1)
    return torch.cat((rotated.flatten(-2).to(qkv.dtype), qkv[:, 2:]), dim=1)


class GaussianDiTBlock(nn.Module):
    def __init__(self, channels, num_heads, mlp_ratio):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 6 * channels))

    def forward(self, features, time, batch, cu_seqlens, max_seqlen, patch_positions=None):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(time)[batch].chunk(6, dim=-1)
        query = self.norm1(features) * (1 + scale_a) + shift_a
        qkv = self.qkv(query).reshape(-1, 3, self.num_heads, self.head_dim)
        if patch_positions is not None:
            qkv = apply_patch_rope(qkv, patch_positions)
        packed = qkv if qkv.dtype in (torch.float16, torch.bfloat16) else qkv.half()
        # Cumulative scene lengths prevent attention from crossing scene boundaries.
        attended = flash_attn.flash_attn_varlen_qkvpacked_func(
            packed.contiguous(), cu_seqlens, max_seqlen=max_seqlen, dropout_p=0.0
        ).reshape_as(features).to(qkv.dtype)
        features = features + gate_a * self.proj(attended)
        query = self.norm2(features) * (1 + scale_m) + shift_m
        return features + gate_m * self.mlp(query)


class GaussianDiTFinalLayer(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 2 * channels))
        self.linear = nn.Linear(channels, out_channels)

    def forward(self, features, time, batch):
        shift, scale = self.adaLN_modulation(time)[batch].chunk(2, dim=-1)
        return self.linear(self.norm(features) * (1 + scale) + shift)


@gin.configurable
class GaussianDiT(nn.Module):
    """Predict packed Gaussian velocities with scene-wide DiT attention."""

    def __init__(self, in_channels, out_channels, max_gaussians=1000, depth=12, channels=384,
                 num_heads=6, mlp_ratio=4, frequency_embedding_size=256, position_mode="coordinate",
                 patch_size=1, patch_rope=False, morton_rank_encoding=True, patch_rope_mode="index"):
        super().__init__()
        if max_gaussians < 1 or depth < 1 or channels < 1 or num_heads < 1 or channels % num_heads:
            raise ValueError("Invalid Gaussian DiT dimensions or maximum Gaussian count")
        if mlp_ratio <= 0 or frequency_embedding_size < 2:
            raise ValueError("mlp_ratio must be positive and frequency_embedding_size must be at least 2")
        if position_mode not in ("coordinate", "morton_rank"):
            raise ValueError(f"Unsupported position_mode={position_mode!r}")
        if position_mode == "morton_rank" and channels < 2:
            raise ValueError("Morton-rank position encoding requires at least two channels")
        if not isinstance(patch_size, int) or isinstance(patch_size, bool) or patch_size < 1:
            raise ValueError("patch_size must be a positive integer")
        if patch_size > 1 and position_mode != "morton_rank":
            raise ValueError("patch_size > 1 requires morton_rank position mode")
        if patch_rope and (channels // num_heads) % 2:
            raise ValueError("patch_rope requires an even attention head dimension")
        if patch_rope_mode not in ("index", "voxel"):
            raise ValueError("patch_rope_mode must be index or voxel")
        if patch_rope_mode == "voxel":
            edge = round(patch_size ** (1 / 3))
            if edge ** 3 != patch_size:
                raise ValueError("Voxel patch_size must be a perfect cube")
            if position_mode != "morton_rank":
                raise ValueError("Voxel patches require morton_rank position mode")
            if patch_rope and channels // num_heads < 6:
                raise ValueError("Voxel RoPE requires at least six channels per attention head")
        self.patch_rope = patch_rope
        self.patch_rope_mode = patch_rope_mode
        self.voxel_layouts = {}
        self.morton_rank_encoding = morton_rank_encoding
        self.max_gaussians = max_gaussians
        self.output_dim = out_channels
        self.position_mode = position_mode
        self.patch_size = patch_size
        self.feature_embedding = nn.Sequential(nn.Linear(in_channels, channels), nn.GELU(), nn.Linear(channels, channels))
        if patch_size > 1:
            self.patch_embedding = nn.Linear(patch_size * channels, channels)
        if position_mode == "coordinate":
            self.coordinate_embedding = nn.Sequential(nn.Linear(3, channels), nn.GELU(), nn.Linear(channels, channels))
        else:
            positions = torch.arange(max_gaussians, dtype=torch.float32)[:, None]
            frequencies = torch.exp(-math.log(10000) * torch.arange(channels // 2).float() / (channels // 2))
            angles = positions * frequencies
            embedding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
            if channels % 2:
                embedding = torch.cat((embedding, embedding.new_zeros(max_gaussians, 1)), dim=-1)
            self.register_buffer("position_embedding", embedding, persistent=False)
        self.timestep_embedding = TimestepEmbedding(channels, frequency_embedding_size)
        self.blocks = nn.ModuleList([GaussianDiTBlock(channels, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = GaussianDiTFinalLayer(channels, patch_size * out_channels)

        # AdaLN-Zero starts every transformer block as an identity map.
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def voxel_layout(self, count, device):
        key = (count, device)
        if key not in self.voxel_layouts:
            self.voxel_layouts[key] = tuple(value.to(device) for value in voxel_patch_layout(count, self.patch_size))
        return self.voxel_layouts[key]

    def forward_fixed(self, data_dict):
        """Run equal-size scenes without per-scene patching or GPU count reads."""
        feat = data_dict["feat"]
        if flash_attn is None or not feat.is_cuda:
            raise RuntimeError("GaussianDiT requires flash_attn and CUDA")
        batch_size, count = feat.shape[:2]
        if not 1 <= count <= self.max_gaussians or batch_size < 1:
            raise ValueError("Invalid fixed-size Gaussian batch")
        features = self.feature_embedding(feat)
        if self.position_mode == "coordinate":
            features = features + self.coordinate_embedding(data_dict["coord"])
        elif self.morton_rank_encoding:
            features = features + self.position_embedding[:count].to(features.dtype)
        if self.patch_rope_mode == "voxel":
            order, inverse, voxel_positions = self.voxel_layout(count, feat.device)
            features = features[:, order]
        tokens = (count + self.patch_size - 1) // self.patch_size
        if self.patch_size > 1:
            padding = tokens * self.patch_size - count
            features = F.pad(features, (0, 0, 0, padding))
            features = self.patch_embedding(features.reshape(batch_size, tokens, -1))
        features = features.reshape(batch_size * tokens, -1)
        batch = torch.arange(batch_size, device=feat.device).repeat_interleave(tokens)
        cu_seqlens = torch.arange(batch_size + 1, device=feat.device, dtype=torch.int32) * tokens
        time = self.timestep_embedding(data_dict["timesteps"])
        positions = None
        if self.patch_rope:
            positions = (voxel_positions.repeat(batch_size, 1) if self.patch_rope_mode == "voxel"
                         else torch.arange(tokens, device=feat.device).repeat(batch_size))
        for block in self.blocks:
            features = block(features, time, batch, cu_seqlens, tokens, positions)
        velocity = self.final_layer(features, time, batch)
        if self.patch_rope_mode == "voxel":
            return velocity.reshape(batch_size, count, self.output_dim)[:, inverse]
        if self.patch_size > 1:
            return velocity.reshape(batch_size, tokens * self.patch_size, self.output_dim)[:, :count]
        return velocity.reshape(batch_size, count, self.output_dim)

    def forward(self, data_dict):
        if data_dict.get("fixed_batch", False):
            return self.forward_fixed(data_dict)
        if flash_attn is None or not data_dict["feat"].is_cuda:
            raise RuntimeError("GaussianDiT requires flash_attn and CUDA")
        feat = data_dict["feat"]
        offset, timesteps = data_dict["offset"], data_dict["timesteps"]
        if offset.ndim != 1 or len(offset) != len(timesteps) or not len(offset) or offset[-1] != len(feat):
            raise ValueError("Scene offsets and timesteps must cover all Gaussians")
        counts = torch.diff(torch.cat([offset.new_zeros(1), offset]))
        if (counts < 1).any() or (counts > self.max_gaussians).any():
            raise ValueError(f"Each scene must contain 1 to {self.max_gaussians} Gaussians")
        if self.position_mode == "coordinate":
            coord = data_dict["coord"]
            if coord.shape != (len(feat), 3):
                raise ValueError("Expected one current coordinate per Gaussian")

        features = self.feature_embedding(feat)
        if self.position_mode == "coordinate":
            features = features + self.coordinate_embedding(coord)
        elif self.morton_rank_encoding:
            # Every scene starts at slot zero, regardless of its packed offset.
            starts = torch.cat([offset.new_zeros(1), offset[:-1]])
            indices = torch.arange(len(feat), device=feat.device) - torch.repeat_interleave(starts, counts)
            features = features + self.position_embedding[indices].to(features.dtype)
        if self.patch_rope_mode == "voxel":
            scene_counts = counts.tolist()
            layouts = [self.voxel_layout(count, feat.device) for count in scene_counts]
            features = torch.cat([scene[layout[0]] for scene, layout in zip(features.split(scene_counts), layouts)])
        if self.patch_size > 1:
            # Pad each scene independently so a patch never crosses a scene boundary.
            scene_counts = counts.tolist()
            patches = []
            for scene_features in features.split(scene_counts):
                padding = (-len(scene_features)) % self.patch_size
                patches.append(F.pad(scene_features, (0, 0, 0, padding)).reshape(-1, self.patch_size * features.shape[-1]))
            features = self.patch_embedding(torch.cat(patches))
            token_counts = torch.div(counts + self.patch_size - 1, self.patch_size, rounding_mode="floor")
        else:
            token_counts = counts
        batch = torch.repeat_interleave(torch.arange(len(offset), device=feat.device), token_counts)
        cu_seqlens = torch.cat([offset.new_zeros(1), token_counts.cumsum(0)]).to(torch.int32).contiguous()
        time = self.timestep_embedding(timesteps)
        max_seqlen = int(token_counts.max().item())
        positions = None
        if self.patch_rope:
            positions = (torch.cat([layout[2] for layout in layouts]) if self.patch_rope_mode == "voxel" else
                         torch.arange(len(features), device=feat.device) - torch.repeat_interleave(cu_seqlens[:-1], token_counts))
        for block in self.blocks:
            features = block(features, time, batch, cu_seqlens, max_seqlen, positions)
        velocity = self.final_layer(features, time, batch)
        if self.patch_rope_mode == "voxel":
            scenes = velocity.reshape(-1, self.output_dim).split(scene_counts)
            return torch.cat([scene[layout[1]] for scene, layout in zip(scenes, layouts)])
        if self.patch_size > 1:
            # Discard padded Gaussian outputs while preserving each scene's input order.
            velocity = velocity.reshape(-1, self.patch_size, self.output_dim)
            velocity = torch.cat([scene.reshape(-1, self.output_dim)[:count]
                                  for scene, count in zip(velocity.split(token_counts.tolist()), scene_counts)])
        return velocity
