"""Quy ước file binary: weight int8 row-major [output][input]."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# name, output rows, input columns, checkpoint weight, checkpoint BN, reverse columns
LAYERS = (
    ('emb_proj', 64, 32, 'patch_embed.proj_dense', 'patch_embed.proj_bn', False),
    ('emb_rpe', 64, 64, 'patch_embed.rpe_dense', 'patch_embed.rpe_bn', False),
    ('Q', 64, 64, 'block.0.attn.q_linear', 'block.0.attn.q_bn', False),
    ('K', 64, 64, 'block.0.attn.k_linear', 'block.0.attn.k_bn', False),
    ('V', 64, 64, 'block.0.attn.v_linear', 'block.0.attn.v_bn', False),
    ('O', 64, 64, 'block.0.attn.proj_linear', 'block.0.attn.proj_bn', True),
    ('MLP1', 128, 64, 'block.0.mlp.fc1', 'block.0.mlp.bn1', True),
    ('MLP2', 64, 128, 'block.0.mlp.fc2', 'block.0.mlp.bn2', True),
    ('class', 13, 64, 'classifier_fc', 'classifier_bn', True),
)
