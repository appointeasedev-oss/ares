from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AxonModelConfig:
    vocab_size: int
    embed_dim: int
    num_heads: int
    num_layers: int
    max_seq_len: int
    dropout: float


class AxonTransformer(nn.Module):
    def __init__(self, config: AxonModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.embed_dim * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.head = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        positions = torch.arange(0, seq_len, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch, seq_len)
        hidden = self.token_embed(input_ids) + self.pos_embed(positions)
        hidden = self.encoder(hidden)
        hidden = self.ln_f(hidden)
        return self.head(hidden)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits = self.forward(input_ids)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if input_ids.shape[1] >= self.config.max_seq_len:
                break
        return input_ids
