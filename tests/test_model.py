import torch

from axon.model import AxonModelConfig, AxonTransformer


def test_forward_shape():
    config = AxonModelConfig(
        vocab_size=256,
        embed_dim=64,
        num_heads=4,
        num_layers=1,
        max_seq_len=16,
        dropout=0.1,
    )
    model = AxonTransformer(config)
    input_ids = torch.randint(0, 256, (2, 16))
    logits = model(input_ids)
    assert logits.shape == (2, 16, 256)
