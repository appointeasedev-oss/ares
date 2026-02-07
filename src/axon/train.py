import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from axon.config import AxonConfig
from axon.data_manager import DataManager
from axon.model import AxonModelConfig, AxonTransformer
from axon.tokenizer import ByteTokenizer


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_batches(tokens: np.ndarray, batch_size: int) -> list[np.ndarray]:
    batches = []
    for idx in range(0, len(tokens), batch_size):
        batches.append(tokens[idx : idx + batch_size])
    return batches


def train(config_path: str) -> None:
    config = AxonConfig.load(config_path)
    set_seed(config.training.seed)

    model_config = AxonModelConfig(**config.model.__dict__)
    model = AxonTransformer(model_config)
    device = torch.device(config.training.device)
    model.to(device)

    tokenizer = ByteTokenizer(config.model.vocab_size)
    data_manager = DataManager(
        dataset=config.training.dataset,
        dataset_name=config.training.dataset_name,
        dataset_split=config.training.dataset_split,
        max_samples=config.training.max_samples,
    )
    texts = data_manager.load_texts()
    tokens = tokenizer.batch_encode(texts, config.model.max_seq_len)
    batches = build_batches(tokens, config.training.batch_size)

    optimizer = AdamW(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    losses: list[float] = []
    for epoch in range(config.training.epochs):
        epoch_losses = []
        for batch in tqdm(batches, desc=f"epoch {epoch+1}"):
            batch_tensor = torch.tensor(batch, device=device)
            logits = model(batch_tensor)
            target = batch_tensor
            loss = loss_fn(logits.view(-1, logits.size(-1)), target.view(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
            optimizer.step()
            epoch_losses.append(loss.item())
        losses.append(float(np.mean(epoch_losses)))

    checkpoint_dir = Path(config.training.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_dir / "axon.pt")

    report_dir = Path(config.training.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / "metrics.json"
    metrics = {
        "loss": losses[-1] if losses else None,
        "loss_history": losses,
        "epochs": config.training.epochs,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/axon.yaml")
    args = parser.parse_args()
    train(args.config)
