from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int
    embed_dim: int
    num_heads: int
    num_layers: int
    max_seq_len: int
    dropout: float


@dataclass
class TrainingConfig:
    batch_size: int
    learning_rate: float
    weight_decay: float
    epochs: int
    warmup_steps: int
    grad_clip: float
    checkpoint_dir: str
    report_dir: str
    device: str
    seed: int
    dataset: str
    dataset_name: str
    dataset_split: str
    max_samples: int


@dataclass
class EvaluationConfig:
    eval_samples: int
    python_syntax_checks: int


@dataclass
class ImprovementConfig:
    patience: int
    lr_factor: float
    scale_threshold: float
    max_layers: int
    max_embed_dim: int
    commit_changes: bool


@dataclass
class AxonConfig:
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    improvement: ImprovementConfig

    @staticmethod
    def load(path: str | Path) -> "AxonConfig":
        data = yaml.safe_load(Path(path).read_text())
        return AxonConfig(
            model=ModelConfig(**data["model"]),
            training=TrainingConfig(**data["training"]),
            evaluation=EvaluationConfig(**data["evaluation"]),
            improvement=ImprovementConfig(**data["improvement"]),
        )

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "improvement": self.improvement.__dict__,
        }
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False))
