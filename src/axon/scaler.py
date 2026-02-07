import argparse
import json
import subprocess
from pathlib import Path

from axon.config import AxonConfig


def scale(config_path: str) -> bool:
    config = AxonConfig.load(config_path)
    metrics_path = Path(config.training.report_dir) / "metrics.json"
    if not metrics_path.exists():
        return False
    metrics = json.loads(metrics_path.read_text())
    loss_history = metrics.get("loss_history", [])
    if len(loss_history) < config.improvement.patience:
        return False

    last_losses = loss_history[-config.improvement.patience :]
    plateau = max(last_losses) - min(last_losses) < config.improvement.scale_threshold
    if not plateau:
        return False

    if config.model.num_layers < config.improvement.max_layers:
        config.model.num_layers += 1
    if config.model.embed_dim < config.improvement.max_embed_dim:
        config.model.embed_dim += 64

    config.save(config_path)

    if config.improvement.commit_changes:
        subprocess.run(["git", "add", config_path], check=False)
        subprocess.run(["git", "commit", "-m", "Scale model capacity"], check=False)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/axon.yaml")
    args = parser.parse_args()
    scaled = scale(args.config)
    print("scaled" if scaled else "no_change")
