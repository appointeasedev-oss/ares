import argparse
import json
import subprocess
from pathlib import Path

from axon.config import AxonConfig


def improve(config_path: str) -> bool:
    config = AxonConfig.load(config_path)
    metrics_path = Path(config.training.report_dir) / "metrics.json"
    if not metrics_path.exists():
        return False
    metrics = json.loads(metrics_path.read_text())
    loss_history = metrics.get("loss_history", [])
    if len(loss_history) < config.improvement.patience:
        return False

    last_losses = loss_history[-config.improvement.patience :]
    improving = min(last_losses) < max(last_losses) * (1 - config.improvement.scale_threshold)
    if improving:
        return False

    config.training.learning_rate *= config.improvement.lr_factor
    config.save(config_path)

    if config.improvement.commit_changes:
        subprocess.run(["git", "add", config_path], check=False)
        subprocess.run(["git", "commit", "-m", "Adjust learning rate for plateau"], check=False)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/axon.yaml")
    args = parser.parse_args()
    improved = improve(args.config)
    print("improved" if improved else "no_change")
