import argparse
import ast
import json
from pathlib import Path

import torch

from axon.config import AxonConfig
from axon.model import AxonModelConfig, AxonTransformer
from axon.tokenizer import ByteTokenizer


def evaluate(config_path: str) -> None:
    config = AxonConfig.load(config_path)
    model_config = AxonModelConfig(**config.model.__dict__)
    model = AxonTransformer(model_config)
    checkpoint_path = Path(config.training.checkpoint_dir) / "axon.pt"
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

    tokenizer = ByteTokenizer(config.model.vocab_size)
    prompt = "def hello_world():\n    print('hello')\n"
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    output_ids = model.generate(input_ids, max_new_tokens=64)
    output_text = tokenizer.decode(output_ids[0].tolist())

    syntax_checks = 0
    syntax_passed = 0
    for _ in range(config.evaluation.python_syntax_checks):
        syntax_checks += 1
        try:
            ast.parse(output_text)
            syntax_passed += 1
        except SyntaxError:
            continue

    report_dir = Path(config.training.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / "eval.json"
    metrics = {
        "sample": output_text,
        "syntax_pass_rate": syntax_passed / max(1, syntax_checks),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/axon.yaml")
    args = parser.parse_args()
    evaluate(args.config)
