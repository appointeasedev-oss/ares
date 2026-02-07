import argparse
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from axon.config import AxonConfig
from axon.model import AxonModelConfig, AxonTransformer
from axon.tokenizer import ByteTokenizer


class Prompt(BaseModel):
    text: str
    max_new_tokens: int = 64


def build_app(config_path: str) -> FastAPI:
    config = AxonConfig.load(config_path)
    model_config = AxonModelConfig(**config.model.__dict__)
    model = AxonTransformer(model_config)
    checkpoint_path = Path(config.training.checkpoint_dir) / "axon.pt"
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    tokenizer = ByteTokenizer(config.model.vocab_size)
    app = FastAPI()

    @app.post("/generate")
    def generate(prompt: Prompt) -> dict[str, str]:
        input_ids = torch.tensor([tokenizer.encode(prompt.text)], dtype=torch.long)
        output_ids = model.generate(input_ids, max_new_tokens=prompt.max_new_tokens)
        output_text = tokenizer.decode(output_ids[0].tolist())
        return {"output": output_text}

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/axon.yaml")
    args = parser.parse_args()
    app = build_app(args.config)
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
