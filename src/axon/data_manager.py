from dataclasses import dataclass
from typing import Iterable

from datasets import load_dataset


@dataclass
class DataManager:
    dataset: str
    dataset_name: str
    dataset_split: str
    max_samples: int

    def load_texts(self) -> list[str]:
        if self.dataset == "synthetic":
            return self._synthetic_samples()
        dataset = load_dataset(self.dataset, self.dataset_name, split=self.dataset_split)
        records = []
        for idx, row in enumerate(dataset):
            if idx >= self.max_samples:
                break
            text = row.get("text") or row.get("content") or ""
            records.append(text)
        return records or self._synthetic_samples()

    def _synthetic_samples(self) -> list[str]:
        return [
            "def add(a, b): return a + b",
            "class Counter: pass",
            "for i in range(10): print(i)",
            "AXON learns from scratch.",
            "print('hello world')",
        ]

    def stream_texts(self) -> Iterable[str]:
        for text in self.load_texts():
            yield text
