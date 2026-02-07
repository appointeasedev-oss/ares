from dataclasses import dataclass

import numpy as np


@dataclass
class ByteTokenizer:
    vocab_size: int = 8192

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8", errors="ignore")
        return [byte % self.vocab_size for byte in data]

    def decode(self, ids: list[int]) -> str:
        data = bytes([token % 256 for token in ids])
        return data.decode("utf-8", errors="ignore")

    def batch_encode(self, texts: list[str], max_length: int) -> np.ndarray:
        encoded = [self.encode(text)[:max_length] for text in texts]
        padded = [seq + [0] * (max_length - len(seq)) for seq in encoded]
        return np.array(padded, dtype=np.int64)
