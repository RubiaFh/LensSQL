from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class LocalBGE:
    def __init__(self, model_dir: Path):
        t0 = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.mdl = AutoModel.from_pretrained(str(model_dir))
        if self.device == "cuda":
            self.mdl = self.mdl.half().cuda()
        self.mdl.eval()
        self.memo: dict[str, np.ndarray] = {}
        print(f"[bge-m3] loaded on {self.device} in {time.time() - t0:.1f}s", flush=True)

    def encode_many(self, texts: list[str], batch_size: int = 128) -> dict[str, np.ndarray]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.memo]
        if todo:
            t0 = time.time()
            with torch.no_grad():
                for i in range(0, len(todo), batch_size):
                    chunk = todo[i : i + batch_size]
                    inp = self.tok(
                        chunk, padding=True, truncation=True, max_length=512, return_tensors="pt"
                    ).to(self.device)
                    out = self.mdl(**inp).last_hidden_state[:, 0].float()
                    vecs = torch.nn.functional.normalize(out, p=2, dim=-1).cpu().numpy()
                    for text, vec in zip(chunk, vecs):
                        self.memo[text] = vec.astype(np.float32)
            if len(todo) > 100:
                print(
                    f"[bge-m3] encoded {len(todo)} unique texts in {time.time() - t0:.1f}s", flush=True
                )
        return {t: self.memo[t] for t in texts}


class Reranker:
    def __init__(self, path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.net = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device).eval()
        if self.device == "cuda":
            self.net.half()

    @torch.inference_mode()
    def __call__(self, query, docs, top_n):
        values = []
        for pos in range(0, len(docs), 24):
            pairs = [(query, doc) for doc in docs[pos : pos + 24]]
            x = self.tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to(
                self.device
            )
            logits = self.net(**x).logits.float().reshape(-1)
            values.extend(logits.sigmoid().tolist())
        return [
            dict(index=i, score=values[i])
            for i in sorted(range(len(values)), key=lambda i: -values[i])[:top_n]
        ]
