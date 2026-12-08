import hashlib
import os
from pathlib import Path
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file

from .base import fingerprint, snapshot


class CosmosLanguageEncoder:
    def __init__(self, path, cache_dir, device="cpu", layer=-1):
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        path = snapshot(path)
        self.sha256 = fingerprint(path)
        self.device, self.layer = torch.device(device), layer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def encode(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected a nonempty global T1 instruction")
        key = hashlib.sha256(f"{self.sha256}\0{self.layer}\0{text}".encode()).hexdigest()
        path = self.cache / (key + ".safetensors")
        if path.exists():
            data = load_file(str(path))
            return data["embedding"].to(self.device), data["mask"].to(self.device)
        tokens = self.tokenizer(text, return_tensors="pt").to(self.device)
        y = self.model.model(**tokens, output_hidden_states=True, use_cache=False, return_dict=True)
        emb, mask = y.hidden_states[self.layer].bfloat16(), tokens.attention_mask.bool()
        tmp = path.with_suffix("." + uuid4().hex + ".tmp")
        save_file({"embedding": emb.cpu().contiguous(), "mask": mask.cpu().contiguous()}, str(tmp))
        os.replace(tmp, path)
        return emb, mask
