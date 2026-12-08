import hashlib
import os
from pathlib import Path
from uuid import uuid4

import torch
from safetensors.torch import load_file, save_file

from .base import fingerprint, snapshot


class CosmosLanguageEncoder:
    def __init__(self, path, cache_dir, device="cpu", layer=-1):
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        path = snapshot(path)
        self.sha256 = fingerprint(path)
        self.device, self.layer = torch.device(device), layer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        kind = AutoConfig.from_pretrained(path, local_files_only=True).model_type
        cls = {"qwen2_5_vl": Qwen2_5_VLForConditionalGeneration, "qwen3_vl": Qwen3VLForConditionalGeneration}[kind]
        self.reason1 = kind == "qwen2_5_vl"
        if self.reason1 and layer != -1:
            raise ValueError("Cosmos-Predict2.5 uses the complete Reason1 layer stack")
        self.model = (
            cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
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
        features = "cosmos2.5/reason1_all_layers_512" if self.reason1 else self.layer
        key = hashlib.sha256(f"{self.sha256}\0{features}\0{text}".encode()).hexdigest()
        path = self.cache / (key + ".safetensors")
        if path.exists():
            data = load_file(str(path))
            return data["embedding"].to(self.device), data["mask"].to(self.device)
        if self.reason1:
            from diffusers.pipelines.cosmos.pipeline_cosmos2_5_predict import Cosmos2_5_PredictBasePipeline
            from types import SimpleNamespace

            # Use the upstream chat template, padding and per-token layer standardization exactly.
            components = SimpleNamespace(tokenizer=self.tokenizer, text_encoder=self.model)
            emb = Cosmos2_5_PredictBasePipeline._get_prompt_embeds(
                components, text, device=self.device, dtype=torch.bfloat16
            )
            mask = torch.ones(emb.shape[:2], device=emb.device, dtype=torch.bool)
        else:
            tokens = self.tokenizer(text, return_tensors="pt").to(self.device)
            y = self.model.model(**tokens, output_hidden_states=True, use_cache=False, return_dict=True)
            emb, mask = y.hidden_states[self.layer].bfloat16(), tokens.attention_mask.bool()
        tmp = path.with_suffix("." + uuid4().hex + ".tmp")
        save_file({"embedding": emb.cpu().contiguous(), "mask": mask.cpu().contiguous()}, str(tmp))
        os.replace(tmp, path)
        return emb, mask
