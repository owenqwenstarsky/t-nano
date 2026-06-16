#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import MoELMConfig, MoELanguageModel
from tokenizer_utils import EOS_TOKEN, decode, encode, load_tokenizer, token_id


def load_model(checkpoint: str, device: torch.device) -> MoELanguageModel:
    ckpt = torch.load(checkpoint, map_location=device)
    model = MoELanguageModel(MoELMConfig.from_dict(ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained MoE LM checkpoint")
    p.add_argument("--checkpoint", default="checkpoints/moe-20m-active/latest.pt")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--prompt", default="The history of artificial intelligence begins")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model = load_model(args.checkpoint, device)
    eos_id = token_id(tokenizer, EOS_TOKEN)
    ids = encode(tokenizer, args.prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_id,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    print(decode(tokenizer, y[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
