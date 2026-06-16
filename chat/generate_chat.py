#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import MoELMConfig, MoELanguageModel  # noqa: E402
from tokenizer_utils import EOS_TOKEN, decode, load_tokenizer, token_id  # noqa: E402


def format_prompt(system: str | None, user: str) -> str:
    parts = []
    if system:
        parts.append(f"<|system|>\n{system}\n")
    parts.append(f"<|user|>\n{user}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate a chat completion from a chat-fine-tuned checkpoint")
    p.add_argument("--checkpoint", default="checkpoints/chat/latest.pt")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--system", default="You are a concise, helpful assistant.")
    p.add_argument("--prompt", default="Give me three facts about the Moon.")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = MoELanguageModel(MoELMConfig.from_dict(ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt = format_prompt(args.system, args.prompt)
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = token_id(tokenizer, EOS_TOKEN)
    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_id,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    full = decode(tokenizer, y[0].tolist(), skip_special_tokens=False)
    completion = full.split("<|assistant|>\n")[-1].split(EOS_TOKEN)[0]
    print(completion.strip())


if __name__ == "__main__":
    main()
