#!/usr/bin/env python3
"""Fine-tune the MoE LM on OpenAI-style chat-completions JSONL data.

Each JSONL row should be either:
{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}
or a simple {"prompt": "...", "completion": "..."} pair.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import torch
from torch.optim import AdamW
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import MoELMConfig, MoELanguageModel  # noqa: E402
from tokenizer_utils import BOS_TOKEN, EOS_TOKEN, load_tokenizer, token_id  # noqa: E402


def normalize_messages(row: Dict) -> List[Dict[str, str]]:
    if "messages" in row:
        return [{"role": m["role"], "content": m.get("content", "")} for m in row["messages"]]
    if "prompt" in row and ("completion" in row or "response" in row):
        return [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row.get("completion", row.get("response", ""))},
        ]
    raise ValueError("row must contain messages or prompt/completion")


def encode_chat(tokenizer, messages: List[Dict[str, str]], assistant_only: bool) -> Tuple[List[int], List[int]]:
    bos = token_id(tokenizer, BOS_TOKEN)
    eos = token_id(tokenizer, EOS_TOKEN)
    ids: List[int] = [bos]
    mask: List[int] = [0]
    for msg in messages:
        role = msg["role"]
        header = f"<|{role}|>\n"
        header_ids = tokenizer.encode(header).ids
        content_ids = tokenizer.encode(msg.get("content", "")).ids
        end_ids = tokenizer.encode("\n").ids
        segment = header_ids + content_ids + end_ids
        ids.extend(segment)
        if assistant_only:
            if role == "assistant":
                mask.extend([0] * len(header_ids) + ([1] * len(content_ids)) + [1] * len(end_ids))
            else:
                mask.extend([0] * len(segment))
        else:
            mask.extend([1] * len(segment))
        if role == "assistant":
            ids.append(eos)
            mask.append(1 if assistant_only else 1)
    return ids, mask


def examples(path: Path, tokenizer, max_length: int, assistant_only: bool) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    need = max_length + 1
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids, mask = encode_chat(tokenizer, normalize_messages(row), assistant_only)
            if len(ids) < 2:
                continue
            # Truncate examples longer than the selected context from the left.
            ids = ids[-need:]
            mask = mask[-need:]
            x = torch.tensor(ids[:-1], dtype=torch.long)
            y = torch.tensor(ids[1:], dtype=torch.long)
            loss_mask = torch.tensor(mask[1:], dtype=torch.float32)
            yield x, y, loss_mask


def make_batch(batch_x: List[torch.Tensor], batch_y: List[torch.Tensor], batch_m: List[torch.Tensor], pad_id: int):
    max_len = max(x.numel() for x in batch_x)
    xb = torch.full((len(batch_x), max_len), pad_id, dtype=torch.long)
    yb = torch.full((len(batch_y), max_len), -100, dtype=torch.long)
    mb = torch.zeros((len(batch_m), max_len), dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(batch_x, batch_y, batch_m)):
        xb[i, : x.numel()] = x
        yb[i, : y.numel()] = y
        mb[i, : m.numel()] = m
    return xb, yb, mb


def save(path: Path, model: MoELanguageModel, optimizer: AdamW, step: int, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": model.config.to_dict(),
            "step": step,
            "args": vars(args),
        },
        path,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/chat/example.jsonl")
    p.add_argument("--base-checkpoint", default="checkpoints/moe-20m-active/latest.pt")
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--out-dir", default="checkpoints/chat")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--assistant-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-length", type=int, default=0, help="chat fine-tune context; 0 uses the model's full context")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    ckpt = torch.load(args.base_checkpoint, map_location=device)
    model = MoELanguageModel(MoELMConfig.from_dict(ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    pad_id = token_id(tokenizer, "<|pad|>")
    max_length = args.max_length or model.config.block_size
    max_length = min(max_length, model.config.block_size)

    def run_batch(batch_x: List[torch.Tensor], batch_y: List[torch.Tensor], batch_m: List[torch.Tensor], pbar) -> int:
        xb, yb, mb = make_batch(batch_x, batch_y, batch_m, pad_id)
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
        out = model(xb, labels=yb, loss_mask=mb)
        (out["loss"] / args.grad_accum).backward()
        pbar.set_postfix(loss=f"{float(out['loss'].detach().cpu()):.3f}")
        return 1

    step = 0
    model.train()
    for epoch in range(args.epochs):
        batch_x: List[torch.Tensor] = []
        batch_y: List[torch.Tensor] = []
        batch_m: List[torch.Tensor] = []
        pbar = tqdm(examples(Path(args.data), tokenizer, max_length, args.assistant_only), desc=f"epoch {epoch+1}")
        for x, y, m in pbar:
            batch_x.append(x)
            batch_y.append(y)
            batch_m.append(m)
            if len(batch_x) < args.batch_size:
                continue
            step += run_batch(batch_x, batch_y, batch_m, pbar)
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            batch_x, batch_y, batch_m = [], [], []
        if batch_x:
            step += run_batch(batch_x, batch_y, batch_m, pbar)
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        if step and step % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        save(Path(args.out_dir) / "latest.pt", model, optimizer, step, args)
    save(Path(args.out_dir) / "final.pt", model, optimizer, step, args)


if __name__ == "__main__":
    main()
