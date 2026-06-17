#!/usr/bin/env python3
"""Pretrain the 1k-context, 8k-tokenizer sparse MoE LM.

Default curriculum:
1. 500M tokens from HuggingFaceFW/fineweb
2. 500M tokens from omarkamali/wikipedia-monthly, latest English config

The script uses Hugging Face streaming datasets, so it does not download full corpora.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import torch
from torch.optim import AdamW
from tqdm import tqdm

from model import MoELMConfig, MoELanguageModel, parameter_report
from tokenizer_utils import EOS_TOKEN, load_tokenizer, token_id, train_byte_bpe_tokenizer


def human_int(value: int) -> str:
    return f"{value:,}"


def extract_text(example: Dict, field: Optional[str] = None) -> str:
    if field and field in example and example[field] is not None:
        return str(example[field])
    for key in ("text", "content", "document", "raw_content", "markdown"):
        if key in example and example[key] is not None:
            return str(example[key])
    prompt = example.get("prompt") or example.get("question") or example.get("instruction")
    answer = example.get("response") or example.get("answer") or example.get("completion") or example.get("output")
    if prompt is not None or answer is not None:
        return f"{prompt or ''}\n{answer or ''}".strip()
    parts: List[str] = []
    for value in example.values():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            parts.extend(str(x) for x in value if isinstance(x, (str, int, float)))
        elif isinstance(value, dict):
            parts.extend(str(x) for x in value.values() if isinstance(x, (str, int, float)))
    return "\n".join(parts)


def resolve_latest_english_config(dataset_name: str) -> str:
    from datasets import get_dataset_config_names

    configs = get_dataset_config_names(dataset_name)
    candidates = [
        c
        for c in configs
        if re.search(r"(^|[-_.])en($|[-_.])", c.lower()) or "english" in c.lower() or c.lower() == "en"
    ]
    if not candidates:
        raise RuntimeError(f"No English-looking config found for {dataset_name}; available configs include {configs[:20]}")

    def key(name: str):
        nums = [int(x) for x in re.findall(r"\d+", name)]
        return (nums, name)

    return sorted(candidates, key=key)[-1]


def resolve_latest_config(dataset_name: str) -> str:
    """Resolve the newest real dataset config, preferring Common Crawl dump names."""
    from datasets import get_dataset_config_names

    configs = get_dataset_config_names(dataset_name)
    cc_candidates = []
    for config in configs:
        match = re.fullmatch(r"CC-MAIN-(\d{4})-(\d+)", config)
        if match:
            cc_candidates.append((int(match.group(1)), int(match.group(2)), config))
    if cc_candidates:
        return max(cc_candidates)[2]

    candidates = [c for c in configs if c not in {"default"} and not c.startswith("sample-")]
    if not candidates:
        candidates = configs
    if not candidates:
        raise RuntimeError(f"No configs found for {dataset_name}")

    def key(name: str):
        nums = [int(x) for x in re.findall(r"\d+", name)]
        return (nums, name)

    return sorted(candidates, key=key)[-1]


def hf_repo_id_from_url_or_id(value: str) -> Tuple[str, Optional[str]]:
    """Return (repo_id, optional_filename) for an HF repo id or huggingface.co URL."""
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc == "huggingface.co":
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            raise ValueError(f"Could not parse Hugging Face repo from URL: {value}")
        repo_id = "/".join(parts[:2])
        filename = None
        if len(parts) >= 5 and parts[2] in {"blob", "resolve"}:
            filename = "/".join(parts[4:])
        return repo_id, filename
    return value, None


def looks_like_local_path(value: str) -> bool:
    expanded = Path(value).expanduser()
    return (
        expanded.exists()
        or value.startswith((".", "/", "~"))
        or value.endswith((".pt", ".pth", ".bin"))
    )


def resolve_continue_assets(args) -> Tuple[Path, Path]:
    """Resolve checkpoint/tokenizer paths for continued pretraining.

    --continue can point to a local checkpoint, a local directory, a Hugging Face repo id,
    or a huggingface.co URL. Hugging Face sources download final.pt and tokenizer.json by default.
    """
    source = args.continue_from
    if looks_like_local_path(source):
        path = Path(source).expanduser()
        if path.is_dir():
            ckpt_path = path / args.continue_checkpoint_file
            default_tok_path = path / args.continue_tokenizer_file
        else:
            ckpt_path = path
            default_tok_path = path.with_name(args.continue_tokenizer_file)
        tok_path = Path(args.continue_tokenizer).expanduser() if args.continue_tokenizer else default_tok_path
        if not tok_path.exists() and not args.continue_tokenizer:
            tok_path = Path(args.tokenizer_path).expanduser()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"continue checkpoint not found: {ckpt_path}")
        if not tok_path.exists():
            raise FileNotFoundError(
                f"continue tokenizer not found: {tok_path} (pass --continue-tokenizer or --tokenizer-path)"
            )
        return ckpt_path, tok_path

    from huggingface_hub import hf_hub_download

    repo_id, url_filename = hf_repo_id_from_url_or_id(source)
    checkpoint_file = url_filename or args.continue_checkpoint_file
    ckpt_path = Path(hf_hub_download(repo_id=repo_id, filename=checkpoint_file, revision=args.continue_revision))
    if args.continue_tokenizer and looks_like_local_path(args.continue_tokenizer):
        tok_path = Path(args.continue_tokenizer).expanduser()
        if not tok_path.exists():
            raise FileNotFoundError(f"continue tokenizer not found: {tok_path}")
    else:
        tokenizer_file = args.continue_tokenizer or args.continue_tokenizer_file
        tok_path = Path(hf_hub_download(repo_id=repo_id, filename=tokenizer_file, revision=args.continue_revision))
    return ckpt_path, tok_path


def load_streaming_dataset(dataset_name: str, config_name: Optional[str], split: str = "train"):
    from datasets import load_dataset

    if config_name in (None, "", "default"):
        return load_dataset(dataset_name, split=split, streaming=True)
    return load_dataset(dataset_name, config_name, split=split, streaming=True)



def tokenizer_training_texts(args) -> Iterable[str]:
    """Sample text from the first two corpora to fit the 8k BPE tokenizer."""
    seen = 0
    sources = [
        (args.fineweb_dataset, args.fineweb_config, args.fineweb_split, args.fineweb_text_field),
        (args.wiki_dataset, args.wiki_config_resolved, args.wiki_split, args.wiki_text_field),
    ]
    while seen < args.tokenizer_samples:
        for name, cfg, split, field in sources:
            ds = load_streaming_dataset(name, cfg, split)
            for ex in ds:
                text = extract_text(ex, field)
                if text:
                    yield text
                    seen += 1
                    if seen >= args.tokenizer_samples:
                        return


def token_block_iterator(
    dataset_iter: Iterable[Dict],
    tokenizer,
    block_size: int,
    text_field: Optional[str],
    max_source_tokens: Optional[int] = None,
    max_examples: Optional[int] = None,
) -> Iterator[List[int]]:
    """Yield block_size+1 token chunks for next-token prediction."""
    eos_id = token_id(tokenizer, EOS_TOKEN)
    buf: List[int] = []
    source_tokens = 0
    examples = 0
    need = block_size + 1
    for ex in dataset_iter:
        if max_examples is not None and examples >= max_examples:
            break
        text = extract_text(ex, text_field)
        examples += 1
        if not text:
            continue
        ids = tokenizer.encode(text).ids + [eos_id]
        if max_source_tokens is not None:
            remaining = max_source_tokens - source_tokens
            if remaining <= 0:
                break
            ids = ids[:remaining]
        source_tokens += len(ids)
        buf.extend(ids)
        while len(buf) >= need:
            yield buf[:need]
            del buf[:need]
        if max_source_tokens is not None and source_tokens >= max_source_tokens:
            break


def batch_iterator(blocks: Iterator[List[int]], batch_size: int) -> Iterator[torch.Tensor]:
    batch: List[List[int]] = []
    for block in blocks:
        batch.append(block)
        if len(batch) == batch_size:
            yield torch.tensor(batch, dtype=torch.long)
            batch = []


def cosine_lr(step: int, max_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def save_checkpoint(path: Path, model: MoELanguageModel, optimizer: AdamW, step: int, args, stage: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": model.config.to_dict(),
            "step": step,
            "stage": stage,
            "args": vars(args),
        },
        path,
    )


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    config = MoELMConfig.from_dict(ckpt["config"])
    model = MoELanguageModel(config).to(device)
    model.load_state_dict(ckpt["model"])
    return ckpt, model


def train_stage(
    stage_name: str,
    dataset_iter: Iterable[Dict],
    text_field: Optional[str],
    tokenizer,
    model: MoELanguageModel,
    optimizer: AdamW,
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: torch.device,
    args,
    global_step: int,
    max_source_tokens: Optional[int] = None,
    max_examples: Optional[int] = None,
) -> int:
    model.train()
    blocks = token_block_iterator(
        dataset_iter,
        tokenizer,
        args.seq_len,
        text_field,
        max_source_tokens=max_source_tokens,
        max_examples=max_examples,
    )
    batches = batch_iterator(blocks, args.batch_size)
    dtype_name = args.dtype
    if device.type == "mps" and dtype_name == "bf16":
        # MPS bf16 support is not universal; fp16 is the safer low-memory autocast mode.
        dtype_name = "fp16"
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    use_amp = args.dtype != "fp32" and device.type in {"cuda", "mps"}
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_lm = 0.0
    tokens_trained = 0
    pbar = tqdm(desc=stage_name, unit="step")

    for batch in batches:
        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)
        lr = cosine_lr(global_step, args.max_steps, args.learning_rate, args.warmup_steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            out = model(x, labels=y)
            loss = out["loss"] / args.grad_accum

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        running_loss += float(out["loss"].detach().cpu())
        running_lm += float(out["lm_loss"].detach().cpu())
        tokens_trained += y.numel()

        if (global_step + 1) % args.grad_accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        global_step += 1
        if global_step % args.log_every == 0:
            denom = max(1, args.log_every)
            pbar.set_postfix(
                loss=f"{running_loss / denom:.3f}",
                lm=f"{running_lm / denom:.3f}",
                lr=f"{lr:.2e}",
                tokens=human_int(tokens_trained),
            )
            running_loss = 0.0
            running_lm = 0.0
        pbar.update(1)

        if global_step % args.save_every == 0:
            save_checkpoint(Path(args.out_dir) / f"step_{global_step}.pt", model, optimizer, global_step, args, stage_name)
            save_checkpoint(Path(args.out_dir) / "latest.pt", model, optimizer, global_step, args, stage_name)
        if args.max_steps and global_step >= args.max_steps:
            break
        if args.max_steps_per_stage and pbar.n >= args.max_steps_per_stage:
            break
    pbar.close()
    save_checkpoint(Path(args.out_dir) / "latest.pt", model, optimizer, global_step, args, stage_name)
    return global_step


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="checkpoints/moe-20m-active")
    p.add_argument("--tokenizer-path", default="tokenizer/tokenizer.json")
    p.add_argument("--train-tokenizer", action="store_true", help="force retraining the 8k tokenizer")
    p.add_argument("--tokenizer-samples", type=int, default=200_000)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--block-size", type=int, default=1024, help="model max context length")
    p.add_argument("--seq-len", type=int, default=0, help="training sequence length; 0 uses --block-size")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation microsteps; 1 means off")
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=0, help="0 means no global cap")
    p.add_argument("--max-steps-per-stage", type=int, default=0, help="debug cap per dataset stage")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    default_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", default=default_device)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", default=None, help="resume an interrupted local run, including optimizer state")
    p.add_argument(
        "--continue",
        dest="continue_from",
        nargs="?",
        const="owenqwenllmwine/t-nano-16.6.26",
        default=None,
        help="continue pretraining from a checkpoint with a fresh optimizer; value may be a local path/dir, HF repo id, or huggingface.co URL",
    )
    p.add_argument("--continue-checkpoint-file", default="final.pt", help="checkpoint file to download/use when --continue points at a repo/dir")
    p.add_argument("--continue-tokenizer-file", default="tokenizer.json", help="tokenizer file to download/use when --continue points at a repo/dir")
    p.add_argument("--continue-tokenizer", default=None, help="explicit tokenizer path or HF filename for --continue")
    p.add_argument("--continue-revision", default=None, help="optional Hugging Face revision for --continue downloads")

    p.add_argument("--fineweb-dataset", default="HuggingFaceFW/fineweb")
    p.add_argument("--fineweb-config", default="sample-10BT")
    p.add_argument("--fineweb-split", default="train")
    p.add_argument("--fineweb-text-field", default="text")
    p.add_argument("--fineweb-tokens", type=int, default=500_000_000)

    p.add_argument("--wiki-dataset", default="omarkamali/wikipedia-monthly")
    p.add_argument("--wiki-config", default="latest_en", help="use latest_en to auto-pick latest English subset")
    p.add_argument("--wiki-split", default="train")
    p.add_argument("--wiki-text-field", default="text")
    p.add_argument("--wiki-tokens", type=int, default=500_000_000)

    p.add_argument("--continue-dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--continue-config", default="latest", help="use latest to auto-pick the newest dataset config")
    p.add_argument("--continue-split", default="train")
    p.add_argument("--continue-text-field", default="text")
    p.add_argument("--continue-tokens", type=int, default=5_000_000_000)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    args.seq_len = args.seq_len or args.block_size
    if args.seq_len > args.block_size:
        raise ValueError("--seq-len cannot exceed --block-size")

    if args.resume and args.continue_from:
        raise ValueError("Use either --resume (optimizer state) or --continue (fresh optimizer), not both")
    if args.continue_from and args.train_tokenizer:
        raise ValueError("--continue reuses the checkpoint tokenizer; do not pass --train-tokenizer")

    args.wiki_config_resolved = args.wiki_config
    if not args.continue_from or args.train_tokenizer:
        args.wiki_config_resolved = resolve_latest_english_config(args.wiki_dataset) if args.wiki_config == "latest_en" else args.wiki_config
        print(f"Wikipedia config: {args.wiki_config_resolved}")

    if args.continue_from:
        args.continue_config_resolved = resolve_latest_config(args.continue_dataset) if args.continue_config == "latest" else args.continue_config
        print(f"Continue dataset config: {args.continue_config_resolved}")
        ckpt_path, tok_path = resolve_continue_assets(args)
        print(f"Continuing from checkpoint: {ckpt_path}")
    else:
        args.continue_config_resolved = args.continue_config
        tok_path = Path(args.tokenizer_path)
        if args.train_tokenizer or not tok_path.exists():
            print(f"Training {args.vocab_size} vocab tokenizer -> {tok_path}")
            tok_path = train_byte_bpe_tokenizer(tokenizer_training_texts(args), tok_path.parent, args.vocab_size)

    tokenizer = load_tokenizer(tok_path)
    vocab_size = tokenizer.get_vocab_size()
    print(f"Loaded tokenizer: {tok_path} (vocab={vocab_size})")

    device = torch.device(args.device)
    if args.resume:
        ckpt, model = load_checkpoint(args.resume, device)
        global_step = int(ckpt.get("step", 0))
    elif args.continue_from:
        ckpt, model = load_checkpoint(str(ckpt_path), device)
        global_step = 0
    else:
        config = MoELMConfig(vocab_size=vocab_size, block_size=args.block_size)
        model = MoELanguageModel(config).to(device)
        global_step = 0

    if model.config.vocab_size != vocab_size:
        raise ValueError(f"Tokenizer vocab ({vocab_size}) does not match model vocab ({model.config.vocab_size})")
    if args.seq_len > model.config.block_size:
        raise ValueError(f"--seq-len ({args.seq_len}) cannot exceed checkpoint block_size ({model.config.block_size})")

    report = parameter_report(model)
    print(json.dumps(report, indent=2))
    with open(Path(args.out_dir) / "config.json", "w") as f:
        json.dump({"model": model.config.to_dict(), "parameter_report": report, "args": vars(args)}, f, indent=2)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16" and device.type == "cuda"))

    if args.continue_from:
        stages = [
            (
                f"continued-{args.continue_dataset}-{args.continue_config_resolved}",
                lambda: load_streaming_dataset(args.continue_dataset, args.continue_config_resolved, args.continue_split),
                args.continue_text_field,
                args.continue_tokens,
                None,
            )
        ]
    else:
        stages = [
            (
                "fineweb",
                lambda: load_streaming_dataset(args.fineweb_dataset, args.fineweb_config, args.fineweb_split),
                args.fineweb_text_field,
                args.fineweb_tokens,
                None,
            ),
            (
                "wikipedia-monthly-latest-en",
                lambda: load_streaming_dataset(args.wiki_dataset, args.wiki_config_resolved, args.wiki_split),
                args.wiki_text_field,
                args.wiki_tokens,
                None,
            ),
        ]

    started = time.time()
    for name, ds_factory, field, max_tokens, max_examples in stages:
        if args.max_steps and global_step >= args.max_steps:
            break
        print(f"\n=== Stage: {name} ===")
        global_step = train_stage(
            name,
            ds_factory(),
            field,
            tokenizer,
            model,
            optimizer,
            scaler,
            device,
            args,
            global_step,
            max_source_tokens=max_tokens,
            max_examples=max_examples,
        )

    save_checkpoint(Path(args.out_dir) / "final.pt", model, optimizer, global_step, args, "done")
    print(f"Done. steps={global_step}, elapsed={(time.time() - started) / 3600:.2f}h")


if __name__ == "__main__":
    main()
