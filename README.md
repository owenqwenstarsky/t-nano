# t-nano

A PyTorch sparse Mixture-of-Experts language model configured for:

- 8k byte-level BPE tokenizer
- 1k context length
- batch size 4 by default
- gradient accumulation support (`--grad-accum`, default `1` / off)
- 20 experts, ~5.0M params per expert, top-4 routing (~20M active expert params/token), ~100M total expert params

## Install

```bash
pip install -r requirements.txt
```

## Pretrain

```bash
python train.py
```

The default curriculum streams:

1. `HuggingFaceFW/fineweb` (`sample-10BT`) for 500M tokens
2. `omarkamali/wikipedia-monthly` latest English subset for 500M tokens

Useful debug run:

```bash
python train.py --tokenizer-samples 1000 --max-steps-per-stage 5 --block-size 512
```

## Continue pretraining

Continue from the published `final.pt` checkpoint with the matching Hub tokenizer, using a fresh optimizer schedule. By default this streams `HuggingFaceFW/fineweb-edu` from the latest Common Crawl subset for 5B source tokens:

```bash
python train.py --continue
```

You can also continue from another Hugging Face repo/URL or a local checkpoint:

```bash
python train.py --continue owenqwenllmwine/t-nano-16.6.26
python train.py --continue https://huggingface.co/owenqwenllmwine/t-nano-16.6.26
python train.py --continue checkpoints/moe-20m-active/final.pt --continue-tokenizer tokenizer/tokenizer.json
```

## Generate

```bash
python generate.py --checkpoint checkpoints/moe-20m-active/latest.pt --prompt "The future of small language models is"
```

## Chat fine-tune

Example chat-completions JSONL is in `data/chat/example.jsonl`. The trainer accepts either OpenAI-style `messages` rows or simple `prompt`/`completion` rows; the example file includes both forms.

```bash
python chat/train_chat.py \
  --base-checkpoint checkpoints/moe-20m-active/latest.pt \
  --data data/chat/example.jsonl
```

## Chat generate

```bash
python chat/generate_chat.py \
  --checkpoint checkpoints/chat/latest.pt \
  --prompt "Give me three facts about the Moon."
```
