from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"


def train_byte_bpe_tokenizer(texts: Iterable[str], out_dir: str | Path, vocab_size: int = 8000) -> Path:
    """Train and save an 8k byte-level BPE tokenizer from a text iterator."""
    from tokenizers import ByteLevelBPETokenizer

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        texts,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    path = out / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def load_tokenizer(path: str | Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def token_id(tokenizer, token: str) -> int:
    idx = tokenizer.token_to_id(token)
    if idx is None:
        raise KeyError(f"token {token!r} is not in tokenizer")
    return int(idx)


def encode(tokenizer, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
    ids: List[int] = []
    if add_bos:
        ids.append(token_id(tokenizer, BOS_TOKEN))
    ids.extend(tokenizer.encode(text).ids)
    if add_eos:
        ids.append(token_id(tokenizer, EOS_TOKEN))
    return ids


def decode(tokenizer, ids: List[int] | tuple[int, ...], skip_special_tokens: bool = True) -> str:
    return tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)
