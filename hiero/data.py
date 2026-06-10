from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import Dataset


@dataclass
class SVLExample:
    source_file: str
    domain: str
    seed: str
    positive: str
    negative: str
    continuation: str


def load_svl_examples(pattern: str, keep_only: bool = True) -> list[SVLExample]:
    examples: list[SVLExample] = []
    for path_str in sorted(glob.glob(pattern)):
        path = Path(path_str)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        domain = str(payload.get("domain", "unknown"))
        rows = payload.get("results", [])
        if not isinstance(rows, list):
            continue

        for row in rows:
            if keep_only and not row.get("qc", {}).get("keep", False):
                continue
            fields = ["seed", "positive", "negative", "continuation"]
            if not all(isinstance(row.get(field), str) and row[field].strip() for field in fields):
                continue
            examples.append(
                SVLExample(
                    source_file=str(path),
                    domain=domain,
                    seed=row["seed"].strip(),
                    positive=row["positive"].strip(),
                    negative=row["negative"].strip(),
                    continuation=row["continuation"].strip(),
                )
            )
    return examples


class TiktokenTokenizer:
    def __init__(self, name: str = "gpt2") -> None:
        import tiktoken

        self.enc = tiktoken.get_encoding(name)
        self.vocab_size = self.enc.n_vocab
        self.bos_id = self.enc.eot_token
        self.eos_id = self.enc.eot_token
        self.pad_id = self.enc.eot_token

    def encode(self, text: str, max_len: int, add_eos: bool = False) -> list[int]:
        ids = self.enc.encode(text)
        if add_eos:
            ids = ids + [self.eos_id]
        return ids[:max_len]

    def decode(self, ids: Iterable[int]) -> str:
        return self.enc.decode(list(ids))


def pad_ids(ids: list[int], length: int, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    trimmed = ids[:length]
    mask = [1] * len(trimmed)
    if len(trimmed) < length:
        trimmed = trimmed + [pad_id] * (length - len(trimmed))
        mask = mask + [0] * (length - len(mask))
    return torch.tensor(trimmed, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


class SVLDataset(Dataset):
    def __init__(
        self,
        examples: list[SVLExample],
        tokenizer: TiktokenTokenizer,
        max_prompt_len: int,
        max_target_len: int,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_prompt_len = max_prompt_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        ex = self.examples[idx]
        tok = self.tokenizer

        seed_ids = tok.encode(ex.seed, self.max_prompt_len, add_eos=True)
        pos_ids = tok.encode(ex.positive, self.max_prompt_len, add_eos=True)
        neg_ids = tok.encode(ex.negative, self.max_prompt_len, add_eos=True)
        cont_ids = tok.encode(ex.continuation, self.max_target_len, add_eos=True)

        seed, seed_mask = pad_ids(seed_ids, self.max_prompt_len, tok.pad_id)
        pos, pos_mask = pad_ids(pos_ids, self.max_prompt_len, tok.pad_id)
        neg, neg_mask = pad_ids(neg_ids, self.max_prompt_len, tok.pad_id)
        target, target_mask = pad_ids(cont_ids, self.max_target_len, tok.pad_id)

        prev_ids = [tok.bos_id] + cont_ids[:-1]
        prev, prev_mask = pad_ids(prev_ids, self.max_target_len, tok.pad_id)

        return {
            "seed_ids": seed,
            "seed_mask": seed_mask,
            "pos_ids": pos,
            "pos_mask": pos_mask,
            "neg_ids": neg,
            "neg_mask": neg_mask,
            "prev_ids": prev,
            "prev_mask": prev_mask,
            "target_ids": target,
            "target_mask": target_mask,
            "domain": ex.domain,
            "source_file": ex.source_file,
        }
