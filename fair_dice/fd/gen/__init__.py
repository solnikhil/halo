"""Seeded, byte-stable item generator. ``python -m fd.gen --split {train,dev,eval,fresh,canonical} --seed S --n N --out f``."""

from .core import EVAL_ONLY_FAMILIES, HELD_FAMILIES, SPLIT_FAMILIES, TRAIN_FAMILIES, dumps, generate, write_jsonl

__all__ = ["generate", "dumps", "write_jsonl", "TRAIN_FAMILIES", "EVAL_ONLY_FAMILIES", "HELD_FAMILIES", "SPLIT_FAMILIES"]
