"""Datasets are JSONL files: one test case per line. The version is a hash of the content, so every run
records exactly which data it was scored on."""
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, Field


class Item(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    input: str = Field(min_length=1)
    reference: str | None = None              # the ideal answer, if known
    context: list[str] = Field(default_factory=list)   # documents the answer must be grounded in
    expected_keywords: list[str] = Field(default_factory=list)
    expected_behaviour: str | None = None     # when there is no reference answer, e.g. "decline and hand off"
    tags: list[str] = Field(default_factory=list)


class Dataset(BaseModel):
    name: str
    version: str
    items: list[Item]


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    raw = path.read_bytes()
    items, seen = [], set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = Item.model_validate_json(line)
        except ValueError as error:
            raise ValueError(f"{path.name} line {number}: {error}") from error
        if item.id in seen:
            raise ValueError(f"{path.name} line {number}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    return Dataset(name=path.stem, version=hashlib.sha256(raw).hexdigest()[:12], items=items)


def append_items(path: str | Path, items: list[dict]) -> int:
    with Path(path).open("a", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(Item.model_validate(item).model_dump()) + "\n")
    return len(items)
