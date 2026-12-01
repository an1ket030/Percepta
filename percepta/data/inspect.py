"""Conservative annotation inspection; reports observed taxonomy without mapping it."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InspectionReport:
    root: Path
    files_seen: int
    files_parsed: int
    formats: tuple[str, ...]
    class_counts: dict[str, int]
    errors: tuple[str, ...]
    examples: tuple[str, ...]

    def format(self) -> str:
        lines = [f"Path: {self.root}", f"Annotation files found: {self.files_seen}",
                 f"JSON files parsed: {self.files_parsed}",
                 f"Observed structures: {', '.join(self.formats) or 'none'}",
                 "Observed class/category names (not a mapping):"]
        lines.extend(f"  {name}: {count}" for name, count in sorted(self.class_counts.items()))
        if not self.class_counts:
            lines.append("  none recognized; inspect the examples and schema manually")
        lines.append("Sample keys/lines:")
        lines.extend(f"  {example}" for example in self.examples[:12])
        if self.errors:
            lines.append(f"Parse errors ({len(self.errors)}):")
            lines.extend(f"  {error}" for error in self.errors[:12])
        return "\n".join(lines)


def _walk(value: Any, counts: Counter[str], formats: set[str], examples: list[str], *, in_categories: bool = False) -> None:
    if isinstance(value, dict):
        if "categories" in value and "annotations" in value:
            formats.add("COCO-like JSON")
            cats = value.get("categories")
            if isinstance(cats, list):
                for item in cats:
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        counts[item["name"]] += 0
        for key, child in value.items():
            if key in {"category", "category_name", "class", "class_name", "label"} and isinstance(child, str):
                counts[child] += 1
            if key in {"labels", "objects", "frames"} and isinstance(child, list):
                formats.add(f"list under '{key}'")
            if len(examples) < 12 and key in {"categories", "annotations", "labels", "objects", "frames"}:
                examples.append(f"key '{key}': {type(child).__name__}" + (f", count={len(child)}" if isinstance(child, list) else ""))
            _walk(child, counts, formats, examples, in_categories=(key == "categories"))
    elif isinstance(value, list):
        for child in value:
            if in_categories and isinstance(child, dict) and isinstance(child.get("name"), str):
                # In COCO-like files, category names are taxonomy entries, not per-image names.
                counts[child["name"]] += 0
            _walk(child, counts, formats, examples, in_categories=in_categories)


def inspect_annotations(path: Path) -> InspectionReport:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    files = [path] if path.is_file() else sorted(path.rglob("*.json"))
    counts: Counter[str] = Counter()
    formats: set[str] = set()
    examples: list[str] = []
    errors: list[str] = []
    parsed = 0
    for file in files:
        if file.suffix.lower() != ".json":
            continue
        try:
            with file.open("r", encoding="utf-8-sig") as stream:
                payload = json.load(stream)
            parsed += 1
            if isinstance(payload, list):
                formats.add("top-level JSON list (inspect fields)")
            elif isinstance(payload, dict):
                formats.add("top-level JSON object")
            _walk(payload, counts, formats, examples)
            if isinstance(payload, dict) and isinstance(payload.get("categories"), list) and isinstance(payload.get("annotations"), list):
                category_names = {
                    str(category.get("id")): category["name"]
                    for category in payload["categories"]
                    if isinstance(category, dict) and "id" in category and isinstance(category.get("name"), str)
                }
                for annotation in payload["annotations"]:
                    if isinstance(annotation, dict) and "category_id" in annotation:
                        name = category_names.get(str(annotation["category_id"]))
                        if name is not None:
                            counts[name] += 1
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            errors.append(f"{file}: {exc}")
    return InspectionReport(path, len(files), parsed, tuple(sorted(formats)), dict(counts), tuple(errors), tuple(examples))
