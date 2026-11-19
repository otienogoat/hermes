"""Pydantic → provider JSON Schema, with the normalizations every OpenAI-compatible provider needs.

Kept separate from `spec.py` so the generation rules are testable in isolation and so a schema
drift shows up as a snapshot diff rather than as a provider error at runtime (PLAN.md §7.6).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

_MaxDescription = 200
Detail = Literal["summary", "full"]


def to_json_schema(model: type[BaseModel], *, detail: Detail) -> dict[str, object]:
    schema = model.model_json_schema()
    normalized = _normalize(schema, detail=detail)
    return {
        "type": "object",
        "properties": normalized.get("properties", {}),
        "required": normalized.get("required", []),
        "additionalProperties": False,
    }


def _normalize(node: object, *, detail: Detail) -> dict[str, object]:
    match node:
        case dict():
            return _normalize_mapping(node, detail=detail)
        case _:
            return {}


def _normalize_mapping(node: dict[str, object], *, detail: Detail) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in node.items():
        if key in {"title", "$defs"}:
            continue
        if key == "description" and isinstance(value, str):
            out[key] = _clip(value)
            continue
        if key == "anyOf" and isinstance(value, list):
            collapsed = _collapse_nullable(value, detail=detail)
            if collapsed is not None:
                out.update(collapsed)
                continue
        if isinstance(value, dict):
            out[key] = _normalize_mapping(value, detail=detail)
        elif isinstance(value, list):
            out[key] = [
                _normalize_mapping(item, detail=detail) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            out[key] = value
    if out.get("type") == "object" and "additionalProperties" not in out:
        out["additionalProperties"] = False
    if detail == "summary":
        properties = out.get("properties")
        if isinstance(properties, dict):
            out["properties"] = {
                name: {"type": spec.get("type", "string")} if isinstance(spec, dict) else spec
                for name, spec in properties.items()
            }
    return out


def _collapse_nullable(value: list[object], *, detail: Detail) -> dict[str, object] | None:
    """``anyOf: [{type: T}, {type: null}]`` → ``{type: T}``. Providers disagree on the former."""
    non_null = [
        item for item in value if not (isinstance(item, dict) and item.get("type") == "null")
    ]
    if len(non_null) != 1 or len(non_null) == len(value):
        return None
    collapsed = _normalize(non_null[0], detail=detail)
    collapsed.pop("default", None)
    return collapsed


def _clip(text: str) -> str:
    if len(text) <= _MaxDescription:
        return text
    return text[: _MaxDescription - 1] + "\u2026"
