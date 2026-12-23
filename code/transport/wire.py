"""JSON wire format for registered dataclasses, UTC timestamps and opaque paths."""
from __future__ import annotations

import dataclasses
import json
import types
from functools import cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

_UnionType = getattr(types, "UnionType", None)

# Populated by each owning module via `register(cls)` at import time.
WIRE_TYPES: dict[str, type] = {}


def register(cls: type) -> type:
    """Register a dataclass under its own name for envelope dispatch."""
    WIRE_TYPES[cls.__name__] = cls
    return cls


def _is_union(origin: object) -> bool:
    return origin is Union or (_UnionType is not None and origin is _UnionType)


def encode(value: Any) -> Any:
    """Turn a dataclass instance (recursively) into JSON-native data."""
    if type(value).__module__ == "numpy":
        raise TypeError("refusing to serialize array over the wire")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: encode(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("datetime must be timezone-aware")
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot encode value of type {type(value)!r}")


def _decode_field(hint: Any, raw: Any) -> Any:
    origin = get_origin(hint)

    if _is_union(origin):
        branches = [arg for arg in get_args(hint) if arg is not type(None)]
        if raw is None:
            return None
        if len(branches) == 1:
            return _decode_field(branches[0], raw)
        return raw

    if hint is datetime:
        return datetime.fromisoformat(raw)

    if hint is Path:
        return Path(raw)

    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return decode(hint, raw)

    if origin is tuple:
        args = get_args(hint)
        if not args:
            return tuple(raw)
        sub = args[0]
        return tuple(_decode_field(sub, item) for item in raw)

    if origin is list:
        args = get_args(hint)
        if not args:
            return list(raw)
        sub = args[0]
        return [_decode_field(sub, item) for item in raw]

    return raw


@cache
def _wire_fields(cls: type):
    # Resolve postponed annotations once per class, including nested event rows.
    hints = get_type_hints(cls)
    return tuple((field.name, hints[field.name]) for field in dataclasses.fields(cls))


def decode(cls: type, data: dict) -> Any:
    """Ignore unknown fields and let omitted fields use dataclass defaults."""
    kwargs = {
        name: _decode_field(hint, data[name])
        for name, hint in _wire_fields(cls) if name in data
    }
    return cls(**kwargs)


def dumps(obj: Any) -> str:
    """Serialize a registered dataclass instance with a self-describing envelope."""
    return json.dumps({"type": type(obj).__name__, "data": encode(obj)})


def loads(text: str) -> Any:
    """Deserialize a `dumps` envelope, dispatching on the registered type name."""
    envelope = json.loads(text)
    name = envelope["type"]
    cls = WIRE_TYPES.get(name)
    if cls is None:
        raise ValueError(f"unknown wire type: {name}")
    return decode(cls, envelope["data"])


def loads_as(cls: type, text: str) -> Any:
    """Deserialize into a known ``cls``, accepting either an envelope or bare data."""
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "type" in parsed and "data" in parsed:
        if parsed["type"] != cls.__name__:
            raise ValueError(f"expected {cls.__name__} response")
        data = parsed["data"]
    else:
        data = parsed
    return decode(cls, data)


def dumps_list(items: Any) -> str:
    """Serialize a homogeneous sequence of dataclass instances (or empty)."""
    items = list(items)
    item_type = type(items[0]).__name__ if items else None
    return json.dumps({
        "type": "list",
        "item": item_type,
        "data": [encode(item) for item in items],
    })


def loads_list(cls: type | None, text: str) -> tuple:
    """Deserialize a `dumps_list` envelope back into a tuple of ``cls`` instances."""
    envelope = json.loads(text)
    data = envelope["data"]
    if cls is None:
        return tuple(data)
    return tuple(decode(cls, item) for item in data)
