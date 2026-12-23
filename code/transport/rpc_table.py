"""Shared /rpc allowlist, argument mapping and response decoders."""
from __future__ import annotations

import json
from functools import partial
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping

import transport.wire as store_wire
from session.workflow_types import (
    BlockReadiness,
    ClaimOutcome,
    FailedBlockWarning,
    HybridPoolFreezeResult,
    SessionSummary,
    ScanOutcome,
    SessionIdentity,
    WorkflowEvent,
)
from slide.qr import SlideQRResult


def _json_result(expected=None, cast=None):
    def decode(text):
        value = json.loads(text)
        if expected is not None and not isinstance(value, expected):
            raise TypeError(f"Expected {expected}, got {type(value).__name__}")
        return cast(value) if cast else value

    return decode


def _ignore_result(text):
    json.loads(text)  # Even void operations must acknowledge with valid JSON.


@dataclass(frozen=True)
class RpcOp:
    name: str
    params: tuple[str, ...] = ()
    uses_session: bool = True
    passes_request_id: bool = False
    proxy_request_id: bool = False
    encode_arg: Mapping[str, Callable[[Any], Any]] = field(default_factory=dict)
    decode_arg: Mapping[str, Callable[[Any], Any]] = field(default_factory=dict)
    defaults: Mapping[str, Any] = field(default_factory=dict)
    decode_result: Callable[[str], Any] = _ignore_result
    dispatch_override: Callable[[Any, int, list, "str | None"], object] | None = None
    proxy_override: bool = False
    bare_dict_tuple: bool = False
    # The store method opens a file named by its caller. Only this process may
    # call it; images from a Pi arrive as bytes on the upload routes.
    local_only: bool = False

    @property
    def required(self) -> int:
        return len(self.params) - len(self.defaults)

    @property
    def arity(self) -> tuple[int, int]:
        return (self.required, len(self.params))


def _summarize_dispatch(store: Any, n: int, args: list, request_id: "str | None") -> object:
    return store.summarize(store.resume_session(n))


RPC_TABLE: tuple[RpcOp, ...] = (
    RpcOp(
        "start_session",
        params=("started_at", "session_mode"),
        uses_session=False,
        passes_request_id=True,
        encode_arg={"started_at": store_wire.encode},
        decode_arg={"started_at": datetime.fromisoformat},
        defaults={"session_mode": "normal"},
        decode_result=partial(store_wire.loads_as, SessionIdentity),
    ),
    RpcOp(
        "resume_session",
        decode_result=partial(store_wire.loads_as, SessionIdentity),
        proxy_override=True,
    ),
    RpcOp(
        "scan_block",
        params=("block_id",),
        passes_request_id=True,
        proxy_request_id=True,
        decode_result=partial(store_wire.loads_as, ScanOutcome),
    ),
    RpcOp(
        "awaiting_capture_blocks",
        decode_result=partial(store_wire.loads_list, None),
    ),
    RpcOp(
        "unscan_block",
        params=("block_id",),
        passes_request_id=True,
        decode_result=_json_result(cast=bool),
    ),
    RpcOp(
        "add_capture_note",
        params=("capture_id", "note", "block_id"),
        passes_request_id=True,
        defaults={"block_id": None},
    ),
    RpcOp("begin_block_drain"),
    RpcOp("try_enter_slides", decode_result=_json_result(bool)),
    RpcOp(
        "freeze_hybrid_pool",
        params=("descriptor_names", "candidate_configuration"),
        passes_request_id=True,
        proxy_request_id=True,
        encode_arg={"descriptor_names": list},
        defaults={"candidate_configuration": None},
        decode_result=partial(store_wire.loads_as, HybridPoolFreezeResult),
    ),
    RpcOp("reconcile_session_metadata"),
    RpcOp("begin_finalization"),
    RpcOp("prepare_finalization", decode_result=_json_result(bool)),
    RpcOp("complete_finalization", decode_result=_json_result(bool)),
    RpcOp("wait_for_jobs", uses_session=False),
    RpcOp(
        "get_set",
        params=("block_id",),
        decode_result=_json_result(dict),
    ),
    RpcOp(
        "precheck_slide_scan",
        params=("block_id",),
        decode_result=_json_result(bool),
    ),
    RpcOp(
        "record_slide_capture",
        params=("source", "captured_at", "result", "duration_ms", "priority"),
        passes_request_id=True,
        decode_arg={
            "captured_at": datetime.fromisoformat,
            "result": lambda raw: store_wire.decode(SlideQRResult, raw),
        },
        defaults={"priority": None},
        proxy_override=True,
        local_only=True,
    ),
    RpcOp(
        "retry_hybrid_slide",
        params=("capture_id",),
        passes_request_id=True,
        proxy_request_id=True,
        decode_result=_json_result(bool),
    ),
    RpcOp(
        "recapture_hybrid_slide",
        params=("superseded_capture_id", "source", "captured_at", "result", "duration_ms"),
        passes_request_id=True,
        decode_arg={
            "captured_at": datetime.fromisoformat,
            "result": lambda raw: store_wire.decode(SlideQRResult, raw),
        },
        proxy_override=True,
        local_only=True,
    ),
    RpcOp(
        "resolve_claim",
        params=("block_id", "slide_capture_id", "slide_path"),
        passes_request_id=True,
        proxy_request_id=True,
        encode_arg={"slide_path": str},
        decode_result=partial(store_wire.loads_as, ClaimOutcome),
        local_only=True,
    ),
    RpcOp(
        "slide_captures",
        decode_result=_json_result(list, cast=tuple),
        bare_dict_tuple=True,
    ),
    RpcOp("slide_recovery_state", decode_result=_json_result(str)),
    RpcOp("skip_unreadable_slide", passes_request_id=True),
    RpcOp("mark_waiting_for_slide", passes_request_id=True),
    RpcOp(
        "active_warnings",
        decode_result=partial(store_wire.loads_list, FailedBlockWarning),
    ),
    RpcOp(
        "summarize",
        decode_result=partial(store_wire.loads_as, SessionSummary),
        dispatch_override=_summarize_dispatch,
        proxy_override=True,
    ),
    RpcOp(
        "dismiss_block",
        params=("block_id", "reason"),
        passes_request_id=True,
    ),
    RpcOp(
        "block_readiness",
        params=("block_id",),
        decode_result=partial(store_wire.loads_as, BlockReadiness),
    ),
    RpcOp("events", decode_result=partial(store_wire.loads_list, WorkflowEvent)),
    RpcOp(
        "record_event",
        params=("kind", "message"),
        passes_request_id=True,
        proxy_request_id=True,
    ),
    RpcOp(
        "record_finalization_error",
        params=("message", "reconcile"),
        defaults={"reconcile": True},
    ),
    RpcOp(
        "record_profile_capture",
        params=("capture_id", "fields"),
        passes_request_id=True,
        encode_arg={"fields": dict},
    ),
    RpcOp(
        "record_slide_benchmark",
        params=("capture_id", "fields"),
        encode_arg={"fields": dict},
    ),
    RpcOp("start_work_order", decode_result=_json_result(int, cast=int)),
    RpcOp(
        "finish_work_order",
        params=("start_job",),
        defaults={"start_job": True},
        passes_request_id=True,
        decode_result=_json_result(int, cast=int),
    ),
    RpcOp(
        "list_results_ready_work_orders",
        decode_result=_json_result(list, cast=tuple),
        bare_dict_tuple=True,
    ),
    RpcOp(
        "open_work_order_id",
        decode_result=_json_result((int, type(None)), lambda n: None if n is None else int(n)),
    ),
    RpcOp("has_work_orders", decode_result=_json_result(cast=bool)),
    RpcOp(
        "list_hybrid_results",
        decode_result=_json_result(list, cast=tuple),
        bare_dict_tuple=True,
    ),
    RpcOp(
        "list_retrieval_results",
        decode_result=_json_result(list, cast=tuple),
        bare_dict_tuple=True,
    ),
    RpcOp(
        "list_hybrid_profile_rows",
        decode_result=_json_result(list, cast=tuple),
        bare_dict_tuple=True,
    ),
)

RPC_TABLE_BY_NAME: dict[str, RpcOp] = {op.name: op for op in RPC_TABLE}

assert len(RPC_TABLE_BY_NAME) == len(RPC_TABLE), "duplicate RpcOp.name in RPC_TABLE"


# ---------------------------------------------------------------------------
# server side: derive _RPC_METHODS / _RPC_ARITY / _BARE_DICT_TUPLE_METHODS
# ---------------------------------------------------------------------------


def _build_dispatch(op: RpcOp) -> Callable[[Any, int, list, "str | None"], object]:
    if op.dispatch_override is not None:
        return op.dispatch_override

    def _dispatch(store: Any, n: int, args: list, request_id: "str | None") -> object:
        kwargs: dict[str, Any] = {}
        for index, name in enumerate(op.params):
            if index < len(args):
                raw = args[index]
                decoder = op.decode_arg.get(name)
                kwargs[name] = decoder(raw) if decoder is not None else raw
            else:
                kwargs[name] = op.defaults[name]
        if op.passes_request_id:
            kwargs["request_id"] = request_id
        call_args = (n,) if op.uses_session else ()
        return getattr(store, op.name)(*call_args, **kwargs)

    return _dispatch


RPC_METHODS: dict[str, Callable[[Any, int, list, "str | None"], object]] = {
    op.name: _build_dispatch(op) for op in RPC_TABLE if not op.local_only
}

RPC_ARITY: dict[str, tuple[int, int]] = {op.name: op.arity for op in RPC_TABLE}

BARE_DICT_TUPLE_METHODS: frozenset[str] = frozenset(
    op.name for op in RPC_TABLE if op.bare_dict_tuple
)


PROXY_OPS: dict[str, RpcOp] = {
    op.name: op for op in RPC_TABLE if not op.proxy_override
}


def invoke_proxy(
    store: Any,
    op: RpcOp,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    request_id: "str | None",
) -> object:
    if op.uses_session:
        if not args:
            raise TypeError(f"{op.name}() missing required argument: 'session_number'")
        session_number, *positional = args
    else:
        session_number, positional = store._PLACEHOLDER_SESSION, list(args)

    if len(positional) > len(op.params):
        raise TypeError(
            f"{op.name}() takes at most {len(op.params)} positional "
            f"argument(s) after session_number; received {len(positional)}"
        )

    values: dict[str, object] = dict(zip(op.params, positional))
    for key, value in kwargs.items():
        if key not in op.params:
            raise TypeError(f"{op.name}() got an unexpected keyword argument {key!r}")
        if key in values:
            raise TypeError(f"{op.name}() got multiple values for argument {key!r}")
        values[key] = value

    wire_args = []
    for name in op.params:
        if name in values:
            raw = values[name]
        elif name in op.defaults:
            raw = op.defaults[name]
        else:
            raise TypeError(f"{op.name}() missing required argument: {name!r}")
        encoder = op.encode_arg.get(name)
        wire_args.append(encoder(raw) if encoder is not None else raw)

    rpc_kwargs = {"request_id": request_id} if op.proxy_request_id else {}
    return store._rpc(session_number, op.name, wire_args, **rpc_kwargs)
