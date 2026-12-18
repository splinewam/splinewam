"""Common wire protocol for distributed simulation evaluation."""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

# Env worker -> Master
W2M_READY = "ready"
W2M_EPISODE_READY = "episode_ready"
W2M_STEP_RESULT = "step_result"
W2M_EPISODE_DONE = "episode_done"
W2M_ERROR = "error"

# Master -> Env worker
M2W_ASSIGN = "assign"
M2W_STEP = "step"
M2W_SHUTDOWN = "shutdown"

# Model -> Master
P2M_GET_OBS = "get_obs"
P2M_PUT_ACTION = "put_action"

# Master -> Model
M2P_OBS = "obs"
M2P_NO_OBS = "no_obs"
M2P_ALL_DONE = "all_done"
M2P_ACK = "ack"

_NDARRAY_TAG = "__ndarray__"


def _encode_obj(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            _NDARRAY_TAG: True,
            "data": arr.tobytes(),
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
        }
    raise TypeError(f"Unsupported serialization type: {type(obj)}")


def _decode_obj(obj: dict) -> Any:
    if obj.get(_NDARRAY_TAG):
        return np.frombuffer(obj["data"], dtype=obj["dtype"]).reshape(obj["shape"])
    return obj


def pack(msg: dict) -> bytes:
    return msgpack.packb(msg, default=_encode_obj, use_bin_type=True)


def unpack(data: bytes) -> dict:
    return msgpack.unpackb(
        data, object_hook=_decode_obj, raw=False, strict_map_key=False
    )


__all__ = [
    "M2P_ACK",
    "M2P_ALL_DONE",
    "M2P_NO_OBS",
    "M2P_OBS",
    "M2W_ASSIGN",
    "M2W_SHUTDOWN",
    "M2W_STEP",
    "P2M_GET_OBS",
    "P2M_PUT_ACTION",
    "W2M_EPISODE_DONE",
    "W2M_EPISODE_READY",
    "W2M_ERROR",
    "W2M_READY",
    "W2M_STEP_RESULT",
    "pack",
    "unpack",
]
