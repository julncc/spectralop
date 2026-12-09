"""Shared numerical validation and strict JSON file operations."""

import json
import math
from numbers import Real
from pathlib import Path


def _check_integer(value, name, minimum=1):
    """Require an explicit Python integer count without coercing booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_resolution(size, reference_size):
    """Accept the reference grid or a finer even grid for two validated pairs."""
    if tuple(size) == tuple(reference_size):
        return
    if any(actual < reference for actual, reference in zip(size, reference_size)):
        raise ValueError(f"spatial size must not be coarser than reference size {reference_size}")
    if any(length % 2 for length in (*size, *reference_size)):
        raise ValueError("resolution transfer requires even reference and runtime spatial sizes")


def _finite_number(value, name, *, positive):
    """Return a finite float with an explicit positive or nonnegative bound."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (positive and value == 0):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be {bound}")
    return value


def _json_object(pairs):
    """Reject repeated keys rather than silently retaining the final value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"JSON numbers must be finite, got {value}")


def read_json(path):
    """Read JSON with unique object keys and finite numbers."""
    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(
            stream, object_pairs_hook=_json_object, parse_constant=_reject_constant
        )
    # Exponent overflow, such as 1e999, bypasses parse_constant.
    json.dumps(result, allow_nan=False)
    return result


def write_json(path, value):
    """Write finite JSON to a new file without replacing an existing artifact."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
