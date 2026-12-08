"""Slice whole-trajectory fold roles into supervised next-frame samples.

An input history of H frames produces T-H samples from a T-frame trajectory.
Sample s reads frames s through s+H-1 and predicts frame s+H. Inputs pack time
into channels in oldest-first order; within each time, channel order is retained.
Every input has shape (H*C, X, Y) and every target has shape (C, X, Y).

Saved record and scientific-group membership is checked before reading fields.
Windows never cross record boundaries. Training and validation are selected by
default; test fields are read only when that role is explicitly requested.
All selected fields must share channels, units, spatial coordinates and a uniform
positive time step. Time-step comparisons use relative tolerance 1e-10 and zero
absolute tolerance to allow float64 coordinate-rounding error without accepting
different physical prediction intervals. Absolute time origins and trajectory
lengths may differ; time is not supplied as a model feature.

Each selected trajectory is copied once to finite float32 storage. Overlapping
windows are indexed, not materialized together. Reading a sample returns fresh
writable tensors, without normalization, random sampling or data generation.
Declared identities establish separation; undeclared scientific relatives cannot
be discovered from array values.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from datum import FoldMembership, RecordRef
from ..utils import _check_integer

__all__ = ["trajectory_pairs"]


@dataclass(frozen=True)
class _Trajectory:
    record_id: str
    group_id: str
    values: np.ndarray
    times: np.ndarray


class _TrajectoryPairs(Dataset):
    """Index one role's trajectories without storing overlapping window copies."""

    def __init__(self, trajectories, history, role):
        self.role = role
        self.history = history
        self._trajectories = tuple(trajectories)
        self._indices = tuple(
            (record_index, start)
            for record_index, trajectory in enumerate(self._trajectories)
            for start in range(len(trajectory.values) - history)
        )

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        record_index, start = self._indices[index]
        values = self._trajectories[record_index].values
        stop = start + self.history
        inputs = values[start:stop].copy().reshape(-1, *values.shape[2:])
        target = values[stop].copy()
        return torch.from_numpy(inputs), torch.from_numpy(target)

    def sample_info(self, index):
        """Return fresh frame indices, physical times and declared lineage."""
        record_index, start = self._indices[index]
        trajectory = self._trajectories[record_index]
        stop = start + self.history
        return {
            "record_id": trajectory.record_id,
            "group_id": trajectory.group_id,
            "input_frames": list(range(start, stop)),
            "target_frame": stop,
            "input_times": trajectory.times[start:stop].tolist(),
            "target_time": float(trajectory.times[stop]),
        }


def _requested_roles(roles):
    """Require a nonempty sequence of distinct saved-role names."""
    if isinstance(roles, str):
        raise TypeError("roles must be an iterable of role names, not a string")
    roles = tuple(roles)
    if not roles:
        raise ValueError("roles must not be empty")
    if any(not isinstance(role, str) or role not in ("train", "val", "test") for role in roles):
        raise ValueError("roles must contain only train, val or test")
    if len(set(roles)) != len(roles):
        raise ValueError("roles must not contain duplicates")
    return roles


def _record_catalog(records):
    """Index declared identities without touching any scientific field."""
    catalog = {}
    for record in records:
        reference = RecordRef(record.record_id, record.group_id)
        if reference.record_id in catalog:
            raise ValueError(f"duplicate record ID {reference.record_id!r} in records")
        catalog[reference.record_id] = record
    return catalog


def _checked_fold(fold, catalog):
    """Check disjoint saved roles and their exact catalog group identities."""
    if not isinstance(fold, FoldMembership):
        raise TypeError("fold must be a FoldMembership")
    fold = FoldMembership(fold.index, fold.train, fold.val, fold.test)
    for role in ("train", "val", "test"):
        for reference in getattr(fold, role):
            if reference.record_id not in catalog:
                raise ValueError(f"{role} record {reference.record_id!r} is missing from records")
            record = catalog[reference.record_id]
            if reference.group_id != record.group_id:
                raise ValueError(f"{role} record {reference.record_id!r} has a different group_id")
    return fold


def _trajectory_field(record, name, history):
    """Require the declared TCXY field and enough frames for a next-frame pair."""
    if name not in record.fields:
        raise ValueError(f"record {record.record_id!r} has no field {name!r}")
    field = record.fields[name]
    if (
        field.axes != ("time", "channel", "x", "y")
        or field.evolution_axis != "time"
        or field.channel_axis != "channel"
    ):
        raise ValueError(f"record {record.record_id!r} must declare a time/channel/x/y trajectory")
    if field.values.shape[0] <= history:
        raise ValueError(f"record {record.record_id!r} needs more than {history} frames")
    if any(axis not in field.coordinates for axis in ("time", "x", "y")):
        raise ValueError(f"record {record.record_id!r} needs time, x and y coordinates")
    return field


def _time_step(field, record_id):
    """Require one positive finite observation interval throughout a trajectory."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            intervals = np.diff(field.times)
    except FloatingPointError as error:
        raise ValueError(f"record {record_id!r} time step must be finite") from error
    step = float(intervals[0])
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"record {record_id!r} time step must be positive and finite")
    if not np.allclose(intervals, step, rtol=1e-10, atol=0):
        raise ValueError(f"record {record_id!r} must have a uniform time step")
    return step


def _field_description(field, history, step):
    """Describe packed inputs and their shared physical target interpretation."""
    channels, height, width = field.values.shape[1:]
    return {
        "shape": [channels, height, width],
        "input_shape": [history * channels, height, width],
        "history": history,
        "time_step": step,
        "channel_names": list(field.channel_names),
        "unit": field.unit,
        "channel_units": list(field.channel_units) if field.channel_units is not None else None,
        "coordinate_units": dict(field.coordinate_units),
        "x": field.coordinates["x"].tolist(),
        "y": field.coordinates["y"].tolist(),
    }


def _check_description(current, expected, record_id):
    """Require the same physical meaning while allowing time-rounding error."""
    for key in current:
        if key != "time_step" and current[key] != expected[key]:
            raise ValueError(f"record {record_id!r} has different channels, grid or units")
    if not np.isclose(current["time_step"], expected["time_step"], rtol=1e-10, atol=0):
        raise ValueError(f"record {record_id!r} has a different time step")


def _snapshot(record, field):
    """Own one finite float32 trajectory and its original physical times."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = np.array(field.values, dtype=np.float32, copy=True)
    except FloatingPointError as error:
        raise ValueError(f"record {record.record_id!r} cannot be represented in float32") from error
    if not np.isfinite(values).all():
        raise ValueError(f"record {record.record_id!r} cannot be represented in float32")
    return _Trajectory(record.record_id, record.group_id, values, field.times.copy())


def _role_dataset(references, catalog, field_name, history, role, description):
    """Snapshot one saved role in record order and compare its field descriptions."""
    trajectories = []
    for reference in references:
        record = catalog[reference.record_id]
        field = _trajectory_field(record, field_name, history)
        step = _time_step(field, reference.record_id)
        current = _field_description(field, history, step)
        if description is None:
            description = current
        else:
            _check_description(current, description, reference.record_id)
        trajectories.append(_snapshot(record, field))
    return _TrajectoryPairs(trajectories, history, role), description


def trajectory_pairs(records, fold, *, field, history=1, roles=("train", "val")):
    """Return role datasets and shared metadata for every consecutive next frame.

    ``history`` is the number of input frames, so [u_(t-h), ..., u_t] uses h+1.
    Dataset order follows saved record order, then increasing input start index.
    Each dataset exposes its ``role`` and ``sample_info(index)`` for lineage.
    Test selection must be requested explicitly, for example roles=("test",).
    """
    if type(history) is not int:
        raise TypeError("history must be an integer")
    _check_integer(history, "history")
    if not isinstance(field, str) or not field.strip():
        raise ValueError("field must be a nonblank string")
    roles = _requested_roles(roles)
    catalog = _record_catalog(records)
    fold = _checked_fold(fold, catalog)
    datasets, description = {}, None
    for role in roles:
        datasets[role], description = _role_dataset(
            getattr(fold, role), catalog, field, history, role, description
        )
    return datasets, description
