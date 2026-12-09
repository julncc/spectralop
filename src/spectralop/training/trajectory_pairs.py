"""Slice saved trajectory roles into next-frame pairs or rollout sequences.

trajectory_pairs uses H history frames to produce T-H samples from T frames.
Sample s reads frames s through s+H-1 and predicts frame s+H. Inputs pack time
into channels in oldest-first order; within each time, channel order is retained.
Every input has shape (H*C, X, Y) and every target has shape (C, X, Y).
Alternatively, trajectory_rollout returns one sample per record: frames [0:H]
as the packed input and frames [H:H+R] as targets of shape (R, C, X, Y), where
R is the explicit horizon. It never pads, stitches records or selects a later
start. Longer trajectories contribute only that prefix.

Saved record and scientific-group membership is checked before reading fields.
Windows never cross record boundaries. trajectory_pairs selects train and val
by default; trajectory_rollout selects train alone. Only explicitly selected
roles have their fields read. All saved role identities are checked either way.
All selected fields must share channels, units, spatial coordinates and a uniform
positive time step. Time-step comparisons use relative tolerance 1e-10 and zero
absolute tolerance to allow float64 coordinate-rounding error without accepting
different physical prediction intervals. Absolute time origins and trajectory
lengths may differ; time is not supplied as a model feature.

spatial_stride samples both spatial axes at indices 0,stride,2*stride,...;
it must divide both source dimensions. This is point sampling without filtering
or averaging. Check the complete source geometry before sampling, including
coordinates omitted by the stride. Time, scientific identities and saved roles
do not change. Coarse samples can alias unresolved spatial frequencies.

Each selected trajectory view is copied once to finite float32 storage. Overlapping
windows are indexed, not materialized together. Reading a sample returns fresh
writable tensors, without normalization, random sampling or data generation.
Declared identities establish separation; undeclared scientific relatives cannot
be discovered from array values.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from datum import FoldMembership, RecordRef
from ..utils import _check_integer

__all__ = ["trajectory_pairs", "trajectory_rollout"]


@dataclass(frozen=True)
class _Trajectory:
    record_id: str
    group_id: str
    values: np.ndarray
    times: np.ndarray


class _TrajectoryPairs(Dataset):
    """Index one role's trajectories without storing overlapping window copies."""

    def __init__(self, trajectories, history, role, source_description, spatial_stride):
        self.role = role
        self.history = history
        self.spatial_stride = spatial_stride
        self.source_field_description = deepcopy(source_description)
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


class _TrajectoryRollout(Dataset):
    """Read one initial history and its consecutive future from each record."""

    def __init__(self, trajectories, history, horizon, role, source_description, spatial_stride):
        self.role = role
        self.history = history
        self.horizon = horizon
        self.spatial_stride = spatial_stride
        self.source_field_description = deepcopy(source_description)
        self._trajectories = tuple(trajectories)

    def __len__(self):
        return len(self._trajectories)

    def __getitem__(self, index):
        values = self._trajectories[index].values
        stop = self.history + self.horizon
        inputs = values[:self.history].copy().reshape(-1, *values.shape[2:])
        targets = values[self.history:stop].copy()
        return torch.from_numpy(inputs), torch.from_numpy(targets)

    def sample_info(self, index):
        """Identify every input and target observation without reading values."""
        trajectory = self._trajectories[index]
        stop = self.history + self.horizon
        return {
            "record_id": trajectory.record_id,
            "group_id": trajectory.group_id,
            "input_frames": list(range(self.history)),
            "target_frames": list(range(self.history, stop)),
            "input_times": trajectory.times[:self.history].tolist(),
            "target_times": trajectory.times[self.history:stop].tolist(),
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


def _check_spatial_stride(spatial_stride, shape):
    """Require a positive integer stride dividing both spatial dimensions."""
    _check_integer(spatial_stride, "spatial_stride")
    if any(length % spatial_stride for length in shape):
        raise ValueError("spatial_stride must divide both source grid dimensions")


def _spatial_description(source_description, spatial_stride):
    """Describe an exact point-sampled view without reading any field values."""
    channels, height, width = source_description["shape"]
    _check_spatial_stride(spatial_stride, (height, width))
    description = deepcopy(source_description)
    description["shape"] = [channels, height // spatial_stride, width // spatial_stride]
    description["input_shape"] = [
        source_description["input_shape"][0], height // spatial_stride, width // spatial_stride,
    ]
    description["x"] = source_description["x"][::spatial_stride]
    description["y"] = source_description["y"][::spatial_stride]
    return description


def _field_description(field, history, step, *, spatial_stride=1):
    """Describe packed inputs and exact physical coordinates of a spatial view."""
    channels, height, width = field.values.shape[1:]
    description = {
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
    return _spatial_description(description, spatial_stride)


def _check_description(current, expected, record_id):
    """Require the same physical meaning while allowing time-rounding error."""
    for key in current:
        if key != "time_step" and current[key] != expected[key]:
            raise ValueError(f"record {record_id!r} has different channels, grid or units")
    if not np.isclose(current["time_step"], expected["time_step"], rtol=1e-10, atol=0):
        raise ValueError(f"record {record_id!r} has a different time step")


def _snapshot(record, field, *, spatial_stride=1):
    """Own a finite float32 point-sampled trajectory and its original times."""
    _check_spatial_stride(spatial_stride, field.values.shape[-2:])
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = np.array(
                field.values[..., ::spatial_stride, ::spatial_stride], dtype=np.float32, copy=True,
            )
    except FloatingPointError as error:
        raise ValueError(f"record {record.record_id!r} cannot be represented in float32") from error
    if not np.isfinite(values).all():
        raise ValueError(f"record {record.record_id!r} cannot be represented in float32")
    return _Trajectory(record.record_id, record.group_id, values, field.times.copy())


def _role_trajectories(
    references, catalog, field_name, history, description, *, horizon=1, spatial_stride=1,
):
    """Snapshot one saved role in record order and compare its field descriptions."""
    trajectories = []
    for reference in references:
        record = catalog[reference.record_id]
        field = _trajectory_field(record, field_name, history)
        if len(field.values) < history + horizon:
            raise ValueError(
                f"record {record.record_id!r} needs at least {history + horizon} "
                f"frames for history={history} and horizon={horizon}; "
                f"got {len(field.values)}"
            )
        step = _time_step(field, reference.record_id)
        current = _field_description(field, history, step)
        if description is None:
            description = current
        else:
            _check_description(current, description, reference.record_id)
        trajectories.append(_snapshot(record, field, spatial_stride=spatial_stride))
    return trajectories, description


def _checked_selection(records, fold, field, history, roles):
    """Validate sample selection and every saved identity before field access."""
    if type(history) is not int:
        raise TypeError("history must be an integer")
    _check_integer(history, "history")
    if not isinstance(field, str) or not field.strip():
        raise ValueError("field must be a nonblank string")
    roles = _requested_roles(roles)
    catalog = _record_catalog(records)
    fold = _checked_fold(fold, catalog)
    return catalog, fold, roles


def trajectory_pairs(records, fold, *, field, history=10, roles=("train", "val"), spatial_stride=1):
    """Return role datasets and shared metadata for every consecutive next frame.

    ``history`` defaults to ten input frames, so [u_(t-h), ..., u_t] uses h+1.
    Dataset order follows saved record order, then increasing input start index.
    Each dataset exposes its ``role`` and ``sample_info(index)`` for lineage.
    Test selection must be requested explicitly, for example roles=("test",).
    spatial_stride is a positive integer dividing both source grid dimensions.
    Values and spatial coordinates use matching point samples; no time is skipped.
    Returned metadata describes that view. Each dataset's source_field_description
    preserves the canonical geometry, and spatial_stride records the sampling rule.
    """
    _check_integer(spatial_stride, "spatial_stride")
    catalog, fold, roles = _checked_selection(records, fold, field, history, roles)
    datasets, description = {}, None
    for role in roles:
        trajectories, description = _role_trajectories(
            getattr(fold, role), catalog, field, history, description, spatial_stride=spatial_stride,
        )
        datasets[role] = _TrajectoryPairs(trajectories, history, role, description, spatial_stride)
    return datasets, _spatial_description(description, spatial_stride)


def trajectory_rollout(
    records, fold, *, field, horizon, history=10, roles=("train",), spatial_stride=1,
):
    """Return role datasets with one initial history and future per trajectory.

    history and horizon are positive Python integers counting observed input
    frames and consecutive target frames respectively. Each selected record
    must have at least history+horizon frames. Inputs have shape (history*C,X,Y)
    in oldest-time-first channel order; targets retain time as (horizon,C,X,Y).
    A horizon of one retains that leading length-one target axis. Samples follow
    saved record order and always start at frame zero; no other origins are used.

    The default selects train alone. Request val or test explicitly to read
    those fields. All saved roles must remain disjoint by record and group ID,
    including unselected roles, and all references must match catalog identities.
    Related records within one role remain separate samples. Undeclared related
    records or duplicated content under unrelated identities cannot be detected.

    Return (datasets, description). Each dataset exposes role, history, horizon
    and sample_info(index) with record/group IDs and all input/target frame indices
    and physical times. The description adds horizon and target_shape to the
    shared field metadata. Returned tensors and metadata lists are owned copies.
    spatial_stride is a positive integer dividing both source grid dimensions;
    it point-samples values and coordinates without filtering or altering time.
    Each dataset retains source_field_description and its spatial_stride.
    This function only slices observations; it runs no model or simulation and
    does not change the one-step training or validation loaders.
    """
    if type(horizon) is not int:
        raise TypeError("horizon must be an integer")
    _check_integer(horizon, "horizon")
    _check_integer(spatial_stride, "spatial_stride")
    catalog, fold, roles = _checked_selection(records, fold, field, history, roles)
    datasets, description = {}, None
    for role in roles:
        trajectories, description = _role_trajectories(
            getattr(fold, role), catalog, field, history, description, horizon=horizon,
            spatial_stride=spatial_stride,
        )
        datasets[role] = _TrajectoryRollout(
            trajectories, history, horizon, role, description, spatial_stride,
        )
    description = _spatial_description(description, spatial_stride)
    description = {
        **description,
        "horizon": horizon,
        "target_shape": [horizon, *description["shape"]],
    }
    return datasets, description
