# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Allocate weight precision across affine layers under shared integer budgets."""

# Keep the public API, calibration, and encodings together in the QQuant module.
# pylint: disable=too-many-lines

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain
from numbers import Integral, Real
from time import perf_counter
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.nn.utils import parametrize, prune
from torch.nn.utils.weight_norm import WeightNorm

from . import _kaiwu_compat, usage_stats

__all__ = [
    "QQuantConfig", "QQuantResult", "QQuantAllocator",
    "apply_mixed_precision_quantization",
]

Granularity: TypeAlias = Literal["per_channel", "per_tensor"]
CostTable: TypeAlias = tuple[tuple[int, ...], ...]
FloatMatrix: TypeAlias = NDArray[np.float64]
Batch: TypeAlias = Tensor | Sequence[Tensor] | Mapping[str, Tensor]
Affine: TypeAlias = nn.Linear | nn.Conv2d
Pair: TypeAlias = tuple[int, int]
_AFFINE_TYPES = (nn.Linear, nn.Conv2d)
_EXACT_LIMIT = 65_536
_PENALTY = 2


class _Solver(Protocol):  # pylint: disable=too-few-public-methods
    """The Kaiwu optimizer interface."""

    def solve(self, matrix: FloatMatrix) -> object:
        """Return one or more spin rows for the SDK Hamiltonian."""


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _coupling_weight(value: object) -> float:
    message = "coupling_weight must be a finite nonnegative real"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        weight = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(message)
    if weight == 0 and value != 0:
        raise ValueError("coupling_weight must be representable in float64")
    return weight


def _correlation(value: object, size: int | None = None) -> FloatMatrix:
    matrix = np.asarray(value)
    invalid_shape = (
        matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
        or (size is not None and matrix.shape != (size, size))
    )
    if invalid_shape or matrix.dtype.kind not in "iuf":
        raise ValueError("correlation_matrix must be a real square matrix in selected layer order")
    if (
        not np.isfinite(matrix).all()
        or (np.abs(matrix.astype(np.longdouble)) > 1).any()
        or not np.array_equal(matrix, matrix.T) or np.any(np.diag(matrix))
    ):
        raise ValueError(
            "correlation_matrix must be finite, symmetric, in [-1, 1], and zero-diagonal"
        )
    with np.errstate(under="ignore"):
        result = matrix.astype(np.float64)
    if np.any((matrix != 0) & (result == 0)):
        raise ValueError("correlation_matrix coefficients must be representable in float64")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class QQuantConfig:
    """Configure QQuant discovery, sensitivity, budgets, and optimization.

    Select native affine layers with ``layer_names`` or discover all of them.
    ``activation_bits`` is a scalar or a complete mapping by selected layer
    name. It defaults to the measured input dtype width with calibration, or
    the weight dtype width without calibration. ``correlation_matrix`` can
    supply signed coupling in discovered layer order. ``activation_mse``
    requires calibration. Bit budgets count meaningful bits before final byte
    alignment. Byte budgets include alignment. A sampler takes precedence
    when the dense encoding is usable. The dense limit covers Q and J together.
    """

    bit_widths: Sequence[int] = (2, 4, 8)
    granularity: Granularity = "per_channel"
    sensitivity: Literal["weight_mse", "activation_mse"] = "weight_mse"
    coupling_weight: float = 0.0
    solver: Literal["auto", "exact", "local_sa", "external"] = "auto"
    seed: int = 0
    memory_budget_bits: int | None = None
    memory_budget_bytes: int | None = None
    bops_budget: int | None = None
    activation_bits: int | Mapping[str, int] | None = None
    layer_names: Sequence[str] | None = None
    correlation_matrix: FloatMatrix | Sequence[Sequence[float]] | None = None
    sa_steps: int = 2_000
    max_matrix_bytes: int = 64 * 1024**2

    def __post_init__(self) -> None:
        widths = tuple(sorted(_integer(v, "bit_widths", 1) for v in self.bit_widths))
        if not widths or widths[-1] > 16 or len(set(widths)) != len(widths):
            raise ValueError("bit_widths must contain distinct integers in [1, 16]")
        object.__setattr__(self, "bit_widths", widths)
        if self.granularity not in ("per_channel", "per_tensor"):
            raise ValueError("granularity must be per_channel or per_tensor")
        if self.sensitivity not in ("weight_mse", "activation_mse"):
            raise ValueError("sensitivity must be weight_mse or activation_mse")
        if self.solver not in ("auto", "exact", "local_sa", "external"):
            raise ValueError("solver must be auto, exact, local_sa, or external")
        object.__setattr__(self, "coupling_weight", _coupling_weight(self.coupling_weight))
        if self.memory_budget_bits is not None and self.memory_budget_bytes is not None:
            raise ValueError("memory_budget_bits and memory_budget_bytes are mutually exclusive")
        for name in ("memory_budget_bits", "memory_budget_bytes", "bops_budget"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(value, name))
        for name, minimum in (("seed", 0), ("sa_steps", 1), ("max_matrix_bytes", 1)):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        activations = self.activation_bits
        if isinstance(activations, Mapping):
            normalized = {
                name: _integer(bits, f"activation_bits[{name!r}]", 1)
                for name, bits in activations.items()
            }
            object.__setattr__(self, "activation_bits", MappingProxyType(normalized))
        elif activations is not None:
            object.__setattr__(self, "activation_bits",
                               _integer(activations, "activation_bits", 1))
        if self.layer_names is not None:
            names = tuple(self.layer_names)
            if (
                isinstance(self.layer_names, str) or not names
                or not all(isinstance(name, str) for name in names) or len(set(names)) != len(names)
            ):
                raise ValueError("layer_names must contain distinct names")
            object.__setattr__(self, "layer_names", names)
        if self.correlation_matrix is not None:
            object.__setattr__(self, "correlation_matrix", _correlation(self.correlation_matrix))


@dataclass(frozen=True)
class LayerSignature:
    """Identify a selected affine layer and its quantization grouping."""

    name: str
    layer_type: type[nn.Module]
    shape: tuple[int, ...]
    dtype: torch.dtype
    groups: int
    granularity: Granularity
    convolution: tuple[tuple[int, ...], str | tuple[int, ...], tuple[int, ...], str] | None
    bias: tuple[tuple[int, ...], torch.dtype] | None


@dataclass(frozen=True)
class SensitivityStats:
    """Per-option errors and integer costs in stable layer and candidate order."""

    signatures: tuple[LayerSignature, ...]
    bit_widths: tuple[int, ...]
    sensitivities: FloatMatrix
    coupling: FloatMatrix
    memory_costs: CostTable
    fixed_bytes: int
    macs_per_sample: tuple[int, ...] | None
    activation_bits: tuple[int, ...]
    bops_costs: CostTable | None
    calibration_batches: int = 0
    calibration_samples: int = 0
    calibration_elements: tuple[int, ...] = ()

    @property
    def layer_names(self) -> tuple[str, ...]:
        """Selected layer paths, with an empty path for a root affine layer."""
        return tuple(signature.name for signature in self.signatures)


@dataclass(frozen=True)
class BudgetConstraint:
    """Reduced integer budget and its slice of slack bits."""

    name: str
    unit: str
    gcd: int
    target: int
    coefficients: tuple[int, ...]
    slack_weights: tuple[int, ...]
    slack_slice: slice

    def encode_slack(self, remaining: int) -> tuple[int, ...]:
        """Encode a reduced residual, preferring the last truncated bit."""
        if not 0 <= remaining <= self.target:
            raise ValueError(f"{self.name} slack is outside [0, {self.target}]")
        if not self.slack_weights:
            return ()
        last = int(remaining >= self.slack_weights[-1])
        prefix = remaining - last * self.slack_weights[-1]
        return tuple(int(bool(prefix & w)) for w in self.slack_weights[:-1]) + (last,)


@dataclass(frozen=True)
class QUBOProblem:
    """Symmetric QUBO in the convention ``constant + z.T @ Q @ z``."""

    Q: FloatMatrix  # pylint: disable=invalid-name
    constant: float
    layer_slices: tuple[slice, ...]
    budgets: tuple[BudgetConstraint, ...]
    scale_exponent: int
    rounding_error_bound: float


@dataclass(frozen=True)
class IsingProblem:
    """SDK Hamiltonian and submission scaling, with the reference spin last."""

    J: FloatMatrix  # pylint: disable=invalid-name
    offset: float
    submission_scale: float
    rounding_error_bound: float

    @property
    def submission_matrix(self) -> FloatMatrix:
        """Return the matrix supplied to an external solver."""
        with np.errstate(under="ignore"):
            return self.J / self.submission_scale


@dataclass(frozen=True)
class SampleViolations:
    """Diagnostics from an external spin row before canonical slack or repair."""

    one_hot_layers: tuple[str, ...]
    memory_excess_bits: int
    bops_excess: int


@dataclass(frozen=True)
class QQuantResult:
    """Feasible layer allocation, objective, cost breakdown, and solver evidence."""

    stats: SensitivityStats
    bit_widths: tuple[int, ...]
    objective: float
    energy: float
    objective_scale_exponent: int
    codes_bits: int
    fixed_bytes: int
    packed_bytes: int
    bops: int | None
    memory_remaining_bits: int | None
    bops_remaining: int | None
    binary_solution: tuple[int, ...]
    solver: str
    optimal: bool
    solve_seconds: float
    repaired: bool = False
    raw_sample_index: int | None = None
    raw_spins: tuple[int, ...] | None = None
    sample_violations: tuple[SampleViolations, ...] = ()
    fallback_reason: str | None = None

    @property
    def layer_names(self) -> tuple[str, ...]:
        """Layer paths in the same order as the assigned bit widths."""
        return self.stats.layer_names

    @property
    def sensitivities(self) -> FloatMatrix:
        """Sensitivity for every candidate at each selected layer."""
        return self.stats.sensitivities

    @property
    def coupling(self) -> FloatMatrix:
        """Signed supplied coupling or measured absolute correlation."""
        return self.stats.coupling

    @property
    def macs_per_sample(self) -> tuple[int, ...] | None:
        """Multiply-accumulate counts by selected layer, when known."""
        return self.stats.macs_per_sample


def _has_internal_overlap(value: Tensor) -> bool:
    if value.numel() < 2:
        return False
    dimensions = sorted((stride, size) for size, stride in zip(value.shape, value.stride())
                        if size > 1)
    if dimensions[0][0] == 0:
        return True
    count = span = 1
    ambiguous = 0
    for axis, (stride, size) in enumerate(dimensions, 1):
        if stride < span:
            ambiguous = axis
        count *= size
        span += (size - 1) * stride
        if count > span:
            return True

    # Interleaved views can have overlapping spans while every element is distinct.
    # Axes after the final ambiguous stride produce disjoint copies of this span.
    offsets = {0}
    for stride, size in dimensions[:ambiguous]:
        expanded = {offset + index * stride for index in range(size) for offset in offsets}
        if len(expanded) != size * len(offsets):
            return True
        offsets = expanded
    return False


def _validate_parameter(value: Tensor, label: str) -> None:
    if isinstance(value, UninitializedParameter):
        raise ValueError(f"{label} is uninitialized")
    if not value.is_floating_point() or value.layout != torch.strided or value.is_meta:
        raise ValueError(f"{label} must be a real floating-point tensor with dense storage")
    if _has_internal_overlap(value):
        raise ValueError(f"{label} has overlapping storage")
    if not torch.isfinite(value.detach()).all():
        raise ValueError(f"{label} contains non-finite values")


def _has_weight_pre_hook(layer: nn.Module) -> bool:
    # PyTorch installs these transformations as forward pre-hooks.
    hooks = layer._forward_pre_hooks.values()  # pylint: disable=protected-access
    return any(
        (isinstance(hook, prune.BasePruningMethod)
         and getattr(hook, "_tensor_name", None) == "weight")
        or (isinstance(hook, WeightNorm) and hook.name == "weight")
        for hook in hooks
    )


def _discover(model: nn.Module, names: Sequence[str] | None) -> dict[str, Affine]:
    discovered: dict[str, Affine] = {}
    for name, layer in model.named_modules():
        if names is not None and name not in names:
            continue
        label = f"layer {name!r}"
        if isinstance(layer, _AFFINE_TYPES):
            if (
                parametrize.is_parametrized(layer, "weight") or _has_weight_pre_hook(layer)
                or any(hasattr(layer, attribute)
                       for attribute in ("weight_orig", "weight_mask", "weight_g", "weight_v"))
            ):
                raise ValueError(f"{label} has a parametrized, pruned, or weight-normalized weight")
            if isinstance(getattr(layer, "weight", None), UninitializedParameter):
                raise ValueError(f"{label} weight is uninitialized")
        if type(layer) not in _AFFINE_TYPES:
            if names is not None:
                raise ValueError(f"{label} is unsupported, expected native Linear or Conv2d")
            continue
        layer = cast(Affine, layer)
        weight = dict(layer.named_parameters(recurse=False)).get("weight")
        if not isinstance(weight, nn.Parameter) or not weight.numel():
            raise ValueError(f"{label} must have a directly registered, nonempty weight")
        _validate_parameter(weight, f"{label} weight")
        if layer.bias is not None:
            _validate_parameter(layer.bias, f"{label} bias")
        discovered[name] = layer
    if names is not None and (missing := set(names) - discovered.keys()):
        raise ValueError(f"Unknown target layers: {sorted(missing)}")
    if not discovered:
        raise ValueError("Model has no supported Linear or Conv2d layers")
    _check_storage(model, discovered)
    return discovered


def _storage(value: nn.Parameter) -> tuple[torch.device, int]:
    return value.device, value.untyped_storage().data_ptr()


def _byte_span(value: Tensor) -> tuple[int, int]:
    # data_ptr includes the view offset. Strided tensors have nonnegative strides.
    start = value.data_ptr()
    elements = 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride()))
    return start, start + elements * value.element_size()


def _storage_parts(value: Tensor) -> Iterable[Tensor]:
    if isinstance(value, (UninitializedParameter, UninitializedBuffer)) or value.is_meta:
        return
    if value.is_nested:
        yield value.values()
    elif value.layout == torch.strided:
        yield value
    elif value.layout == torch.sparse_coo:
        yield from (value._indices(), value._values())  # pylint: disable=protected-access
    elif value.layout in (torch.sparse_csr, torch.sparse_bsr):
        yield from (value.crow_indices(), value.col_indices(), value.values())
    elif value.layout in (torch.sparse_csc, torch.sparse_bsc):
        yield from (value.ccol_indices(), value.row_indices(), value.values())


def _check_storage(model: nn.Module, layers: Mapping[str, Affine]) -> None:
    selected = defaultdict(list)
    for name, layer in layers.items():
        selected[layer.weight.device].append((*_byte_span(layer.weight), name))
    for name, module in model.named_modules():
        tensors = chain(module.named_parameters(recurse=False, remove_duplicate=False),
                        module.named_buffers(recurse=False, remove_duplicate=False))
        for key, value in tensors:
            for part in _storage_parts(value):
                if not part.numel():
                    continue
                start, end = _byte_span(part)
                for left, right, owner in selected.get(part.device, ()):
                    if start < right and left < end and (name != owner or key != "weight"):
                        raise ValueError(
                            f"Layer {owner!r} weight shares storage with {name!r}.{key}"
                        )


def _signatures(
    layers: Mapping[str, Affine], granularity: Granularity,
) -> tuple[LayerSignature, ...]:
    return tuple(
        LayerSignature(
            name, type(layer), tuple(layer.weight.shape), layer.weight.dtype,
            layer.groups if isinstance(layer, nn.Conv2d) else 1, granularity,
            (layer.stride, layer.padding, layer.dilation, layer.padding_mode)
            if isinstance(layer, nn.Conv2d) else None,
            (tuple(layer.bias.shape), layer.bias.dtype) if layer.bias is not None else None,
        )
        for name, layer in layers.items()
    )


def _fixed_bytes(model: nn.Module, layers: Mapping[str, Affine], granularity: Granularity) -> int:
    selected = {id(layer.weight) for layer in layers.values()}
    counted = set()
    fixed = 8 * sum(layer.weight.shape[0] if granularity == "per_channel" else 1
                    for layer in layers.values())
    for name, parameter in model.named_parameters():
        if id(parameter) in selected:
            continue
        if isinstance(parameter, UninitializedParameter) or parameter.is_meta:
            raise ValueError(f"Bypass parameter {name!r} has no materialized storage")
        key = _storage(parameter)
        if key not in counted:
            fixed += parameter.untyped_storage().nbytes()
            counted.add(key)
    return fixed


def _quantize(weight: Tensor, bits: int, granularity: Granularity) -> tuple[Tensor, Tensor, Tensor]:
    source = weight.detach().to(torch.float64)
    groups = source.reshape(source.shape[0] if granularity == "per_channel" else 1, -1)
    peak = groups.abs().amax(dim=1, keepdim=True)
    unit = groups / torch.where(peak == 0, 1, peak)
    if bits == 1:
        amplitude = unit.abs().mean(dim=1, keepdim=True) * peak
        codes = (groups >= 0).to(torch.int32)
        reconstructed = (2 * codes - 1) * amplitude
    else:
        limit = (1 << (bits - 1)) - 1
        amplitude = peak
        codes = (unit * limit).round().clamp(-limit, limit).to(torch.int32)
        reconstructed = (codes.to(torch.float64) / limit) * amplitude
    return reconstructed.reshape_as(weight).to(weight.dtype), codes.reshape_as(weight), amplitude


@dataclass
class _SquaredError:
    """Accumulate squared errors in units of the largest observed magnitude."""

    count: int = 0
    peak: float = 0.0
    squares: float = 0.0

    def add(self, error: Tensor, label: str) -> None:
        """Accumulate a nonempty tensor of local reconstruction errors."""
        if not error.numel() or not torch.isfinite(error).all():
            raise ValueError(f"{label} has empty or non-finite quantization error")
        peak = float(error.abs().max())
        if peak > self.peak:
            self.squares *= (self.peak / peak)**2
            self.peak = peak
        if peak:
            self.squares += float((error / self.peak).square().sum())
        self.count += error.numel()

    def mean(self, label: str) -> float:
        """Return the element-weighted mean squared error in original units."""
        mantissa, exponent = math.frexp(self.peak)
        try:
            value = math.ldexp(mantissa**2 * (self.squares / self.count), 2 * exponent)
        except OverflowError as error:
            raise ValueError(f"{label} mean squared error is outside float64") from error
        if self.peak and not value:
            raise ValueError(f"{label} mean squared error underflows float64")
        return value


def _rms(error: Tensor, count: int) -> FloatMatrix:
    flat = error.reshape(count, -1)
    peak = flat.abs().amax(dim=1, keepdim=True)
    normalized = flat / torch.where(peak == 0, 1, peak)
    return (normalized.square().mean(dim=1).sqrt() * peak[:, 0]).cpu().numpy()


@dataclass
class _Covariance:
    """Merge paired, centered and power-of-two-scaled observations using Chan's rule."""

    count: int = 0
    origin: FloatMatrix | None = None
    exponents: tuple[int | None, int | None] = (None, None)
    mean: FloatMatrix = field(default_factory=lambda: np.zeros(2))
    moment: FloatMatrix = field(default_factory=lambda: np.zeros((2, 2)))

    def add(self, samples: FloatMatrix) -> None:
        """Merge a nonempty batch of paired observations."""
        if self.origin is None:
            self.origin = samples[0].copy()
        centered = samples - self.origin
        exponents = list(self.exponents)
        shifts = [0, 0]
        for axis, peak in enumerate(np.max(np.abs(centered), axis=0)):
            if peak:
                exponent = math.frexp(float(peak))[1]
                previous = self.exponents[axis]
                exponents[axis] = exponent if previous is None else max(previous, exponent)
                if previous is not None:
                    shifts[axis] = previous - exponents[axis]
        self.exponents = (exponents[0], exponents[1])
        with np.errstate(under="ignore"):
            self.mean = np.ldexp(self.mean, shifts)
            self.moment = np.ldexp(self.moment, np.add.outer(shifts, shifts))
            centered = np.ldexp(centered, [-int(value or 0) for value in exponents])
            mean = centered.mean(axis=0)
            deviations = centered - mean
            delta = mean - self.mean
            total = self.count + len(samples)
            self.moment += deviations.T @ deviations
            self.moment += np.outer(delta, delta) * (self.count * len(samples) / total)
            self.mean += delta * (len(samples) / total)
        self.count = total

    def correlation(self) -> float:
        """Return absolute correlation, or zero without two varying coordinates."""
        left, right = (math.sqrt(float(value)) for value in self.moment.diagonal())
        if self.count < 2 or not left or not right:
            return 0.0
        return min(1.0, abs(float(self.moment[0, 1])) / max(left, right) / min(left, right))


def _output_error(layer: Affine, inputs: Tensor, weight_error: Tensor) -> Tensor:
    if isinstance(layer, nn.Linear):
        return functional.linear(inputs, weight_error)
    if layer.padding_mode != "zeros":
        # PyTorch stores the padding in the order expected by functional.pad.
        padding_spec = layer._reversed_padding_repeated_twice  # pylint: disable=protected-access
        inputs = functional.pad(inputs, padding_spec, mode=layer.padding_mode)
        padding = (0, 0)
    else:
        padding = layer.padding
    return functional.conv2d(inputs, weight_error, None, layer.stride, padding,
                             layer.dilation, layer.groups)


def _batch_arguments(batch: Batch) -> tuple[tuple[Tensor, ...], dict[str, Tensor], int]:
    if isinstance(batch, Tensor):
        args, kwargs = (batch,), {}
    elif isinstance(batch, Mapping):
        args, kwargs = (), dict(batch)
    else:
        args, kwargs = tuple(batch), {}
    inputs = (*args, *kwargs.values())
    if not inputs or not all(isinstance(item, Tensor) for item in inputs):
        raise ValueError("Calibration batches must be tensors or tensor argument collections")
    first = next((item for item in inputs if item.ndim), None)
    if first is None or not first.shape[0]:
        raise ValueError("Calibration batch is empty")
    for item in inputs:
        if not item.numel() or (item.ndim and not item.shape[0]):
            raise ValueError("Calibration batch is empty")
        if item.is_complex() or not torch.isfinite(item).all():
            raise ValueError("Calibration batch contains complex or non-finite inputs")
    return args, kwargs, first.shape[0]


class _Calibration:
    """Collect local squared errors, adjacent edges, and the workload in one pass."""

    def __init__(self, layers: Mapping[str, Affine], config: QQuantConfig) -> None:
        self.names = tuple(layers)
        self.use_activations = config.sensitivity == "activation_mse"
        self.measure_coupling = config.correlation_matrix is None
        widths = config.bit_widths if self.use_activations else config.bit_widths[:1]
        if not self.use_activations and not self.measure_coupling:
            widths = ()
        self.deltas = [
            tuple(
                _quantize(layer.weight, width, config.granularity)[0].to(torch.float64)
                - layer.weight.detach().to(torch.float64)
                for width in widths
            ) for layer in layers.values()
        ]
        self.errors = [[_SquaredError() for _ in row] for row in self.deltas]
        self.edges: dict[Pair, _Covariance] = {}
        self.calls: list[tuple[int, FloatMatrix]] = []
        self.current_macs = [0] * len(layers)
        self.workloads: set[tuple[int, ...]] = set()
        self.input_widths: list[set[int]] = [set() for _ in layers]
        self.elements = [0] * len(layers)
        self.samples = 0
        self.batches = 0
        self.batch_size = 0

    def hook(self, index: int) -> Callable[..., None]:
        """Create a hook that reads the real arguments and output at call time."""
        def observe(
            layer: Affine, args: tuple[Tensor, ...], kwargs: dict[str, Tensor], output: Tensor,
        ) -> None:
            label = f"Calibration layer {self.names[index]!r}"
            inputs = args[0] if args else kwargs.get("input")
            features_dim = 1 if isinstance(layer, nn.Linear) else 3
            if (
                not isinstance(inputs, Tensor) or inputs.ndim <= features_dim
                or inputs.shape[0] != self.batch_size
            ):
                raise ValueError(f"{label} has an empty or ambiguous input sample axis")
            if (
                not isinstance(output, Tensor) or not output.ndim
                or output.shape[0] != self.batch_size
                or not output.numel()
            ):
                raise ValueError(f"{label} has an empty or ambiguous output sample axis")
            if not torch.isfinite(inputs).all() or not torch.isfinite(output).all():
                raise ValueError(f"{label} received or produced non-finite values")
            fan_in = layer.weight[0].numel()
            self.current_macs[index] += output.numel() // self.batch_size * fan_in
            self.input_widths[index].add(8 * inputs.element_size())
            self.elements[index] += output.numel()
            work = inputs.detach().to(torch.float64)
            for option, delta in enumerate(self.deltas[index]):
                error = _output_error(layer, work, delta)
                self.errors[index][option].add(error, label)
                if option == 0 and self.measure_coupling:
                    self.calls.append((index, _rms(error, self.batch_size)))

        return observe

    def collect(self, model: nn.Module, layers: Mapping[str, Affine],
                batches: Iterable[Batch]) -> None:
        """Run calibration while restoring hooks and each module's training flag."""
        modes = [(module, module.training) for module in model.modules()]
        hooks = []
        try:
            model.eval()
            for index, layer in enumerate(layers.values()):
                hooks.append(layer.register_forward_hook(self.hook(index), with_kwargs=True))
            with torch.no_grad():
                for batch in batches:
                    args, kwargs, self.batch_size = _batch_arguments(batch)
                    self.calls.clear()
                    self.current_macs = [0] * len(layers)
                    model(*args, **kwargs)
                    self._merge_batch()
        finally:
            for handle in hooks:
                handle.remove()
            for module, training in modes:
                module.training = training
        if not self.batches:
            raise ValueError("Calibration input iterable is empty")
        for name, elements in zip(self.names, self.elements):
            if not elements:
                raise ValueError(f"Calibration layer {name!r} was not executed")

    def _merge_batch(self) -> None:
        self.workloads.add(tuple(self.current_macs))
        self.batches += 1
        self.samples += self.batch_size
        for (left, x), (right, y) in zip(self.calls, self.calls[1:]):
            if left == right:
                continue
            if left > right:
                left, right, x, y = right, left, y, x
            edge = self.edges.get((left, right))
            if edge is None:
                edge = self.edges[left, right] = _Covariance()
            edge.add(np.column_stack((x, y)))

    def correlation(self) -> FloatMatrix:
        """Return the empirically observed absolute correlations."""
        result = np.zeros((len(self.names), len(self.names)))
        for (left, right), edge in self.edges.items():
            result[left, right] = result[right, left] = edge.correlation()
        return result

    def sensitivity(self) -> FloatMatrix:
        """Return per-option output-element-weighted MSE."""
        return np.array([
            [error.mean(f"Calibration layer {name!r}") for error in row]
            for name, row in zip(self.names, self.errors)
        ])


def _weight_sensitivity(layers: Mapping[str, Affine], config: QQuantConfig) -> FloatMatrix:
    values = []
    for name, layer in layers.items():
        row = []
        source = layer.weight.detach().to(torch.float64)
        for bits in config.bit_widths:
            estimate, _, _ = _quantize(layer.weight, bits, config.granularity)
            error = _SquaredError()
            error.add(estimate.to(torch.float64) - source, f"Layer {name!r}")
            row.append(error.mean(f"Layer {name!r}"))
        values.append(row)
    return np.array(values)


def _layer_counts(
    counts: int | Mapping[str, int], names: Sequence[str], label: str, minimum: int,
) -> tuple[int, ...]:
    if not isinstance(counts, Mapping):
        return (_integer(counts, label, minimum),) * len(names)
    if counts.keys() != set(names):
        raise ValueError(f"{label} must have exactly the selected layer names {tuple(names)}")
    return tuple(_integer(counts[name], f"{label}[{name!r}]", minimum) for name in names)


def _workload(
    layers: Mapping[str, Affine], config: QQuantConfig, calibration: _Calibration | None,
    explicit_macs: Mapping[str, int] | None,
) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
    names = tuple(layers)
    macs = None
    if explicit_macs is not None:
        if not isinstance(explicit_macs, Mapping):
            raise ValueError("macs_per_sample must map selected layer names to integers")
        macs = _layer_counts(explicit_macs, names, "macs_per_sample", 0)
    elif calibration is not None and len(calibration.workloads) == 1:
        macs = next(iter(calibration.workloads))
    if config.bops_budget is not None and macs is None:
        reason = "dynamic calibration workload" if calibration else "missing calibration"
        raise ValueError(f"BOPs budget with {reason} requires macs_per_sample for layers {names}")
    if config.activation_bits is not None:
        activations = _layer_counts(config.activation_bits, names, "activation_bits", 1)
    elif calibration is None:
        activations = tuple(layer.weight.element_size() * 8 for layer in layers.values())
    else:
        for name, widths in zip(names, calibration.input_widths):
            if len(widths) != 1:
                raise ValueError(
                    f"Layer {name!r} has varying input dtype widths, supply activation_bits"
                )
        activations = tuple(next(iter(widths)) for widths in calibration.input_widths)
    return macs, activations


def _slack_weights(target: int) -> tuple[int, ...]:
    if target == 0:
        return ()
    prefix = tuple(1 << index for index in range(target.bit_length() - 1))
    return (*prefix, target - sum(prefix))


def _reduce_budget(
    name: str, unit: str, limit: int, fixed: int, costs: CostTable, start: int,
) -> BudgetConstraint | None:
    minima = tuple(map(min, costs))
    minimum = fixed + sum(minima)
    remaining = limit - minimum
    if remaining < 0:
        raise ValueError(f"{name} budget {limit} {unit} is below minimum {minimum} {unit}")
    if remaining >= sum(max(row) - base for row, base in zip(costs, minima)):
        return None
    relative = tuple(value - base for row, base in zip(costs, minima) for value in row)
    divisor = math.gcd(*relative)
    target = remaining // divisor
    weights = _slack_weights(target)
    return BudgetConstraint(name, unit, divisor, target, tuple(v // divisor for v in relative),
                            weights, slice(start, start + len(weights)))


@dataclass(frozen=True)
class _Objective:
    """Store the original dyadic objective exactly in shared integer units."""

    linear: CostTable
    pairs: tuple[tuple[int, int, int], ...]
    shifts: tuple[int, ...]
    unit_bits: int
    scale_exponent: int

    @classmethod
    def from_stats(cls, stats: SensitivityStats, weight: float) -> _Objective:
        """Construct exact coefficients and bound the objective over all bit strings."""
        shifts = tuple(bits - 1 for bits in stats.bit_widths)
        linear = tuple(tuple(Fraction(float(s)) for s in row) for row in stats.sensitivities)
        factor = Fraction(weight)
        pairs = tuple(
            (left, right, factor * Fraction(float(stats.coupling[left, right])))
            for left in range(len(linear)) for right in range(left + 1, len(linear))
            if factor and stats.coupling[left, right]
        )
        unit_bits = max(value.denominator.bit_length() - 1 for row in linear for value in row)
        if pairs:
            unit_bits = max(
                unit_bits, max(value.denominator.bit_length() - 1 for _, _, value in pairs)
                + 2 * shifts[-1],
            )
        denominator = 1 << unit_bits
        linear_units = tuple(tuple(int(value * denominator) for value in row) for row in linear)
        pair_units = tuple((i, j, int(value * denominator)) for i, j, value in pairs)
        bound = sum(abs(value) for row in linear_units for value in row)
        if pair_units:
            bound += sum(abs(value) >> (a + b) for _, _, value in pair_units
                         for a in shifts for b in shifts)
        exponent = (bound - 1).bit_length() - unit_bits if bound else 0
        return cls(linear_units, pair_units, shifts, unit_bits, exponent)

    @property
    def denominator(self) -> int:
        """Return the denominator in normalized objective units."""
        return 1 << (self.unit_bits + self.scale_exponent)

    def score(self, options: tuple[int, ...]) -> int:
        """Compute the unpenalized objective for a one-hot assignment."""
        score = sum(row[option] for row, option in zip(self.linear, options))
        return score + sum(value >> (self.shifts[options[i]] + self.shifts[options[j]])
                           for i, j, value in self.pairs)

    def score_binary(self, bits: tuple[int, ...]) -> int:
        """Compute the unpenalized objective for an arbitrary binary state."""
        size = len(self.shifts)
        selected = tuple(tuple(k for k in range(size) if bits[i * size + k])
                         for i in range(len(self.linear)))
        return sum(row[k] for row, options in zip(self.linear, selected) for k in options) + sum(
            value >> (self.shifts[k] + self.shifts[m])
            for i, j, value in self.pairs for k in selected[i] for m in selected[j]
        )

    def soft_row(self, layer: int, option: int) -> Iterable[tuple[int, Fraction]]:
        """Yield an upper-triangular row, halving unordered pair coefficients."""
        size = len(self.shifts)
        yield layer * size + option, Fraction(self.linear[layer][option], self.denominator)
        for left, right, value in self.pairs:
            if left == layer:
                for k, shift in enumerate(self.shifts):
                    coefficient = value >> (self.shifts[option] + shift)
                    yield right * size + k, Fraction(coefficient, self.denominator * 2)


@dataclass(frozen=True)
class _Domain:
    """Integer feasible domain for a particular set of layer statistics."""

    stats: SensitivityStats
    objective: _Objective
    budgets: tuple[BudgetConstraint, ...]
    memory_limit: int | None
    bops_limit: int | None

    @property
    def choices(self) -> int:
        """Number of candidate bit widths per layer."""
        return len(self.stats.bit_widths)

    @property
    def variables(self) -> int:
        """Count binary variables, including active budget slack."""
        return self.stats.sensitivities.size + sum(len(b.slack_weights) for b in self.budgets)

    def remaining(self, options: tuple[int, ...], budget: BudgetConstraint) -> int:
        """Calculate reduced slack for a partial or complete assignment."""
        return budget.target - sum(budget.coefficients[i * self.choices + k]
                                   for i, k in enumerate(options))

    def feasible(self, options: tuple[int, ...]) -> bool:
        """Check both shared budgets using integer arithmetic."""
        return all(self.remaining(options, budget) >= 0 for budget in self.budgets)

    def canonical(self, options: tuple[int, ...]) -> tuple[int, ...]:
        """Encode feasible one-hot choices followed by canonical slack."""
        return tuple(int(k == option) for option in options for k in range(self.choices)) + tuple(
            bit for budget in self.budgets
            for bit in budget.encode_slack(self.remaining(options, budget))
        )


def _finite_float(value: Fraction, label: str) -> float:
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError(f"{label} exceeds float64") from error


class _DenseEncodingError(ValueError):
    """A dense matrix would exceed capacity or lose significant coefficients."""


def _round_coefficient(
    penalty: int, soft: Fraction, multiplicity: int,
) -> tuple[float, Fraction]:
    value = penalty + soft
    try:
        rounded = float(value)
        rounded_penalty = float(penalty)
    except OverflowError as error:
        raise _DenseEncodingError("QUBO coefficients exceed float64") from error
    if (soft and rounded == rounded_penalty) or (value and not rounded):
        raise _DenseEncodingError("QUBO precision loss: a nonzero coefficient disappears")
    return rounded, multiplicity * abs(Fraction(rounded) - value)


def _rounding_bound(error: Fraction, magnitude: Fraction, terms: int, label: str) -> float:
    # Two successive dot products and the subtraction/addition of the offset.
    gamma = Fraction(2 * terms + 6, (1 << 53) - (2 * terms + 6))
    bound = error + magnitude * gamma + Fraction(2 * terms + 6, 1 << 1074)
    if bound >= Fraction(1, 2):
        raise _DenseEncodingError(f"{label} rounding bound reaches half the feasibility gap")
    return math.nextafter(float(bound), math.inf)


def _penalties(domain: _Domain) -> Iterable[tuple[tuple[tuple[int, int], ...], int]]:
    for start in range(0, domain.stats.sensitivities.size, domain.choices):
        yield tuple((start + k, 1) for k in range(domain.choices)), 1
    for budget in domain.budgets:
        coefficients = [(index, v) for index, v in enumerate(budget.coefficients) if v]
        coefficients.extend(enumerate(budget.slack_weights, budget.slack_slice.start))
        yield tuple(coefficients), budget.target


def _check_dense_capacity(size: int, max_bytes: int) -> None:
    needed = 8 * (size**2 + (size + 1)**2)
    if needed > max_bytes:
        raise _DenseEncodingError(
            f"Dense QUBO and Ising matrices need {needed} bytes, limit is {max_bytes}"
        )


def _dense_qubo(domain: _Domain, max_bytes: int) -> QUBOProblem:
    size = domain.variables
    _check_dense_capacity(size, max_bytes)
    # Index active penalty rows by variable. Accumulate one matrix row in Python
    # integers before converting, keeping temporary storage linear in matrix size.
    active: list[list[tuple[tuple[tuple[int, int], ...], int, int, int]]] = [
        [] for _ in range(size)
    ]
    constant = 0
    for coefficients, target in _penalties(domain):
        constant += _PENALTY * target**2
        for position, (index, coefficient) in enumerate(coefficients):
            active[index].append((coefficients, position, coefficient, target))
    matrix = np.zeros((size, size))
    constant_float, error = _round_coefficient(constant, Fraction(0), 1)
    magnitude = abs(Fraction(constant_float))
    for row, penalties in enumerate(active):
        integer_row: dict[int, int] = {}
        for coefficients, position, value, target in penalties:
            for col, other in coefficients[position:]:
                integer_row[col] = integer_row.get(col, 0) + _PENALTY * value * other
            integer_row[row] -= 2 * _PENALTY * target * value
        soft_row = {}
        if row < domain.stats.sensitivities.size:
            soft_row = dict(domain.objective.soft_row(*divmod(row, domain.choices)))
        for col in integer_row.keys() | soft_row.keys():
            multiplicity = 1 if row == col else 2
            coefficient, loss = _round_coefficient(integer_row.get(col, 0),
                                                   soft_row.get(col, Fraction(0)), multiplicity)
            matrix[row, col] = matrix[col, row] = coefficient
            error += loss
            magnitude += multiplicity * abs(Fraction(coefficient))
    bound = _rounding_bound(error, magnitude, size, "QUBO")
    slices = tuple(slice(i, i + domain.choices)
                   for i in range(0, domain.stats.sensitivities.size, domain.choices))
    return QUBOProblem(matrix, constant_float, slices, domain.budgets,
                       domain.objective.scale_exponent, bound)


def _ising_from_qubo(problem: QUBOProblem) -> IsingProblem:
    matrix = problem.Q
    size = len(matrix)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        ising, offset = _kaiwu_compat.qubo_matrix_to_ising_matrix(matrix)
    if ising.shape != (size + 1, size + 1) or (
        not np.isfinite(ising).all() or not math.isfinite(offset)
    ):
        raise _DenseEncodingError("SDK Ising conversion returned invalid coefficients")
    peak = float(np.max(np.abs(ising)))
    scale = math.ldexp(1.0, math.frexp(peak)[1] - 1) if peak > 1.0 else 1.0
    with np.errstate(under="ignore"):
        submitted = ising / scale
        restored = submitted * scale
    if not np.array_equal(ising, restored):
        raise _DenseEncodingError("Ising submission scaling loses coefficient precision")

    error, expected_offset = Fraction(problem.rounding_error_bound), Fraction(0)
    magnitude = abs(Fraction(problem.constant)) + abs(Fraction(float(offset)))
    for row in range(size):
        diagonal = Fraction(float(matrix[row, row]))
        expected_offset += diagonal / 2
        reference = -sum((Fraction(float(value)) for value in matrix[row]), Fraction(0)) / 4
        for col in range(row, size + 1):
            expected = reference if col == size else Fraction(0)
            if row < col < size:
                entry = Fraction(float(matrix[row, col]))
                expected = -entry / 4
                expected_offset += entry / 2
            for value in (ising[row, col], ising[col, row])[:1 if col == row else 2]:
                if expected and not value:
                    raise _DenseEncodingError(
                        "Ising precision loss: a nonzero coefficient disappears"
                    )
                actual = Fraction(float(value))
                error += abs(actual - expected)
                magnitude += abs(actual)
    tail = Fraction(float(ising[-1, -1]))
    error += abs(Fraction(float(offset)) - expected_offset) + abs(tail)
    magnitude += abs(tail)
    bound = _rounding_bound(error, magnitude, size + 1, "Ising")
    return IsingProblem(ising, float(offset), scale, bound)


def _exact(domain: _Domain) -> tuple[int, ...]:
    if domain.choices == 1:
        return (0,) * len(domain.stats.signatures)
    best = (0,) * len(domain.stats.signatures)
    key = domain.objective.score(best), best
    stack: list[tuple[int, ...]] = [()]
    while stack:
        options = stack.pop()
        if len(options) == len(best):
            key = min(key, (domain.objective.score(options), options))
        else:
            for choice in range(domain.choices - 1, -1, -1):
                proposal = (*options, choice)
                if domain.feasible(proposal):
                    stack.append(proposal)
    return key[1]


def _anneal(domain: _Domain, config: QQuantConfig) -> tuple[int, ...]:
    options = (0,) * len(domain.stats.signatures)
    if domain.choices == 1:
        return options
    rng = np.random.default_rng(config.seed)
    score = domain.objective.score(options)
    best = score, options
    for step in range(config.sa_steps):
        index = int(rng.integers(len(options)))
        choice = int(rng.integers(domain.choices - 1))
        choice += int(choice >= options[index])
        proposal = (*options[:index], choice, *options[index + 1:])
        if not domain.feasible(proposal):
            continue
        proposed_score = domain.objective.score(proposal)
        difference = (proposed_score - score) / domain.objective.denominator
        temperature = 10.0 ** (-3 * step / max(1, config.sa_steps - 1))
        if difference <= 0 or rng.random() < math.exp(-difference / temperature):
            options, score = proposal, proposed_score
            best = min(best, (score, options))
    return best[1]


def _repair(domain: _Domain) -> tuple[int, ...]:
    options = (0,) * len(domain.stats.signatures)
    while True:
        best = domain.objective.score(options), options
        for layer, current in enumerate(options):
            for k in range(current + 1, domain.choices):
                proposal = (*options[:layer], k, *options[layer + 1:])
                if domain.feasible(proposal):
                    score = domain.objective.score(proposal)
                    if score < best[0] or (score == best[0] and proposal < best[1]):
                        best = score, proposal
        if best[1] == options:
            return options
        options = best[1]


@dataclass(frozen=True)
class _Sample:
    """A decoded row with its original integer penalties and violations."""

    spins: tuple[int, ...]
    options: tuple[int, ...]
    violations: SampleViolations
    energy: int


def _decode(row: NDArray[np.generic], domain: _Domain) -> _Sample:
    binary = tuple(int(v) for v in row[:-1] == row[-1])
    width = domain.choices
    stats = domain.stats
    rows = tuple(binary[i:i + width] for i in range(0, stats.sensitivities.size, width))
    counts = tuple(map(sum, rows))
    failures = tuple(name for name, count in zip(stats.layer_names, counts) if count != 1)
    memory = 8 * stats.fixed_bytes + sum(
        cost * bit for costs, options in zip(stats.memory_costs, rows)
        for cost, bit in zip(costs, options)
    )
    bops = sum(cost * bit for costs, options in zip(stats.bops_costs or (), rows)
               for cost, bit in zip(costs, options))
    violations = SampleViolations(
        failures,
        0 if domain.memory_limit is None else max(0, memory - domain.memory_limit),
        0 if domain.bops_limit is None else max(0, bops - domain.bops_limit),
    )
    penalty = sum((count - 1)**2 for count in counts)
    for budget in domain.budgets:
        residual = sum(a * x for a, x in zip(budget.coefficients, binary))
        residual += sum(w * y for w, y in zip(budget.slack_weights, binary[budget.slack_slice]))
        penalty += (residual - budget.target)**2
    energy = (domain.objective.score_binary(binary)
              + _PENALTY * penalty * domain.objective.denominator)
    return _Sample(tuple(map(int, row)), tuple(row.index(1) if 1 in row else 0 for row in rows),
                   violations, energy)


@dataclass(frozen=True)
class _Solution:
    """Selected choices and external diagnostics, when applicable."""

    options: tuple[int, ...]
    solver: str
    repaired: bool = False
    sample_index: int | None = None
    raw_spins: tuple[int, ...] | None = None
    violations: tuple[SampleViolations, ...] = ()
    fallback_reason: str | None = None


def _pick_external(samples: object, domain: _Domain) -> _Solution:
    try:
        if isinstance(samples, (tuple, list)):
            original = np.asarray(samples, dtype=object)
            if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                   for v in original.flat):
                raise ValueError("External spins must be real numbers")
        spins = np.asarray(samples)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Malformed external spin output") from error
    if spins.ndim == 1:
        spins = spins.reshape(1, -1)
    if (
        spins.ndim != 2 or spins.shape[0] == 0 or spins.shape[1] != domain.variables + 1
        or spins.dtype.kind not in "iuf" or not np.all((spins == 1) | (spins == -1))
    ):
        raise ValueError(f"Malformed external spin output: expected real ±1 rows of length "
                         f"{domain.variables + 1}")
    decoded = tuple(_decode(row, domain) for row in spins)
    empty = SampleViolations((), 0, 0)
    feasible = [(domain.objective.score(row.options), row.options, i)
                for i, row in enumerate(decoded) if row.violations == empty]
    if feasible:
        _, options, index = min(feasible)
    else:
        index = min(range(len(decoded)), key=lambda i: decoded[i].energy)
        options = _repair(domain)
    return _Solution(options, "external", not feasible, index, decoded[index].spins,
                     tuple(row.violations for row in decoded))


class QQuantAllocator:
    """Estimate sensitivities, encode an Ising problem, and allocate layer precision."""

    def __init__(self, sampler: _Solver | Callable[[FloatMatrix], object] | None = None,
                 config: QQuantConfig | None = None) -> None:
        self.config = config if config is not None else QQuantConfig()
        self.sampler = sampler

    def estimate_sensitivity(
        self, model: nn.Module, calibration_inputs: Iterable[Batch] | Tensor | None = None,
        *, macs_per_sample: Mapping[str, int] | None = None,
    ) -> SensitivityStats:
        """Estimate local errors and count selected-layer costs for one inference sample."""
        config = self.config
        layers = _discover(model, config.layer_names)
        fixed = _fixed_bytes(model, layers, config.granularity)
        correlation = config.correlation_matrix
        if correlation is not None:
            correlation = _correlation(correlation, len(layers))
        needs_coupling = config.coupling_weight and correlation is None
        needs_activations = config.sensitivity == "activation_mse"
        if calibration_inputs is None and (needs_activations or needs_coupling):
            raise ValueError("Activation sensitivity and measured coupling require calibration")
        calibration = None
        if calibration_inputs is not None:
            calibration = _Calibration(layers, config)
            batches = calibration_inputs
            if isinstance(calibration_inputs, Tensor):
                batches = (calibration_inputs,)
            calibration.collect(model, layers, batches)
        macs, activations = _workload(layers, config, calibration, macs_per_sample)
        if correlation is None:
            correlation = (
                calibration.correlation() if calibration else np.zeros((len(layers), len(layers)))
            )
        errors = (calibration.sensitivity() if calibration and calibration.use_activations
                  else _weight_sensitivity(layers, config))
        memory = tuple(tuple(layer.weight.numel() * k for k in config.bit_widths)
                       for layer in layers.values())
        bops = None if macs is None else tuple(
            tuple(count * activation * k for k in config.bit_widths)
            for count, activation in zip(macs, activations)
        )
        return SensitivityStats(
            _signatures(layers, config.granularity), tuple(config.bit_widths),
            errors, correlation, memory, fixed, macs, activations, bops,
            calibration.batches if calibration else 0, calibration.samples if calibration else 0,
            tuple(calibration.elements) if calibration else (),
        )

    def _domain(self, stats: SensitivityStats) -> _Domain:
        config = self.config
        if tuple(config.bit_widths) != stats.bit_widths:
            raise ValueError("Sensitivity bit_widths do not match the allocator configuration")
        memory_limit = config.memory_budget_bits
        if config.memory_budget_bytes is not None:
            memory_limit = 8 * config.memory_budget_bytes
        if config.bops_budget is not None and stats.bops_costs is None:
            raise ValueError("BOPs budget requires macs_per_sample")
        start = stats.sensitivities.size
        budgets = []
        for name, unit, limit, fixed, costs in (
            ("memory", "bits", memory_limit, 8 * stats.fixed_bytes, stats.memory_costs),
            ("bops", "BOPs", config.bops_budget, 0, stats.bops_costs),
        ):
            if limit is not None and costs is not None:
                budget = _reduce_budget(name, unit, limit, fixed, costs, start)
                if budget is not None:
                    budgets.append(budget)
                    start = budget.slack_slice.stop
        return _Domain(stats, _Objective.from_stats(stats, config.coupling_weight), tuple(budgets),
                       memory_limit, config.bops_budget)

    def build_qubo_matrix(self, stats: SensitivityStats) -> QUBOProblem:
        """Build Q, its constant, one-hot slices, and reduced budget metadata."""
        return _dense_qubo(self._domain(stats), self.config.max_matrix_bytes)

    def build_ising_matrix(self, problem: QUBOProblem) -> IsingProblem:
        """Convert symmetric Q through the Kaiwu SDK compatibility layer."""
        matrix = problem.Q
        if matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Q must be a nonempty square matrix")
        _check_dense_capacity(len(matrix), self.config.max_matrix_bytes)
        if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
            raise ValueError("Q must be finite and symmetric")
        return _ising_from_qubo(problem)

    def _solve(self, domain: _Domain) -> tuple[_Solution, float]:
        solver = self.config.solver
        fallback = None
        if self.sampler is not None:
            try:
                return self._solve_external(domain)
            except _DenseEncodingError as error:
                if solver != "auto":
                    raise
                fallback = str(error)
        if solver == "external":
            raise ValueError("The external solver requires a sampler")
        if solver == "auto":
            solver = ("exact" if domain.choices ** len(domain.stats.signatures) <= _EXACT_LIMIT
                      else "local_sa")
        start = perf_counter()
        options = _exact(domain) if solver == "exact" else _anneal(domain, self.config)
        return _Solution(options, solver, fallback_reason=fallback), perf_counter() - start

    def _solve_external(self, domain: _Domain) -> tuple[_Solution, float]:
        problem = _dense_qubo(domain, self.config.max_matrix_bytes)
        matrix = self.build_ising_matrix(problem).submission_matrix
        solve = getattr(self.sampler, "solve", None)
        if not callable(solve):
            solve = self.sampler
        if not callable(solve):
            raise ValueError("External sampler must be callable or provide solve(J)")
        start = perf_counter()
        try:
            with usage_stats.kpp_caller_context("qquant"):
                samples = solve(matrix)
        except Exception as error:
            raise RuntimeError("External QQuant sampler failed") from error
        elapsed = perf_counter() - start
        return _pick_external(samples, domain), elapsed

    def allocate(
        self, model: nn.Module, calibration_inputs: Iterable[Batch] | Tensor | None = None,
        *, macs_per_sample: Mapping[str, int] | None = None,
    ) -> QQuantResult:
        """Allocate under both budgets and report costs without modifying the model."""
        stats = self.estimate_sensitivity(
            model, calibration_inputs, macs_per_sample=macs_per_sample
        )
        domain = self._domain(stats)
        solution, elapsed = self._solve(domain)
        options = solution.options
        code_bits = sum(row[k] for row, k in zip(stats.memory_costs, options))
        bops = None if stats.bops_costs is None else sum(
            row[k] for row, k in zip(stats.bops_costs, options)
        )
        score = domain.objective.score(options)
        memory_left = (None if domain.memory_limit is None
                       else domain.memory_limit - 8 * stats.fixed_bytes - code_bits)
        bops_left = None if domain.bops_limit is None or bops is None else domain.bops_limit - bops
        return QQuantResult(
            stats, tuple(stats.bit_widths[k] for k in options),
            _finite_float(Fraction(score, 1 << domain.objective.unit_bits), "QQuant objective"),
            score / domain.objective.denominator, domain.objective.scale_exponent,
            code_bits, stats.fixed_bytes, stats.fixed_bytes + (code_bits + 7) // 8, bops,
            memory_left, bops_left, domain.canonical(options), solution.solver,
            solution.solver == "exact", elapsed, solution.repaired, solution.sample_index,
            solution.raw_spins, solution.violations, solution.fallback_reason,
        )


def _copy_model(model: nn.Module) -> nn.Module:
    # Copy the cached weights as leaves. The copied hooks recompute them from
    # the copied parameters on the next forward pass.
    memo = {}
    for layer in model.modules():
        if _has_weight_pre_hook(layer):
            weight = getattr(layer, "weight", None)
            if isinstance(weight, Tensor) and not weight.is_leaf:
                memo[id(weight)] = weight.detach().clone()
    return deepcopy(model, memo)


def apply_mixed_precision_quantization(
    model: nn.Module, result: QQuantResult, *, inplace: bool = False,
) -> nn.Module:
    """Write dequantized weights using a verified allocation.

    Return an independent model by default. In-place writes retain the original
    parameter objects and require weights created outside inference mode.
    Biases, dtype, device, gradients, and training flags are preserved in both modes.
    """
    layers = _discover(model, result.layer_names)
    granularity = result.stats.signatures[0].granularity
    if _signatures(layers, granularity) != result.stats.signatures:
        raise ValueError("Model layer signatures do not match the QQuant allocation")
    if _fixed_bytes(model, layers, granularity) != result.fixed_bytes:
        raise ValueError("Model fixed bytes do not match the QQuant allocation")
    widths = tuple(_integer(bits, "assigned bit_width", 1) for bits in result.bit_widths)
    if len(widths) != len(layers) or any(bits not in result.stats.bit_widths for bits in widths):
        raise ValueError("Assigned bit_widths do not match the QQuant candidates and layer count")
    if inplace:
        for name, layer in layers.items():
            if layer.weight.is_inference():
                raise ValueError(f"Cannot quantize layer {name!r} inference weight in place")
    reconstructed = [
        _quantize(layer.weight, bits, granularity)[0]
        for layer, bits in zip(layers.values(), widths)
    ]
    target = model if inplace else _copy_model(model)
    with torch.no_grad():
        if not inplace:
            # nn.Parameter.__deepcopy__ copies data and requires_grad, but no .grad.
            for source, copied in zip(model.parameters(), target.parameters()):
                if source.grad is not None:
                    copied.grad = source.grad.detach().clone()
        for name, weight in zip(layers, reconstructed):
            target.get_submodule(name).weight.copy_(weight)
    return target
