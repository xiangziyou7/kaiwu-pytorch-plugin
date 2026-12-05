# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Offline acceptance of the QQuant API, encoding, calibration, and example."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
import math
from pathlib import Path
import runpy
from unittest.mock import Mock

import kaiwu
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize, prune

import kaiwu.torch_plugin as plugin
from kaiwu.torch_plugin import QQuantAllocator, QQuantConfig, apply_mixed_precision_quantization
from kaiwu.torch_plugin import qquant as qq


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example/qquant_mixed_precision.py"


def _linear(values, dtype=torch.float64):
    weight = torch.tensor(values, dtype=dtype)
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return layer


def _two_layers():
    return nn.Sequential(_linear([[1, 0.25], [0.5, 0.875]]), _linear([[1, 0.375]]))


def _toy(**settings):
    options = dict(bit_widths=(2, 4), granularity="per_tensor", activation_bits=1,
                   correlation_matrix=np.zeros((2, 2)))
    allocator = QQuantAllocator(config=QQuantConfig(**(options | settings)))
    model = _two_layers()
    stats = allocator.estimate_sensitivity(model, macs_per_sample={"0": 2, "1": 4})
    stats = replace(stats, sensitivities=np.array([[0.375, 0.125], [0.25, 0.0625]]))
    return allocator, model, stats


@pytest.fixture
def dual():
    """Two active budgets with truncated weights and signed coupling."""
    allocator, _, stats = _toy(memory_budget_bits=151, bops_budget=21, coupling_weight=0.5)
    stats = replace(stats, coupling=np.array([[0.0, -0.5], [-0.5, 0.0]]))
    return allocator, stats, allocator.build_qubo_matrix(stats)


def _soft(stats, coupling_weight, x):
    widths = stats.bit_widths
    linear = math.fsum(stats.sensitivities[i, k] * x[i, k]
                       for i, k in np.ndindex(x.shape))
    coupling = math.fsum(
        coupling_weight * stats.coupling[i, j] * math.ldexp(1, 2 - widths[k] - widths[m])
        * x[i, k] * x[j, m]
        for i in range(len(x)) for j in range(i + 1, len(x))
        for k in range(len(widths)) for m in range(len(widths))
    )
    return linear + coupling


def _scalar_energy(allocator, stats, problem, z):
    x = z[:stats.sensitivities.size].reshape(stats.sensitivities.shape)
    penalty = sum((int(sum(row)) - 1)**2 for row in x)
    for budget in problem.budgets:
        residual = sum(a * int(b) for a, b in zip(budget.coefficients, x.flat))
        residual += sum(a * int(b) for a, b in zip(budget.slack_weights, z[budget.slack_slice]))
        penalty += (residual - budget.target)**2
    return math.ldexp(_soft(stats, allocator.config.coupling_weight, x), -problem.scale_exponent) + 2 * penalty


def _spins(bits, reference=1):
    return reference * np.array([*(2 * int(bit) - 1 for bit in bits), 1])


def _use_stats(monkeypatch, allocator, stats):
    monkeypatch.setattr(allocator, "estimate_sensitivity", lambda *_args, **_kwargs: stats)


# 01–10: API, defaults, validated counts, and root layer.
def test_public_api():
    for name in ("QQuantConfig", "QQuantResult", "QQuantAllocator",
                 "apply_mixed_precision_quantization"):
        assert name in plugin.__all__
        assert getattr(plugin, name) is getattr(qq, name)


def test_defaults():
    config = QQuantConfig()
    assert config.bit_widths == (2, 4, 8)
    assert (config.granularity, config.sensitivity) == ("per_channel", "weight_mse")
    assert (config.coupling_weight, config.solver, config.seed, config.sa_steps) == (0, "auto", 0, 2000)


def test_widths_sorted_and_unique():
    assert QQuantConfig(bit_widths=[8, np.int8(2), 4]).bit_widths == (2, 4, 8)
    for invalid in ((), (4, 4), (0,), (17,)):
        with pytest.raises(ValueError, match="bit_widths"):
            QQuantConfig(bit_widths=invalid)


@pytest.mark.parametrize("bits", [8, 1])
def test_single_candidate(bits):
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(bits,))).allocate(_two_layers())
    assert result.bit_widths == (bits, bits)
    assert result.binary_solution == (1, 1)
    assert result.optimal


@pytest.mark.parametrize("value", [True, np.float64(2)])
def test_boolean_and_float_counts(value):
    for key in ("bops_budget", "memory_budget_bits", "seed", "activation_bits"):
        with pytest.raises(ValueError, match=key):
            QQuantConfig(**{key: value})


def test_nonfinite_and_negative_config():
    for value in (math.nan, math.inf, -1):
        with pytest.raises(ValueError, match="coupling_weight"):
            QQuantConfig(coupling_weight=value)
    with pytest.raises(ValueError, match="bops_budget"):
        QQuantConfig(bops_budget=-1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        QQuantConfig(memory_budget_bits=0, memory_budget_bytes=0)


@pytest.mark.parametrize("value", [np.float32(0.5), np.float16(0.25)])
def test_coupling_accepts_numpy_narrow_floats_without_warnings(value):
    config = QQuantConfig(coupling_weight=value)
    assert type(config.coupling_weight) is float and config.coupling_weight == float(value)


@pytest.mark.parametrize("value", [np.float32(np.inf), np.bool_(True), 1j, "0.5", 10**400])
def test_coupling_rejects_invalid_scalar_conversions(value):
    with pytest.raises(ValueError, match="coupling_weight"):
        QQuantConfig(coupling_weight=value)


def test_coupling_rejects_float64_underflow():
    with pytest.raises(ValueError, match="representable in float64"):
        QQuantConfig(coupling_weight=Fraction(1, 10**400))


def test_no_budget_baseline_and_root_layer():
    allocator, model, stats = _toy()
    assert not allocator.build_qubo_matrix(stats).budgets
    result = allocator.allocate(model)
    assert result.memory_remaining_bits is None and result.bops_remaining is None
    model = _linear([[0.25, 1.0]])
    result = QQuantAllocator().allocate(model)
    assert result.layer_names == ("",)
    assert apply_mixed_precision_quantization(model, result) is not model


# 11–20: Objective, penalties, gauge, and actual SDK convention.
def test_every_binary_state_matches_scalar_equation(dual):
    allocator, stats, problem = dual
    energies = []
    for z in map(np.array, product((0, 1), repeat=len(problem.Q))):
        expected = _scalar_energy(allocator, stats, problem, z)
        assert problem.constant + z @ problem.Q @ z == pytest.approx(expected, abs=1e-12)
        energies.append((expected, tuple(z)))
    best = min(energies)[0]
    for energy, bits in energies:
        if energy == best:
            assert [sum(bits[layer]) for layer in problem.layer_slices] == [1, 1]
            for budget in problem.budgets:
                assert (sum(a * b for a, b in zip(budget.coefficients, bits))
                        + sum(a * b for a, b in zip(budget.slack_weights, bits[budget.slack_slice]))
                        == budget.target)


def test_symmetric_qubo_counts_soft_pair_once():
    allocator, _, stats = _toy(coupling_weight=1)
    stats = replace(stats, coupling=np.array([[0, 0.5], [0.5, 0]]))
    problem = allocator.build_qubo_matrix(stats)
    assert np.array_equal(problem.Q, problem.Q.T)
    assert 2 * problem.Q[0, 2] == math.ldexp(0.125, -problem.scale_exponent)
    assert problem.Q[0, 1] == 2


@pytest.mark.parametrize("first", [(0, 0), (1, 1)], ids=["missing", "multiple"])
def test_one_hot_penalty_and_constant(first, dual):
    allocator, _, stats = _toy()
    stats = replace(stats, sensitivities=np.zeros((2, 2)))
    problem = allocator.build_qubo_matrix(stats)
    z = np.array([*first, 0, 1])
    assert problem.constant == 4
    assert problem.constant + z @ problem.Q @ z == 2
    assert dual[2].constant == 4 + 2 * sum(b.target**2 for b in dual[2].budgets)


@pytest.mark.parametrize("gauge", [-1, 1])
def test_all_spin_states_match_sdk_hamiltonian(dual, gauge):
    allocator, stats, problem = dual
    ising = allocator.build_ising_matrix(problem)
    sdk_matrix, sdk_offset = qq._kaiwu_compat.qubo_matrix_to_ising_matrix(problem.Q)
    np.testing.assert_array_equal(ising.J, sdk_matrix)
    assert ising.offset == sdk_offset
    for state in product((0, 1), repeat=len(problem.Q)):
        spin = _spins(state, gauge)
        assert tuple(spin[:-1] == spin[-1]) == state
        expected = _scalar_energy(allocator, stats, problem, np.array(state))
        assert problem.constant + ising.offset - spin @ ising.J @ spin == pytest.approx(expected)
        assert problem.constant + ising.offset + kaiwu.common.hamiltonian(
            ising.J, spin.reshape(1, -1)
        )[0] == pytest.approx(expected)


def test_submission_scale_restores_energy(dual):
    allocator, _, problem = dual
    problem = replace(problem, Q=16 * problem.Q, constant=16 * problem.constant)
    ising = allocator.build_ising_matrix(problem)
    assert ising.submission_scale > 1
    np.testing.assert_array_equal(ising.submission_matrix * ising.submission_scale, ising.J)
    spin = _spins([1] * len(problem.Q))
    assert (ising.submission_scale * (spin @ ising.submission_matrix @ spin)
            == spin @ ising.J @ spin)
    zero = allocator.build_ising_matrix(qq.QUBOProblem(np.zeros((1, 1)), 0, (), (), 0, 0))
    assert zero.submission_scale == 1


def test_signed_correlation_validation():
    assert QQuantConfig(correlation_matrix=[[0, -1], [-1, 0]]).correlation_matrix[0, 1] == -1
    for invalid in ([[0, 0.5], [0.25, 0]], [[1]], [[0, 2], [2, 0]], [[math.nan]]):
        with pytest.raises(ValueError, match="correlation_matrix"):
            QQuantConfig(correlation_matrix=invalid)
    with pytest.raises(ValueError, match="require calibration"):
        QQuantAllocator(config=QQuantConfig(coupling_weight=1)).allocate(_two_layers())


def test_coupling_changes_joint_solution(monkeypatch):
    independent, model, stats = _toy()
    coupled, _, _ = _toy(coupling_weight=4)
    stats = replace(stats, coupling=np.array([[0, -1], [-1, 0]]))
    for allocator in (independent, coupled):
        _use_stats(monkeypatch, allocator, stats)
    assert independent.allocate(model).bit_widths == (4, 4)
    assert coupled.allocate(model).bit_widths == (2, 2)


# 21–30: Each budget, their intersection, baselines, GCD, and slack.
@pytest.mark.parametrize("budget,expected", [({"memory_budget_bits": 144}, (2, 4)),
                                             ({"bops_budget": 16}, (4, 2))])
def test_single_budget_excludes_distinct_choice(monkeypatch, budget, expected):
    allocator, model, stats = _toy(**budget)
    _use_stats(monkeypatch, allocator, stats)
    assert allocator.allocate(model).bit_widths == expected


def test_dual_budgets_intersect(monkeypatch):
    allocator, model, stats = _toy(memory_budget_bits=144, bops_budget=16)
    _use_stats(monkeypatch, allocator, stats)
    result = allocator.allocate(model)
    assert result.bit_widths == (2, 2)
    assert (result.memory_remaining_bits, result.bops_remaining) == (4, 4)


@pytest.mark.parametrize("budget,minimum", [("memory_budget_bits", 140), ("bops_budget", 12)])
def test_minimum_budget_rejects_before_solving(monkeypatch, budget, minimum):
    allocator, model, stats = _toy(**{budget: minimum - 1})
    _use_stats(monkeypatch, allocator, stats)
    sampler = Mock(side_effect=AssertionError("must not be called"))
    allocator.sampler = sampler
    with pytest.raises(ValueError, match=f"below minimum {minimum}"):
        allocator.allocate(model)
    sampler.assert_not_called()
    exact, _, _ = _toy(**{budget: minimum})
    _use_stats(monkeypatch, exact, stats)
    assert exact.allocate(model).bit_widths == (2, 2)


def test_redundant_budgets_have_no_slack():
    allocator, _, stats = _toy(memory_budget_bits=152, bops_budget=24)
    assert allocator.build_qubo_matrix(stats).budgets == ()


def test_budget_gcd_rounds_down():
    allocator, _, stats = _toy(memory_budget_bits=147)
    budget, = allocator.build_qubo_matrix(stats).budgets
    assert budget.unit == "bits"
    assert (budget.gcd, budget.target, budget.coefficients) == (4, 1, (0, 2, 0, 1))


def test_zero_slack_preserves_equality():
    allocator, _, stats = _toy(memory_budget_bits=143)
    budget, = allocator.build_qubo_matrix(stats).budgets
    assert budget.target == 0 and budget.slack_weights == ()
    assert budget.slack_slice.start == budget.slack_slice.stop
    assert budget.encode_slack(0) == ()


def test_truncated_slack_full_coverage_and_canonical_duplicates():
    for threshold in range(32):
        weights = qq._slack_weights(threshold)
        choices = list(product((0, 1), repeat=len(weights)))
        subset_sums = [sum(a * b for a, b in zip(row, weights)) for row in choices]
        assert len(weights) == threshold.bit_length()
        assert set(subset_sums) == set(range(threshold + 1))
        budget = qq.BudgetConstraint("memory", "bits", 1, threshold, (), weights, slice(0, len(weights)))
        for value in range(threshold + 1):
            encoded = budget.encode_slack(value)
            assert sum(a * b for a, b in zip(encoded, weights)) == value
            if weights and value >= weights[-1]:
                assert encoded[-1] == 1


def test_feasible_strictly_below_budgets_has_zero_penalty(dual, monkeypatch):
    allocator, stats, problem = dual
    _use_stats(monkeypatch, allocator, stats)
    result = allocator.allocate(_two_layers())
    z = np.array(result.binary_solution)
    assert result.memory_remaining_bits > 0 and result.bops_remaining > 0
    assert problem.constant + z @ problem.Q @ z == pytest.approx(result.energy)


# 31–40: Workload accounting, packing, large integers, and matrix preflight.
def test_linear_multiple_positions():
    stats = QQuantAllocator().estimate_sensitivity(nn.Linear(7, 3), torch.ones(5, 4, 7))
    assert stats.macs_per_sample == (4 * 7 * 3,)
    assert stats.calibration_elements == (5 * 4 * 3,)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_conv_output_geometry_and_groups(groups):
    conv = nn.Conv2d(4, 8, (3, 2), stride=(2, 1), padding=(2, 1), dilation=(2, 2), groups=groups)
    x = torch.ones(2, 4, 9, 7)
    expected = 5 * 7 * 8 * (4 // groups) * 3 * 2
    assert QQuantAllocator().estimate_sensitivity(conv, x).macs_per_sample == (expected,)


class _Repeated(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = _linear([[1, 0.25], [0.5, 1]])
        self.alias = self.shared

    def forward(self, inputs):
        return self.alias(self.shared(inputs))


def test_repeated_layer_counts_macs_twice_weights_once():
    stats = QQuantAllocator().estimate_sensitivity(_Repeated(), torch.ones(3, 2, dtype=torch.float64))
    assert stats.layer_names == ("shared",)
    assert stats.macs_per_sample == (8,)
    assert stats.memory_costs == ((8, 16, 32),)


def test_explicit_macs_and_measured_workload_agree():
    allocator = QQuantAllocator(config=QQuantConfig(bops_budget=100_000))
    model = nn.Linear(3, 2)
    explicit = allocator.estimate_sensitivity(model, macs_per_sample={"": np.int64(30)})
    measured = allocator.estimate_sensitivity(model, [{"input": torch.ones(4, 5, 3)}])
    assert explicit.macs_per_sample == measured.macs_per_sample == (30,)
    assert explicit.bops_costs == measured.bops_costs
    with pytest.raises(ValueError, match="missing calibration"):
        allocator.estimate_sensitivity(model)


def test_dynamic_calibration_needs_explicit_workload_for_bops():
    model = nn.Linear(2, 2)
    batches = (torch.ones(2, 2, 2), torch.ones(1, 3, 2))
    allocator = QQuantAllocator(config=QQuantConfig(bops_budget=9999))
    with pytest.raises(ValueError, match="dynamic calibration workload"):
        allocator.allocate(model, batches)
    assert allocator.allocate(model, batches, macs_per_sample={"": 20}).macs_per_sample == (20,)


def test_bit_stream_crosses_layer_boundary_and_pads_only_at_end():
    example = runpy.run_path(str(EXAMPLE))
    buffer = example["_pack_codes"]([(torch.tensor([-1]), 3), (torch.tensor([1, -1]), 3)])
    assert buffer == bytes((0xCF, 1))
    model = nn.Sequential(_linear([[1]]), _linear([[1, 1]]))
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(3,), memory_budget_bytes=18)).allocate(model)
    assert (result.codes_bits, result.fixed_bytes, result.packed_bytes) == (9, 16, 18)


def test_scale_bias_and_unique_bypass_storage():
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 2))
    model.register_parameter("bias_alias", model[1].bias)
    config = QQuantConfig(layer_names=("0",))
    result = QQuantAllocator(config=config).allocate(model)
    assert result.fixed_bytes == 16 + 8 + 16 + 8
    assert result.layer_names == ("0",)


def test_bops_cost_exceeds_uint64_without_wrap():
    scalar = np.uint64(2**64 - 1)
    allocator = QQuantAllocator(config=QQuantConfig(
        bit_widths=(16,), activation_bits=32, bops_budget=int(scalar) * 512,
    ))
    result = allocator.allocate(nn.Linear(1, 1), macs_per_sample={"": scalar})
    assert result.bops == (2**64 - 1) * 32 * 16
    assert result.bops_remaining == 0


def test_dense_capacity_and_precision_can_fail_while_auto_solves(monkeypatch):
    allocator, model, stats = _toy(max_matrix_bytes=10)
    _use_stats(monkeypatch, allocator, stats)
    with pytest.raises(ValueError, match="Dense QUBO"):
        allocator.build_qubo_matrix(stats)
    assert allocator.allocate(model).optimal
    sampler = Mock(spec=lambda matrix: matrix)
    allocator.sampler = sampler
    result = allocator.allocate(model)
    assert result.optimal and "Dense QUBO" in result.fallback_reason
    sampler.assert_not_called()
    required = QQuantAllocator(sampler, replace(allocator.config, solver="external"))
    _use_stats(monkeypatch, required, stats)
    with pytest.raises(ValueError, match="Dense QUBO"):
        required.allocate(model)
    sampler.assert_not_called()
    large, _, stats = _toy(bops_budget=10**18)
    stats = replace(stats, bops_costs=((1, 10**18 + 1), (1, 2)))
    _use_stats(monkeypatch, large, stats)
    with pytest.raises(ValueError, match="precision loss|rounding bound"):
        large.build_qubo_matrix(stats)
    assert large.allocate(model).bit_widths == (2, 4)


# 41–50: Native discovery and guarded parameter registration.
def test_nested_layers_preserve_model_order():
    model = nn.Sequential(nn.ReLU(), nn.Sequential(nn.Linear(2, 2), nn.ReLU()), nn.Linear(2, 1))
    stats = QQuantAllocator(config=QQuantConfig(layer_names=("2", "1.0"))).estimate_sensitivity(model)
    assert stats.layer_names == ("1.0", "2")


def test_empty_model_and_empty_weights():
    with pytest.raises(ValueError, match="no supported"):
        QQuantAllocator().allocate(nn.Sequential(nn.ReLU()))
    with pytest.warns(UserWarning, match="zero-element"):
        linear = nn.Linear(0, 2)
    with pytest.raises(ValueError, match="nonempty weight"):
        QQuantAllocator().allocate(linear)


def test_explicit_unsupported_target():
    with pytest.raises(ValueError, match="layer '0'.*unsupported"):
        QQuantAllocator(config=QQuantConfig(layer_names=("0",))).allocate(nn.Sequential(nn.ReLU()))


def test_uninitialized_lazy_weight():
    with pytest.raises(ValueError, match="uninitialized"):
        QQuantAllocator().allocate(nn.LazyLinear(2))


def test_modern_parametrization_is_rejected_before_reading_effective_weight():
    class Transform(nn.Module):
        def forward(self, value):
            pytest.fail("effective weight was evaluated")

    layer = nn.Linear(2, 2)
    parametrize.register_parametrization(layer, "weight", Transform(), unsafe=True)
    with pytest.raises(ValueError, match="parametrized"):
        QQuantAllocator().allocate(layer)


def test_legacy_weight_norm_is_rejected():
    with pytest.warns(FutureWarning, match="weight_norm"):
        layer = nn.utils.weight_norm(nn.Linear(2, 2))
    with pytest.raises(ValueError, match="weight-normalized"):
        QQuantAllocator().allocate(layer)


def test_pruning_is_rejected():
    with pytest.raises(ValueError, match="pruned"):
        QQuantAllocator().allocate(prune.l1_unstructured(nn.Linear(2, 2), "weight", amount=1))


def test_distinct_parameters_sharing_storage_are_rejected():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[1].weight = nn.Parameter(model[0].weight.detach().view(2, 2))
    with pytest.raises(ValueError, match="shares storage"):
        QQuantAllocator().allocate(model)


@pytest.mark.parametrize("strides", [(1, 0), (1, 1)])
def test_internal_weight_overlap_rejected_on_allocation_and_apply(strides):
    model = _two_layers()
    allocator = QQuantAllocator(config=QQuantConfig(bit_widths=(2,)))
    result = allocator.allocate(model)
    backing = torch.tensor([1, 0.75, 3], dtype=torch.float64)
    model[0].weight = nn.Parameter(backing.as_strided((2, 2), strides))
    original = backing.clone()
    with pytest.raises(ValueError, match="overlapping storage"):
        allocator.allocate(model)
    with pytest.raises(ValueError, match="overlapping storage"):
        apply_mixed_precision_quantization(model, result, inplace=True)
    torch.testing.assert_close(backing, original, rtol=0, atol=0)


@pytest.mark.parametrize("view", [
    pytest.param(lambda data: data.reshape(2, 4).T, id="transpose"),
    pytest.param(lambda data: data.reshape(2, 4)[:, ::2], id="slice"),
    pytest.param(lambda data: data.as_strided((3, 2), (2, 3)), id="interleaved"),
])
def test_non_overlapping_weight_views_can_be_applied_in_place(view):
    weight = view(torch.linspace(0.2, 1, 8))
    model = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    model.weight = nn.Parameter(weight)
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(2,))).allocate(model)
    expected = qq._quantize(weight.contiguous(), 2, "per_channel")[0]
    assert apply_mixed_precision_quantization(model, result, inplace=True) is model
    assert model.weight.stride() == weight.stride()
    torch.testing.assert_close(model.weight, expected)


@pytest.mark.parametrize("other_is_target", [True, False])
def test_overlapping_numpy_storage_slices_are_rejected(other_is_target):
    backing = np.arange(6, dtype=np.float32)
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[0].weight = nn.Parameter(torch.from_numpy(backing[:4]).reshape(2, 2))
    model[1].weight = nn.Parameter(torch.from_numpy(backing[2:]).reshape(2, 2))
    allocator = QQuantAllocator(config=QQuantConfig(
        layer_names=None if other_is_target else ("0",),
    ))
    with pytest.raises(ValueError, match="shares storage"):
        allocator.allocate(model)


@pytest.mark.parametrize("sparse", [False, True])
def test_overlapping_registered_buffer_rejected_before_write(sparse):
    model = _two_layers()
    allocator = QQuantAllocator(config=QQuantConfig(bit_widths=(2,)))
    result = allocator.allocate(model)
    backing = model[0].weight.detach().numpy().reshape(-1)
    alias = torch.from_numpy(backing[1:])
    if sparse:
        alias = torch.sparse_coo_tensor(torch.tensor([[0, 1, 2]]), alias, (3,), check_invariants=True)
    model[1].register_buffer("weight_alias", alias, persistent=False)
    original = backing.copy()
    with pytest.raises(ValueError, match="shares storage.*weight_alias"):
        allocator.allocate(model)
    with pytest.raises(ValueError, match="shares storage.*weight_alias"):
        apply_mixed_precision_quantization(model, result, inplace=True)
    np.testing.assert_array_equal(backing, original)


def test_disjoint_views_of_same_storage_preserve_bypass_accounting():
    backing = torch.arange(1., 9.)
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
    model[0].weight = nn.Parameter(backing[:4].reshape(2, 2))
    model[1].weight = nn.Parameter(backing[4:].reshape(2, 2))
    model.register_buffer("bypass_view", backing[4:])
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(2,), layer_names=("0",))).allocate(model)
    assert result.fixed_bytes == 2 * 8 + backing.untyped_storage().nbytes()
    original = backing[4:].clone()
    apply_mixed_precision_quantization(model, result, inplace=True)
    torch.testing.assert_close(model[1].weight.flatten(), original, rtol=0, atol=0)


def test_complex_parameter_is_rejected():
    with pytest.raises(ValueError, match="real floating-point"):
        QQuantAllocator().allocate(nn.Linear(2, 2, dtype=torch.complex64))


def test_nonfinite_weights_and_biases_are_rejected():
    for name, value in (("weight", math.nan), ("bias", math.inf)):
        layer = nn.Linear(2, 2)
        with torch.no_grad():
            getattr(layer, name).fill_(value)
        with pytest.raises(ValueError, match=f"{name} contains non-finite"):
            QQuantAllocator().allocate(layer)


# 51–60: Codebooks, written dtype, and local activation errors.
@pytest.mark.parametrize("granularity,expected", [
    ("per_tensor", [[0, 0], [4, 4]]), ("per_channel", [[1, 1], [4, 4]]),
])
def test_per_tensor_and_output_channel_codebooks(granularity, expected):
    layer = _linear([[1, 0.75], [4, 3]])
    estimate, codes, peaks = qq._quantize(layer.weight, 2, granularity)
    assert estimate.tolist() == expected
    assert codes.shape == estimate.shape
    assert peaks.numel() == (2 if granularity == "per_channel" else 1)


def test_round_ties_to_even():
    _, codes, _ = qq._quantize(_linear([[6, 1, 3, 5, -1, -3, -5]]).weight, 3, "per_tensor")
    assert codes.tolist() == [[3, 0, 2, 2, 0, -2, -2]]


def test_binary_zero_is_positive_and_amplitude_does_not_overflow():
    layer = _linear([[-1.6e308, 0, 1.6e308]])
    estimate, codes, peaks = qq._quantize(layer.weight, 1, "per_tensor")
    assert estimate.tolist()[0] == pytest.approx([-1.0666666666666666e308,
                                                  1.0666666666666666e308, 1.0666666666666666e308])
    assert codes.tolist() == [[0, 1, 1]] and torch.isfinite(peaks).all()


def test_zero_groups_are_finite_for_signed_and_binary_codes():
    for bits in (1, 2, 16):
        estimate, _, scales = qq._quantize(_linear([[0, 0], [0, 1]]).weight, bits, "per_channel")
        assert not estimate[0].count_nonzero() and not scales[0].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sensitivity_uses_actual_writeback_dtype(dtype):
    layer = _linear([[0.37, -0.19, 0.71]], dtype)
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(3,))).allocate(layer)
    quantized = apply_mixed_precision_quantization(layer, result)
    delta = quantized.weight.double() - layer.weight.double()
    assert quantized.weight.dtype is dtype
    assert result.sensitivities[0, 0] == pytest.approx(delta.square().mean().item(), abs=1e-15)


def test_data_free_never_calls_forward(monkeypatch):
    layer = nn.Linear(2, 2)
    monkeypatch.setattr(layer, "forward", Mock(side_effect=AssertionError("unexpected forward")))
    assert QQuantAllocator().allocate(layer).optimal
    layer.forward.assert_not_called()


def test_calibration_error_matches_independent_conv_forward_difference():
    layer = nn.Conv2d(2, 2, 3, padding=2, padding_mode="reflect", groups=2, dtype=torch.float64)
    inputs = torch.arange(2 * 2 * 6 * 6, dtype=torch.float64).reshape(2, 2, 6, 6) / 128
    allocator = QQuantAllocator(config=QQuantConfig(sensitivity="activation_mse", bit_widths=(2,)))
    result = allocator.allocate(layer, inputs)
    quantized = apply_mixed_precision_quantization(layer, result)
    delta = quantized(inputs) - layer(inputs)
    assert result.sensitivities[0, 0] == pytest.approx(delta.square().mean().item(), abs=1e-14)


def test_unequal_batches_weight_each_output_element():
    layer = _linear([[1, 0.25]])
    first = torch.tensor([[[1., 1.]]], dtype=torch.float64)
    second = torch.full((3, 4, 2), 2.0, dtype=torch.float64)
    allocator = QQuantAllocator(config=QQuantConfig(sensitivity="activation_mse", bit_widths=(2,)))
    stats = allocator.estimate_sensitivity(layer, [first, second])
    assert stats.calibration_elements == (13,)
    assert stats.sensitivities[0, 0] == pytest.approx((0.25**2 + 12 * 0.5**2) / 13)


def test_single_pass_iterable_and_unexecuted_layer():
    class Inputs:
        consumed = 0

        def __iter__(self):
            self.consumed += 1
            assert self.consumed == 1
            yield torch.ones(2, 2)

    model = nn.Linear(2, 2)
    batches = Inputs()
    stats = QQuantAllocator().estimate_sensitivity(model, batches)
    assert (stats.calibration_batches, stats.calibration_samples, batches.consumed) == (1, 2, 1)
    model.add_module("unused", nn.Linear(2, 2))
    with pytest.raises(ValueError, match="'unused'.*was not executed"):
        QQuantAllocator().estimate_sensitivity(model, Inputs())
    with pytest.raises(ValueError, match="empty"):
        QQuantAllocator().estimate_sensitivity(nn.Linear(2, 2), [])


# 61–70: Coupling, hook lifecycle, application, and measured example.
def test_adjacent_runtime_calls_merge_both_directions_across_shapes():
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = _linear([[1, 0.25]])
            self.second = _linear([[1, 0.5], [0.25, 1]])
            self.third = _linear([[0.5, 1]])

        def forward(self, x):
            self.first(x)
            self.second(x[:, None, :].expand(-1, 3, -1))
            self.first(x)
            return self.third(x)

    batch = torch.tensor([[1., 1.], [2., 2.], [4., 4.]], dtype=torch.float64)
    config = QQuantConfig(bit_widths=(2,), coupling_weight=1)
    stats = QQuantAllocator(config=config).estimate_sensitivity(Branch(), batch)
    np.testing.assert_allclose(stats.coupling, [[0, 1, 1], [1, 0, 0], [1, 0, 0]], atol=1e-15)
    assert stats.macs_per_sample == (4, 12, 2)


def test_constant_or_single_pair_has_zero_correlation():
    for rows in ([[1, 2]], [[1, 2], [1, 4]]):
        edge = qq._Covariance()
        edge.add(np.array(rows, dtype=float))
        assert edge.correlation() == 0


@pytest.mark.parametrize("split", [(2, 7), (1, 3, 4, 10)])
def test_chan_covariance_matches_centered_two_pass_high_offset(split):
    offset = math.ldexp(1, 500)
    unit = math.ulp(offset)
    coordinates = np.array([[i, 2 * i + (i % 3)] for i in range(12)], dtype=np.float64)
    values = offset + unit * coordinates
    oracle = np.corrcoef(coordinates.T)[0, 1]
    edge = qq._Covariance()
    for chunk in np.split(values, split):
        edge.add(chunk)
    assert edge.correlation() == pytest.approx(oracle, abs=1e-15)


def test_inplace_relu_does_not_corrupt_local_statistics():
    model = nn.Sequential(_linear([[1, 0.25], [0.25, 1]]), nn.ReLU(), _linear([[0.5, 1]]))
    inplace = deepcopy(model)
    inplace[1].inplace = True
    x = torch.tensor([[1., -4.], [-2., -1.], [4., 2.]], dtype=torch.float64)
    allocator = QQuantAllocator(config=QQuantConfig(sensitivity="activation_mse"))
    a, b = (allocator.estimate_sensitivity(item, x) for item in (model, inplace))
    np.testing.assert_array_equal(a.sensitivities, b.sensitivities)
    np.testing.assert_array_equal(a.coupling, b.coupling)


def test_hook_cleanup_restores_mixed_modes_after_failed_forward(monkeypatch):
    model = _two_layers().train()
    model[1].eval()
    modes = [m.training for m in model.modules()]

    def fail(_):
        raise RuntimeError("failed during forward")

    monkeypatch.setattr(model[1], "forward", fail)
    with pytest.raises(RuntimeError, match="failed during forward"):
        QQuantAllocator().estimate_sensitivity(model, torch.ones(2, 2, dtype=torch.float64))
    assert [m.training for m in model.modules()] == modes
    assert all(not m._forward_hooks for m in model.modules())


def test_apply_preserves_parameter_mode_device_bias_and_gradient():
    model = nn.Linear(3, 2)
    model.eval()
    model.bias.requires_grad_(False)
    model(torch.ones(1, 3)).sum().backward()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    grad = model.weight.grad.clone()
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(2,))).allocate(model)
    quantized = apply_mixed_precision_quantization(model, result)
    assert quantized is not model and quantized.weight is not model.weight
    assert quantized.weight.device == model.weight.device
    assert not quantized.training and not quantized.bias.requires_grad
    torch.testing.assert_close(quantized.weight.grad, grad)
    assert quantized.weight.grad is not model.weight.grad
    torch.testing.assert_close(quantized.bias, before["bias"])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    parameter = model.weight
    assert apply_mixed_precision_quantization(model, result, inplace=True) is model
    assert model.weight is parameter and not torch.equal(model.weight, before["weight"])


def test_apply_preflight_rejects_signature_and_assignment_mismatches():
    model = _two_layers()
    allocator = QQuantAllocator()
    result = allocator.allocate(model)
    original = model[0].weight.clone()
    wrong = _two_layers()
    wrong[1] = nn.Linear(2, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="signatures"):
        apply_mixed_precision_quantization(wrong, result, inplace=True)
    with pytest.raises(ValueError, match="Assigned"):
        apply_mixed_precision_quantization(model, replace(result, bit_widths=(2, 16)), inplace=True)
    torch.testing.assert_close(model[0].weight, original)
    conv = nn.Conv2d(2, 2, 2)
    allocation = allocator.allocate(conv)
    with pytest.raises(ValueError, match="signatures"):
        apply_mixed_precision_quantization(nn.Conv2d(2, 2, 2, stride=2), allocation)


def test_apply_rejects_inference_weight_inplace_before_writing_any_layer():
    model = _two_layers()
    allocator = QQuantAllocator(config=QQuantConfig(bit_widths=(2,)))
    with torch.inference_mode():
        model[1].weight = nn.Parameter(model[1].weight.clone())
    assert model[1].weight.is_inference() and model[1].weight.requires_grad
    result = allocator.allocate(model)
    originals = [layer.weight.detach().clone() for layer in model]
    with pytest.raises(ValueError, match="layer '1'.*inference"):
        apply_mixed_precision_quantization(model, result, inplace=True)
    copied = apply_mixed_precision_quantization(model, result)
    assert not copied[1].weight.is_inference()
    for layer, original in zip(model, originals):
        torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)
    assert not torch.equal(copied[0].weight, originals[0])


@pytest.mark.parametrize("inplace", [False, True])
def test_apply_rejects_bypass_parameter_added_after_allocation(inplace):
    model = _two_layers()
    config = QQuantConfig(bit_widths=(2,), memory_budget_bytes=26)
    result = QQuantAllocator(config=config).allocate(model)
    model.register_parameter("new_bypass", nn.Parameter(torch.ones(4)))
    original = model[0].weight.detach().clone()
    with pytest.raises(ValueError, match="fixed bytes"):
        apply_mixed_precision_quantization(model, result, inplace=inplace)
    torch.testing.assert_close(model[0].weight, original, rtol=0, atol=0)


@pytest.mark.parametrize("transform", ["prune", "weight_norm"])
def test_apply_copies_unselected_weight_pre_hooks_without_mutating_source(transform):
    model = nn.Sequential(_linear([[1, 0.25], [0, 1]]), _linear([[1, 0.5]]))
    bypass = model[1]
    if transform == "prune":
        prune.l1_unstructured(bypass, "weight", amount=1)
    else:
        with pytest.warns(FutureWarning, match="weight_norm"):
            nn.utils.weight_norm(bypass)
    weight = bypass.weight
    assert not weight.is_leaf
    allocation = QQuantAllocator(config=QQuantConfig(bit_widths=(2,), layer_names=("0",))).allocate(model)
    copied = apply_mixed_precision_quantization(model, allocation)
    assert bypass.weight is weight
    assert copied[1].weight is not weight
    torch.testing.assert_close(copied[1].weight, weight)
    assert not torch.equal(copied[0].weight, model[0].weight)
    inputs = torch.ones(1, 2, dtype=torch.float64)
    torch.testing.assert_close(copied[1](inputs), bypass(inputs))
    copied[1](inputs).sum().backward()
    for (name, source), (copied_name, target) in zip(
        bypass.named_parameters(), copied[1].named_parameters()
    ):
        assert name == copied_name and source is not target
        assert source.grad is None and target.grad is not None
    for name, source in bypass.named_buffers():
        target = copied[1].get_buffer(name)
        assert source is not target
        torch.testing.assert_close(target, source)


def test_example_packed_payload_size_and_compression_are_reproducible():
    pack = runpy.run_path(str(EXAMPLE))["_packed_size"]
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    result = QQuantAllocator(config=QQuantConfig(bit_widths=(3,))).allocate(model)
    actual = pack(model, result)
    assert actual == 3 * 8 + 3 * 4 + 3 == result.packed_bytes
    assert sum(p.numel() * p.element_size() for p in model.parameters()) / actual == 44 / 39


def test_digits_outputs_real_accuracy_on_one_held_out_split(monkeypatch):
    compare = runpy.run_path(str(EXAMPLE))["compare"]
    top1 = compare.__globals__["_top1"]
    observed = []

    def record(model, inputs, labels):
        correct, total = top1(model, inputs, labels)
        assert correct == int((model(inputs).detach().argmax(1) == labels).count_nonzero())
        observed.append((inputs, labels))
        return correct, total

    monkeypatch.setitem(compare.__globals__, "_top1", record)
    measurements, memory, bops = compare()
    assert len(observed) == 3 and all(x is observed[0][0] and y is observed[0][1] for x, y in observed)
    assert all(row.total == 360 and row.macs == 4464 and 0 < row.correct <= row.total
               for row in measurements)
    fp32, uniform, mixed = measurements
    assert (memory, bops) == (2244, 322560)
    assert fp32.storage_bytes > memory and fp32.bops > bops
    assert uniform.widths == (2, 2, 2) and mixed.widths == (2, 2, 4)
    assert uniform.storage_bytes <= memory and uniform.bops <= bops
    assert (mixed.storage_bytes, mixed.bops) == (2160, 301056)
    assert mixed.storage_bytes <= memory and mixed.bops <= bops
    assert mixed.correct - uniform.correct >= 18  # At least five percentage points.


# 71–80: External path, independent solver oracles, licenses, AST, and lint.
@pytest.mark.parametrize("as_object", [False, True])
def test_external_sampler_interface_context_and_timing(monkeypatch, as_object):
    allocator, model, stats = _toy()
    _use_stats(monkeypatch, allocator, stats)
    events = []

    @contextmanager
    def context(source):
        events.append(source)
        yield
        events.append("exit")

    def sample(matrix):
        assert matrix.shape == (5, 5) and events == ["qquant"]
        return _spins([0, 1, 0, 1])

    class Solver:
        solve = staticmethod(sample)

        def __call__(self, _):
            pytest.fail("solve should take precedence")

    allocator.sampler = Solver() if as_object else sample
    monkeypatch.setattr(qq.usage_stats, "kpp_caller_context", context)
    result = allocator.allocate(model)
    assert (result.bit_widths, result.solver, result.optimal) == ((4, 4), "external", False)
    assert events == ["qquant", "exit"] and result.solve_seconds >= 0


def test_external_negative_reference_best_row_last(monkeypatch):
    allocator, model, stats = _toy()
    _use_stats(monkeypatch, allocator, stats)
    rows = np.array([_spins([1, 0, 1, 0]), _spins([0, 1, 0, 1], -1)])
    allocator.sampler = lambda _: rows
    result = allocator.allocate(model)
    assert result.raw_sample_index == 1
    assert result.raw_spins == tuple(rows[-1])
    assert result.bit_widths == (4, 4)


def test_malformed_external_spins_and_sampler_errors(monkeypatch):
    allocator, model, stats = _toy()
    _use_stats(monkeypatch, allocator, stats)
    for reply in ([], np.empty((0, 5)), np.ones((5, 1)), np.ones(5, dtype=bool),
                  np.ones(5, dtype=complex), [-1, 1, 0, 1, -1], [1, True, 1, 1, 1],
                  [1, 1, 1, 1, math.nan]):
        allocator.sampler = lambda _, value=reply: value
        with pytest.raises(ValueError, match="Malformed"):
            allocator.allocate(model)
    allocator.sampler = Mock(side_effect=OSError("sampler unavailable"))
    allocator.sampler.solve.side_effect = OSError("sampler unavailable")
    with pytest.raises(RuntimeError, match="sampler failed") as caught:
        allocator.allocate(model)
    assert isinstance(caught.value.__cause__, OSError)


def test_external_rebuilds_slack_and_repairs_only_infeasible_rows(monkeypatch, dual):
    allocator, stats, problem = dual
    _use_stats(monkeypatch, allocator, stats)
    base = allocator.allocate(_two_layers())
    malformed_slack = [*base.binary_solution[:4], *([0] * (len(problem.Q) - 4))]
    bad = _spins([0, 1, 0, 1] + [1] * (len(problem.Q) - 4))
    missed = _spins([0, 0, 1, 1] + [1] * (len(problem.Q) - 4))
    allocator.sampler = lambda _: np.array([bad, _spins(malformed_slack)])
    clean = allocator.allocate(_two_layers())
    assert clean.binary_solution == base.binary_solution != tuple(malformed_slack)
    assert not clean.repaired and clean.raw_sample_index == 1
    assert clean.sample_violations[0].memory_excess_bits == 1
    assert clean.sample_violations[0].bops_excess == 3
    allocator.sampler = lambda _: np.array([missed, bad])
    repaired = allocator.allocate(_two_layers())
    assert repaired.repaired
    assert repaired.sample_violations[0].one_hot_layers == ("0", "1")
    assert repaired.memory_remaining_bits >= 0 and repaired.bops_remaining >= 0
    min_widths = np.array([[1, 0], [1, 0]])
    assert repaired.objective < _soft(stats, allocator.config.coupling_weight, min_widths)


def test_exact_vs_independent_feasible_enumeration(monkeypatch):
    allocator, model, stats = _toy(
        bit_widths=(2, 4, 8), solver="exact", memory_budget_bits=155, bops_budget=27, coupling_weight=0.5,
    )
    stats = replace(stats, sensitivities=np.array([[1, 0.1, 0.01], [0.5, 0.2, 0.025]]),
                    coupling=np.array([[0, 0.5], [0.5, 0]]))
    _use_stats(monkeypatch, allocator, stats)
    feasible = []
    for bits in product(stats.bit_widths, repeat=2):
        if 128 + 4 * bits[0] + 2 * bits[1] <= 155 and 2 * bits[0] + 4 * bits[1] <= 27:
            x = np.array([[selected == k for k in stats.bit_widths] for selected in bits])
            feasible.append((_soft(stats, 0.5, x), bits))
    result = allocator.allocate(model)
    expected_value, expected_bits = min(feasible)
    assert result.bit_widths == expected_bits
    assert result.objective == pytest.approx(expected_value, abs=1e-15)
    assert result.optimal


def test_local_sa_seed_isolation_feasibility_and_auto_threshold(monkeypatch):
    allocator, model, stats = _toy(solver="local_sa", seed=11, memory_budget_bits=148, bops_budget=20)
    _use_stats(monkeypatch, allocator, stats)
    before = np.random.get_state()
    torch_before = torch.random.get_rng_state()
    first, second = (allocator.allocate(model) for _ in range(2))
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert torch.equal(torch_before, torch.random.get_rng_state())
    assert first.bit_widths == second.bit_widths
    assert first.objective == second.objective
    assert not first.optimal and first.memory_remaining_bits >= 0 and first.bops_remaining >= 0
    assert QQuantAllocator(config=QQuantConfig(bit_widths=(2, 4))).allocate(
        nn.Sequential(*(nn.Linear(1, 1) for _ in range(16)))
    ).solver == "exact"
    assert QQuantAllocator(config=QQuantConfig(bit_widths=(2, 4), sa_steps=8)).allocate(
        nn.Sequential(*(nn.Linear(1, 1) for _ in range(17)))
    ).solver == "local_sa"


def test_numpy_two_numeric_limits_surface_as_specific_errors():
    allocator, _, stats = _toy()
    near = replace(stats, sensitivities=np.array([[math.ulp(0.0), 1], [1, 1]]))
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="precision loss"):
            allocator.build_qubo_matrix(near)
        config = QQuantConfig(bit_widths=(np.int8(2), np.uint16(8)), memory_budget_bytes=np.uint8(200))
        result = QQuantAllocator(config=config).allocate(nn.Linear(1, 1))
        assert result.memory_remaining_bits == 1600 - 8 * result.fixed_bytes - result.codes_bits
    with pytest.raises(ValueError, match="outside float64"):
        QQuantAllocator(config=QQuantConfig(bit_widths=(2,))).allocate(_linear([[1e308, 0.4e308]]))


def test_offline_paths_never_initialize_license(monkeypatch):
    import kaiwu.license as sdk_license

    blocked = Mock(side_effect=AssertionError("license required unexpectedly"))
    monkeypatch.setattr(sdk_license, "init", blocked)
    if hasattr(sdk_license, "ensure_license"):
        monkeypatch.setattr(sdk_license, "ensure_license", blocked)
    allocator = QQuantAllocator()
    model = _two_layers()
    assert allocator.allocate(model).optimal
    problem = allocator.build_qubo_matrix(allocator.estimate_sensitivity(model))
    assert allocator.build_ising_matrix(problem).J.shape == (7, 7)
    blocked.assert_not_called()


def test_python_310_ast_and_repo_lint_entry_point():
    paths = (
        ROOT / "src/kaiwu/torch_plugin/qquant.py", ROOT / "src/kaiwu/torch_plugin/__init__.py",
        EXAMPLE, Path(__file__),
    )
    for path in paths:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path), feature_version=(3, 10))
    assert "pylint==4.1.4" in (ROOT / "requirements/devel.txt").read_text(encoding="utf-8")
    assert "python -m pylint src/" in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
