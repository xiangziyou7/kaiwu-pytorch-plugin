# -*- coding: utf-8 -*-
# Copyright (C) 2022-2026 Beijing QBoson Quantum Technology Co., Ltd.
#
# SPDX-License-Identifier: Apache-2.0
"""Compare weight precisions on an offline CPU classifier for sklearn digits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import Tensor, nn

from kaiwu.torch_plugin import (
    QQuantAllocator,
    QQuantConfig,
    QQuantResult,
    apply_mixed_precision_quantization,
)
from kaiwu.torch_plugin.qquant import _quantize


@dataclass(frozen=True)
class Measurement:
    """Record a measured test-set count and accountable inference costs."""

    name: str
    widths: tuple[int, ...]
    correct: int
    total: int
    macs: int
    bops: int
    storage_bytes: int
    parameter_bytes: int


def _pack_codes(groups: Iterable[tuple[Tensor, int]]) -> bytes:
    """Pack codes LSB-first, leaving padding only at the end of the stream."""
    output = bytearray()
    accumulator = occupied = 0
    for codes, bits in groups:
        mask = (1 << bits) - 1
        for code in codes.flatten().tolist():
            accumulator |= (code & mask) << occupied
            occupied += bits
            while occupied >= 8:
                output.append(accumulator & 255)
                accumulator >>= 8
                occupied -= 8
    if occupied:
        output.append(accumulator)
    return bytes(output)


def _packed_size(model: nn.Module, allocation: QQuantResult) -> int:
    """Construct the code stream and the scale and bias byte payload for this model."""
    codes = []
    scales = bytearray()
    weights = set()
    for signature, bits in zip(allocation.stats.signatures, allocation.bit_widths):
        weight = model.get_submodule(signature.name).weight
        weights.add(id(weight))
        _, integers, amplitudes = _quantize(weight, bits, signature.granularity)
        codes.append((integers, bits))
        scales.extend(amplitudes.numpy().astype("<f8", copy=False).tobytes())
    bypass = b"".join(parameter.detach().numpy().tobytes()
                      for parameter in model.parameters() if id(parameter) not in weights)
    return len(_pack_codes(codes)) + len(scales) + len(bypass)


def _fit(inputs: Tensor, labels: Tensor) -> nn.Module:
    """Train the CPU classifier with deterministic initialization and batch order."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = nn.Sequential(
            nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 10)
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
        for _ in range(24):
            for batch in torch.randperm(len(inputs)).split(128):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(inputs[batch]), labels[batch])
                loss.backward()
                optimizer.step()
        return model.eval()


@torch.no_grad()
def _top1(model: nn.Module, inputs: Tensor, labels: Tensor) -> tuple[int, int]:
    """Measure top-1 as an integer count on the supplied independent test set."""
    return int((model(inputs).argmax(dim=1) == labels).sum()), labels.numel()


def _parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def compare() -> tuple[tuple[Measurement, ...], int, int]:
    """Train once, calibrate the allocation, and evaluate all three models."""
    features, labels = load_digits(return_X_y=True)
    train_calib, test = train_test_split(
        range(len(labels)), test_size=0.20, random_state=17, stratify=labels
    )
    train, calib = train_test_split(
        train_calib, test_size=0.25, random_state=17, stratify=labels[train_calib]
    )
    inputs = torch.tensor(features / 16, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)
    model = _fit(inputs[train], targets[train])
    calibration = inputs[calib].split(64)
    test_inputs, test_labels = inputs[test], targets[test]

    # Both caps allow one W4 upgrade on the last layer above uniform W2.
    memory_budget, bops_budget = 2_244, 322_560
    config = QQuantConfig(
        sensitivity="activation_mse", coupling_weight=0.01,
        memory_budget_bytes=memory_budget, bops_budget=bops_budget,
    )
    uniform = QQuantAllocator(config=replace(config, bit_widths=(2,))).allocate(model, calibration)
    assert uniform.macs_per_sample is not None and uniform.bops is not None
    macs = sum(uniform.macs_per_sample)
    params = _parameter_bytes(model)
    fp_bops = sum(count * activation * 32
                  for count, activation in zip(uniform.macs_per_sample, uniform.stats.activation_bits))
    baseline = Measurement("FP32", (32,) * len(uniform.layer_names),
                           *_top1(model, test_inputs, test_labels), macs, fp_bops, params, params)

    mixed = QQuantAllocator(config=config).allocate(model, calibration)
    measurements = [baseline]
    for label, allocation in (("Uniform W2", uniform), ("QQuant", mixed)):
        quantized = apply_mixed_precision_quantization(model, allocation)
        packed = _packed_size(model, allocation)
        assert packed == allocation.packed_bytes and allocation.bops is not None
        assert packed <= memory_budget and allocation.bops <= bops_budget
        measurements.append(Measurement(
            label, allocation.bit_widths, *_top1(quantized, test_inputs, test_labels),
            macs, allocation.bops, packed, _parameter_bytes(quantized),
        ))
    return tuple(measurements), memory_budget, bops_budget


def main() -> None:
    """Print measured top-1, packed weight storage, and target MAC/BOP costs."""
    torch.set_num_threads(2)
    rows, memory, bops = compare()
    baseline, uniform, mixed = rows
    print(f"Digits CPU | activation cost assumption A32 | packed budget {memory} bytes | "
          f"BOP budget {bops:,}/sample")
    print("FP32 is an above-budget reference. Uniform W2 and QQuant share both caps.")
    for row in rows:
        accuracy = 100 * row.correct / row.total
        delta = accuracy - 100 * baseline.correct / baseline.total
        print(f"{row.name:10} W{row.widths} top-1 {row.correct}/{row.total} "
              f"= {accuracy:.2f}% ({delta:+.2f} pp) | MACs {row.macs:,}/sample | "
              f"BOPs {row.bops:,}/sample ({baseline.bops / row.bops:.2f}x vs FP32) | "
              f"stored {row.storage_bytes:,} B ({baseline.storage_bytes / row.storage_bytes:.2f}x) | "
              f"PyTorch parameter bytes {row.parameter_bytes:,}")
    gain = 100 * (mixed.correct / mixed.total - uniform.correct / uniform.total)
    print(f"QQuant vs Uniform W2 under the same caps: {gain:+.2f} pp")


if __name__ == "__main__":
    main()
