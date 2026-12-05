# QQuant mixed-precision weight allocation

QQuant selects one weight bit width per native PyTorch `Linear` or `Conv2d`
layer. It minimizes a local reconstruction objective under shared packed
weight memory and bit-operation (BOP) limits. The exact and simulated
annealing solvers run offline on CPU without a Kaiwu license. A configured
Kaiwu SDK optimizer can solve the same allocation as an Ising problem.

## Allocate and apply

```python
import torch
from torch import nn
from kaiwu.torch_plugin import (
    QQuantAllocator,
    QQuantConfig,
    apply_mixed_precision_quantization,
)

model = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 4))
calibration = [torch.ones(8, 16), torch.eye(16)]
allocator = QQuantAllocator(config=QQuantConfig(
    bit_widths=(2, 4, 8),
    sensitivity="activation_mse",
    coupling_weight=0.01,
    memory_budget_bytes=224,
    bops_budget=8_192,
    activation_bits=8,
))
result = allocator.allocate(model, calibration)
quantized = apply_mixed_precision_quantization(model, result)
print(dict(zip(result.layer_names, result.bit_widths)))
print(result.packed_bytes, result.bops, result.optimal)
```

Calibration batches are input tensors, positional tensor collections, or
keyword-to-tensor mappings. Batches have a leading sample axis. The allocator
measures MACs for the executed workload and counts repeated layer calls. Supply
`macs_per_sample={"0": 128, "2": 32}` to target a fixed workload separately
from variable-shape calibration. Set `layer_names` to select a subset. A root
affine layer is named `""`. Without calibration, `weight_mse` uses the weights
alone and a BOP budget requires an explicit MAC table.

`apply_mixed_precision_quantization` returns a copy by default. It writes
dequantized weights in their original dtype. The example constructs an
independent packed byte payload from the integer codes and scales. A configured
activation bit width such as A8 affects the BOP calculation.

## Objective and costs

For layer $i$ and candidate width $b_k$, $x_{ik}$ is the binary selection and
$d_k=2^{1-b_k}$. The objective includes sensitivity $s_{ik}$ and an optional
coupling $C_{ij}$ between layers.

```{math}
F(x) = \sum_{i,k}s_{ik}x_{ik}
       + \lambda\sum_{i<j}\sum_{k,m} C_{ij}d_k d_m x_{ik}x_{jm},
\qquad \sum_k x_{ik}=1.
```

Per-channel quantization groups each output channel, and per-tensor
quantization uses a single group. For $b\ge2$, the signed code range is
$[-q,q]$ with $q=2^{b-1}-1$. A group uses maximum absolute weight as its
amplitude $r$. It rounds $qW/r$ to nearest even and reconstructs each code
as $(\mathrm{code}/q)r$. For $b=1$, the codebook is plus or minus the mean
absolute weight, with zero mapped to the positive code. An all-zero group
reconstructs to zero.

`weight_mse` uses squared weight reconstruction error. `activation_mse`
evaluates the bias-free layer operator on the actual calibration input with
$\widehat W-W$ as the weight, then averages squared output error over all
output elements. By default, calibrated coupling is the absolute correlation
of the per-sample RMS errors at the lowest candidate width between adjacent
target layers in the execution trace. Chan's covariance merge combines
batches. Supply `correlation_matrix` for a signed, symmetric, zero-diagonal
matrix in discovered layer order.

| Quantity | Calculation |
| --- | --- |
| Weight code bits | $\sum_{i,k}\operatorname{numel}(W_i)b_kx_{ik}$ |
| Fixed bytes | Eight bytes per amplitude plus unique bias and bypass parameter storage |
| Packed bytes | Fixed bytes plus the code bits rounded up once to whole bytes |
| BOPs per sample | $\sum_{i,k}\mathrm{MAC}_i a_i b_k x_{ik}$ with activation width $a_i$ |

A byte budget $T$ is equivalent to the bit limit $8T$. Use one of
`memory_budget_bits` and `memory_budget_bytes`. A bit budget limits code bits
plus the fixed storage in bits, before end padding. BOPs cover the selected
affine multiply-accumulate operations. They model an arithmetic workload.
The PyTorch model still executes floating-point operators.

## QUBO and solvers

For each budget, subtract fixed overhead and the sum of the per-layer minimum
costs, and denote the remainder by $R$. Divide the per-choice cost increments
by their greatest common divisor $g$, yielding integer coefficients $a$ and
target $t=\lfloor R/g\rfloor$. A negative remainder is infeasible. A budget
that covers all choices is redundant. The remaining budget uses its own
binary slack vector $y$ with weights $w$. The last weight is truncated so
the representable slack spans precisely $0$ through $t$.

```{math}
E(z) = c + z^\mathsf{T}Qz
     = F(x)/D + 2\sum_i\left(\sum_kx_{ik}-1\right)^2
       + 2\sum_r\left(a_r\cdot x + w_r\cdot y_r-t_r\right)^2 .
```

Here $D$ is a power of two at least as large as the sum of the absolute
coefficients of $F$, or $1$ when $F=0$. The normalized objective varies by at
most one across binary states. A constraint breach costs at least two, so
every global minimum is feasible. The compatibility layer converts the
symmetric QUBO to the SDK convention $E=c+\mathrm{offset}-\sigma^\mathsf{T}J\sigma$.
The last spin $g$ is a reference, with $z_j=(1+\sigma_jg)/2$. If $J$ is scaled
for submission, the returned factor restores the original Ising energy.

The default `auto` solver enumerates feasible assignments for up to 65,536
combinations and uses seeded local annealing for larger problems. `optimal`
indicates proof for this reconstruction objective. To use an external
optimizer, pass `sampler=` to `QQuantAllocator`. QQuant accepts
`solve(J)` or a callable and expects one or more real spin rows, each with
the reference spin last. It checks both budgets on decoded choices,
recomputes slack, and repairs from the minimum widths when every decoded
choice is infeasible. For inspection, call `estimate_sensitivity`, then
`build_qubo_matrix` and `build_ising_matrix`. The dense matrix path checks
memory and coefficient precision before submission.
If those checks prevent submission, `auto` solves on the integer feasible
domain and records the reason. Set `solver="external"` to require submission.

The reported rounding error bound guarantees that feasible states retain lower
energy than states that incur a constraint penalty. Dense Ising solvers may
reverse the order of feasible solutions whose soft objectives differ by an
amount within floating-point tolerance.

所报告的舍入误差界保证可行状态的能量低于因违反约束而受罚的状态。若两个可行解的
软目标值之差处于浮点容差内，稠密 Ising 求解器可能颠倒它们的顺序。

## CPU Digits example

From a checkout with the plugin installed, run the local scikit-learn example.

```sh
python -B example/qquant_mixed_precision.py
```

The stratified split uses 1,077 examples for training, 360 for calibration, and
360 for testing. Uniform W2 and calibrated QQuant share caps of 2,244 packed
bytes and 322,560 BOPs per sample. FP32 is an above-budget reference. The example
prints exact test counts, accuracy differences in percentage points, MACs and
BOPs per sample, packed bytes, and the bytes occupied by the PyTorch parameters.

## 中文说明

QQuant 为每个原生 `Linear` 或 `Conv2d` 层分配一个权重位宽。上例同时限制
打包后的权重存储与每样本 BOPs。默认从模型中按顺序发现目标层，也可用
`layer_names` 指定子集。卷积按实际输出空间尺寸和分组数算 MAC，重复调用
的层累计 MAC，权重只计一次。动态形状的校准数据如果用于 BOPs 预算，需要用
`macs_per_sample` 指明目标工作负载。

权重按输出通道或整张量分组。两位及以上采用对称整数码、最大绝对值幅值和
最近偶数舍入。一位量化采用正负平均绝对值，零值使用正码。全零分组重建为零。
`weight_mse` 使用权重重建误差。选择 `activation_mse` 时，逐次捕获真实层输入，
用权重误差计算局部输出误差并按输出元素数平均。校准耦合采用相邻调用的逐样本
RMS 误差的绝对相关系数，通过 Chan 公式跨批合并。也可提供有符号的外部相关矩阵。

每个预算先扣除最低成本，再用最大公约数缩小整数系数，并用独立的截断二进制
余量位表达上限。目标按二次幂缩放，使任意二进制状态的目标差至多为 1。
one-hot 和每项预算的平方惩罚系数均为 2。对称 QUBO 使用末位参考自旋转换为
Kaiwu Ising 矩阵。默认小问题精确枚举，大问题用固定 seed 的本地模拟退火。
外部采样结果按参考位解码，重新核对两项预算并计算规范余量。

应用量化默认复制模型，保留参数 dtype 和设备。示例使用同一独立测试集实测
三组 top-1，并同时报告整数码实际打包大小、FP64 幅值与旁路参数字节，
以及 PyTorch 参数占用。BOPs 使用指定激活位宽和实际 MAC 数计算。
