# Qwen2.5 Inference Optimization with Triton

用 Triton 将 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 每个 Decoder 层中 **Attention 输出后的残差加法与 RMSNorm** 合并为一个 GPU kernel。融合算子同时返回残差和归一化结果，保留原模型的两条数据路径。

在 RTX 3060 Laptop 上，以 FP16、batch size 1 运行 24 层模型，每次请求执行一次 Prefill 和 32 步贪心 Decode。相对原生 Hugging Face Transformers（HF），**输入长度 128 和 512 时，整模型推理总时延中位数分别下降 4.22% 和 3.01%。**

| 实验问题 | 结果 |
| --- | --- |
| 换用 Triton 再融合残差，目标片段少启动多少个 kernel？ | 每层从 HF 的 9 个降至独立 Triton 的 2 个，融合后为 1 个 |
| 单独融合残差能带来多少收益？ | 8 种形状下，相对未融合 Triton，算子组合加速 **1.12–1.29×** |
| 融合是否引入额外数值差异？ | 固定各层输入时，两个 Triton 版本的 13,934,592 个归一化输出逐元素相同。与 PyTorch 参考实现相比，有 2 个元素超出局部容差 |

## 1. 实验设计

为区分 RMSNorm 重写和残差融合的收益，模型测试设三组对照。

| 版本 | Decoder 层实现 | Attention 之后的计算 |
| --- | --- | --- |
| HF | Transformers 原始 `forward` | 原生残差加法与 RMSNorm |
| Unfused（U） | 自定义 `forward` | PyTorch 残差加法 + 独立 Triton RMSNorm |
| Fused（F） | 与 U 相同的自定义 `forward` | 双输出 Triton 融合算子 |

**HF 与 F** 的差值反映整套实现的效果，包含归一化实现和模型调用路径的变化。**U 与 F** 共用相同的层实现，更适合衡量将残差加法并入 RMSNorm 的增量收益。

![左图为不同输入规模下的算子加速比，右图为六轮模型测试中未融合版与融合版的总时延差](docs/rmsnorm_benchmark.png)

## 2. 整模型推理性能

下表为每种输入长度下 **6 轮测量的中位数**。Prefill 和总时延单位为 ms，Decode 单位为 ms/步。降幅按 `1 − F / 基线` 计算，最后一列按相同长度、相同轮次配对统计。

| 输入长度 | 指标 | HF | U | F | F 相对 HF 降时 | F 相对 U 降时 | F 快于 U |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Prefill | 23.401 | 22.442 | 22.221 | 5.04% | 0.99% | 3/6 |
| 128 | Decode / 步 | 19.417 | 19.167 | 18.586 | 4.28% | 3.03% | 6/6 |
| 128 | 总时延 | 644.850 | 635.644 | 617.612 | 4.22% | 2.84% | 6/6 |
| 512 | Prefill | 55.312 | 52.994 | 52.945 | 4.28% | 0.09% | 4/6 |
| 512 | Decode / 步 | 19.004 | 18.741 | 18.457 | 2.88% | 1.52% | 3/6 |
| 512 | 总时延 | 663.413 | 652.705 | 643.448 | 3.01% | 1.42% | 3/6 |

长度 128 时，融合版的总时延在 6 轮中都低于未融合 Triton。长度 512 时，融合版比 HF 快 6 轮，但比 U 只快 3 轮。后者逐轮结果从慢 21.51 ms 到快 37.91 ms，**现有数据不足以确认长度 512 下单独融合残差能稳定降低总时延**。

### 计时方法

- **输入**：在 CPU 上用种子 42 生成 512 个随机 token ID，取前 128 或 512 个作为输入。三个版本共用相同的输入和模型权重，每次请求创建独立的 `DynamicCache`。
- **执行顺序**：每种长度下，每个版本预热 2 次。正式测量遍历三个版本的全部 6 种排列，每个版本在第一、第二、第三位各出现 2 次，共 36 条计时记录。
- **计时边界**：使用 `perf_counter`，在开始、Prefill 结束和 Decode 结束时调用 `torch.cuda.synchronize()`。Prefill 包含首次 `argmax`，随后 32 步各输入一个 token 并预测下一个。共得到 33 个预测，最后一个尚未送回模型，因此 KV Cache 长度为输入长度加 32。
- **汇总**：先逐轮计算 `总时延 = Prefill 时延 + 32 × Decode 平均每步时延`，再取中位数。分项中位数相加可能与总时延中位数不同。
- **范围**：计时包含模型前向、贪心选词和区间内的主机调度，排除加载模型、启用与恢复融合、分词、排队和网络开销。Profiler 单独运行。

[计时脚本](benchmark_day9.py) · [单次请求实现](day9_step.py) · [原始记录](artifacts/day9/raw.csv) · [汇总表](artifacts/day9/summary.csv)

## 3. 算子实现与模型接入

### 3.1 为什么需要两个输出

令 `r` 为进入 Decoder 层的隐藏状态，`a` 为 Attention 输出投影的结果。省略 Attention 的参数与缓存传递后，目标计算可以写为：

```python
# 未融合
s = r + a
y = rmsnorm(s, weight, eps)
hidden_states = s + mlp(y)

# 融合
s, y = fused_rmsnorm(r, a, weight, eps)
hidden_states = s + mlp(y)
```

`y` 是 MLP 的输入，`s` 还要参与 MLP 之后的残差加法。融合时保留 `s` 的写回，同时在同一个 Triton program 内直接使用它完成归一化，省去一次独立加法启动和一次对 `s` 的回读。

只替换 `post_attention_layernorm` 时，加法已经执行，该模块只收到 `s`。因此 [fused_layer.py](fused_layer.py) 使用 `MethodType` 替换 Decoder 层的 `forward`，在同时持有 `r` 和 `a` 的位置调用融合算子。层首的 `input_layernorm` 和 MLP 后的残差加法保持原有逻辑。

### 3.2 并行策略与精度

对每个 token 的隐藏向量 $s$，第 $j$ 个输出为

$$
y_j = w_j \cdot s_j \left(\frac{1}{N}\sum_{i=1}^{N}s_i^2 + \epsilon\right)^{-1/2},
\qquad N=896,\quad \epsilon=10^{-6}.
$$

- 将连续输入从 `[B, T, N]` 展平为 `[M, N]`，其中 `M = B × T`。启动网格为 `(M,)`，一个 program 处理一行，行内并行加载、平方和归约。
- `BLOCK_SIZE = 1024`，用 `cols < 896` 屏蔽末尾 128 列。越界加载补零，均方按实际宽度 896 计算。每行共享同一个长度为 896 的权重向量。
- 按模型的舍入顺序，先得到 FP16 残差 `s`，再转 FP32 计算平方、均值和逆平方根。归一化结果转回 FP16 后再乘权重。

[PyTorch 参考实现](reference.py) · [独立 RMSNorm](triton_rmsnorm.py) · [融合算子](fused_rmsnorm.py)

### 3.3 逻辑访存量

下表按每行读取一次权重、每个 FP16 元素占 2 字节估算。两个版本都需要输出 `s` 和 `y`。

| 实现 | 读取 | 写入 | 逻辑访问量 |
| --- | --- | --- | ---: |
| U：残差加法 | `r, a` | `s` | 3MN 个元素 |
| U：独立 RMSNorm | `s, weight` | `y` | 3MN 个元素 |
| F：融合算子 | `r, a, weight` | `s, y` | 5MN 个元素 |

融合将逻辑访问量从 `12MN` 字节降至 `10MN` 字节，减少 **16.67%**。若两者有效带宽相同，且耗时完全由上述访问量决定，则预期加速为 `6/5 = 1.2×`。实际时间还受 kernel 启动、缓存复用和调度影响。脚本报告的逻辑有效带宽没有扣除缓存命中，不能用作物理 DRAM 带宽测量。

### 3.4 启用与恢复

以下示例假定 `model` 已加载到 CUDA、使用 FP16 且处于 `eval()` 模式，`input_ids` 已放到同一设备。

```python
import torch
from fused_model import enable_all_fusion, disable_all_fusion

saved = enable_all_fusion(model)
try:
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
finally:
    disable_all_fusion(model, saved)
```

[fused_model.py](fused_model.py) 逐层保存原始绑定方法。如果启用过程中某层抛出异常，函数会恢复此前成功替换的层并重新抛出异常。启用成功后的前向异常由调用方的 `finally` 处理。回归测试会模拟第 4 层启用失败并逐层检查恢复结果。

## 4. 算子性能

[benchmark_kernel.py](benchmark_kernel.py) 在固定隐藏宽度 896 下测试 8 种行数。每种实现预热 50 次，使用 CUDA Event 测量 7 组，每组连续调用 500 次。下表是 7 组单次平均耗时的中位数，单位为 μs。这里的 PyTorch 基线调用 [reference.py](reference.py)，测量范围只覆盖残差加法与 RMSNorm。

| M | PyTorch（μs） | U（μs） | F（μs） | PyTorch / F | U / F |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91.044 | 38.783 | 31.684 | 2.87× | 1.22× |
| 8 | 105.959 | 39.158 | 31.556 | 3.36× | 1.24× |
| 32 | 76.982 | 36.059 | 32.293 | 2.38× | 1.12× |
| 128 | 73.498 | 39.021 | 32.358 | 2.27× | 1.21× |
| 512 | 91.658 | 39.315 | 32.520 | 2.82× | 1.21× |
| 1024 | 140.869 | 38.822 | 31.926 | 4.41× | 1.22× |
| 2048 | 273.936 | 63.646 | 49.508 | 5.53× | 1.29× |
| 4096 | 521.015 | 122.253 | 96.270 | 5.41× | 1.27× |

两种加速比的峰值都出现在 `M = 2048`。此时相对 PyTorch 加速 **5.53×**，相对 U 加速 **1.29×**。整模型测试的 Prefill 只涉及 `M = 128` 或 `512`，Decode 为 `M = 1`，并且 Attention、MLP 等计算仍需执行。因此不能将算子峰值直接换算为整模型加速比。

[168 条原始记录](artifacts/day7/raw.csv) · [算子汇总表](artifacts/day7/summary.csv)

## 5. GPU Profiling

使用 PyTorch Profiler 采集一次长度为 512 的 Prefill 和一步 Decode，在 Perfetto 中定位 Attention 输出投影与 MLP 首个矩阵乘之间的 GPU 事件。三个版本在每个阶段均匹配到 24 个目标片段。

| 版本 | 每层目标片段 kernel 数 | 24 层每次前向合计 | 第 0 层 Prefill（μs） | 第 0 层单步 Decode（μs） |
| --- | ---: | ---: | ---: | ---: |
| HF | 9 | 216 | 55.603 | 18.308 |
| Unfused | 2 | 48 | 11.831 | 3.580 |
| Fused | 1 | 24 | 10.364 | 1.875 |

![第 0 层 Attention 输出投影后，三种实现的 GPU kernel 时间线](docs/rmsnorm_gpu_timeline.png)

HF 的目标片段包含一次残差加法，以及类型转换、平方、归约、加 ε、逆平方根和乘法等 8 个归一化相关 kernel。U 保留独立加法，F 将其并入 `fused_rmsnorm_kernel`。相对 U，F 每次完整前向少启动 24 个 kernel。

表中最后两列只累加 **第 0 层目标片段各 GPU kernel 的执行时长**，不含相邻事件的间隔。图中各行分别以首个目标 kernel 的起点对齐。单次采集用于核对执行路径，整模型时延以第 2 节关闭 Profiler 的测量为准。

## 6. 数值一致性验证

### 6.1 算子回归与 FP16 溢出

[capture_layer0.py](capture_layer0.py) 通过前向 hook 采集真实文本在 Prefill 和带缓存 Decode 阶段的 `r`、`a`、`s_ref`、`y_ref`、权重和 ε。[融合算子测试](test_fused_rmsnorm.py) 另覆盖 `M = 1, 8, 128, 512` 的随机输入，以及全零、大值、极小值和正负抵消四种情况。残差要求逐元素相等，归一化结果使用 `atol=1e-3, rtol=1e-3`，同时检查 NaN 和 Inf。

一个有代表性的失败样本是 `r = a = 300`、权重全为 1。残差 600 可由 FP16 表示，但平方 360000 超过 FP16 最大有限值 65504。若先用 FP16 平方，均方可能变为 Inf，逆平方根为 0，最终输出仍是有限的 0，而预期值接近 1。修复方法是**在平方之前转为 FP32**。[最小复现实验](numerical_debug.py) 单独用 300 演示同类溢出。

### 6.2 固定逐层输入，区分局部误差与累积误差

[diagnose_rmsnorm.py](diagnose_rmsnorm.py) 让 PyTorch 参考实现（R）驱动下一层，并在每层用同一组输入旁路计算 U 和 F。这样，当前层的局部比较不受前面各层数值偏差的影响。随后再让三个版本分别完成整次前向，比较末位 logits。

| 输入长度 | 比较的归一化元素数 | U 与 F 不同 | F 与 R 不同 | F 与 R 超出局部容差 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 172,032 | 0 | 9 | 1 |
| 128 | 2,752,512 | 0 | 82 | 0 |
| 512 | 11,010,048 | 0 | 410 | 1 |
| **合计** | **13,934,592** | **0** | **501** | **2** |

三种长度下，R 均复现了 HF 的末位 logits，U 与 F 的末位 logits 也逐元素相同。所有局部残差均一致。该组样本中未观察到将加法并入 Triton RMSNorm 后产生额外误差。

<details>
<summary>查看两个超差点的 FP64 对照</summary>

保留 FP16 残差加法、归一化后的 FP16 舍入与权重乘法，仅将归一化内部计算提升至 FP64。层号从 0 开始。

| 输入长度 | 层号 | PyTorch R | Triton U / F | FP64 内部计算 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 17 | 5.31640625 | 5.32421875 | 5.32421875 |
| 512 | 20 | 6.36328125 | 6.35546875 | 6.36328125 |

两处各有一个实现与 FP64 对照相符。归约顺序、逆平方根计算和舍入都可能影响结果，现有实验尚未定位到具体指令。

</details>

[逐层诊断日志](artifacts/day8/kernel_diagnosis.log) · [FP64 对照日志](artifacts/day8/fp64_debug.log)

### 6.3 整模型输出

| 验证方式 | 结果 |
| --- | --- |
| Prefill，长度 8、128、512 | 末位 Top-1 均与 HF 一致，logits 存在数值差异 |
| 固定 HF 预测作为下一步输入，两条路径各自维护 KV Cache | 初始长度 128、512，各做 32 步 Decode，Top-1 一致 **64/64**，每步缓存长度符合预期 |
| 三个版本各自独立贪心生成 | 两种长度 × 6 轮 × 2 个非 HF 版本，共 **24/24** 次与当轮 HF 的 33 个预测完全一致 |

[回归日志](artifacts/day10/regression.log) 记录了 **27 项测试通过**。上面的两个超差点来自额外的逐层诊断，覆盖范围比算子单元测试更广。整模型测试检查形状、类型、有限性、缓存长度和 Top-1 等条件，同时记录误差指标。测试通过不代表所有 logits 逐元素相等，重复计时也没有增加独立提示样本数。

[整模型测试](test_fused_model.py) · [精度日志](artifacts/day8/accuracy.log) · [独立生成记录](artifacts/day9/raw.csv)

## 7. 复现实验

### 环境

| 项目 | 本次配置 |
| --- | --- |
| 系统 | Windows 11，WSL / Ubuntu 24.04 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，6 GB |
| Python | 3.12 |
| PyTorch / CUDA 运行时 | 2.7.1+cu126 / 12.6 |
| Triton / Transformers | 3.3.1 / 4.51.3 |
| 模型 | Qwen2.5-0.5B-Instruct，24 层，隐藏宽度 896 |
| 推理配置 | FP16，batch size 1，使用 KV Cache，只保留末位 logits |

### 安装依赖与准备模型

在支持 CUDA 的 Linux 或 WSL 环境中，从项目根目录执行。新建虚拟环境需要安装 Python 3.12 的 `venv` 模块。完整版本见 [requirements-lock.txt](requirements-lock.txt)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.7.1+cu126" --extra-index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-lock.txt
python -m pip check
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

模型脚本使用 `local_files_only=True`。首次运行前需联网下载模型与 tokenizer 到默认 Hugging Face 缓存。已有完整缓存时可跳过。

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
```

### 运行测试与诊断

```bash
# 首次运行先生成测试需要的两个 layer0 样本
python capture_layer0.py
python -m pytest -q

# 复现低精度平方异常，检查逐层输出与 FP64 对照
python numerical_debug.py
python diagnose_rmsnorm.py 8 128 512 --seed 42
```

### 运行基准与采集时间线

> 脚本使用固定输出路径。若需保留仓库中的测量结果，请先备份 `artifacts/day7/` 和 `artifacts/day9/`，或在独立副本中运行。

```bash
# 算子组合计时
python benchmark_kernel.py

# 整模型计时
python benchmark_day9.py

# 单独采集时间线，不改写测速 CSV
python benchmark_day9.py --profile
```

- `artifacts/day7/` 和 `artifacts/day9/` 分别保存算子与整模型的 `raw.csv`、`summary.csv`。
- `--profile` 在 `artifacts/day9/` 生成 `trace_hf.json`、`trace_unfused.json`、`trace_fused.json`。使用 [Perfetto](https://ui.perfetto.dev/) 打开，展开 GPU stream，查看输出投影与 MLP 之间的 kernel。
- `.pt` 采样文件和原始 Trace 已由 [.gitignore](.gitignore) 排除，可按上述命令重新生成。

## 8. 限制与后续工作

- **性能稳定性**：每种长度只有 6 轮，且两种长度共用同一随机提示的前缀。下一步优先用多组不同提示和随机化测量顺序，复测长度 512 时 U 与 F 的配对差值。
- **精度覆盖**：当前结论限于所测输入和贪心解码。可补充真实文本、更多种子和更长生成序列，记录首次分歧位置及 Top-1 与 Top-2 的 logit 间隔。
- **适用范围**：当前算子要求同一 CUDA 设备上的连续 FP16 张量。模型接入依赖指定版本的 Decoder 接口。基准使用临时模块替换，未验证并发请求下的隔离性。
- **硬件分析**：可进一步使用硬件性能计数器测量实际 DRAM 读写量和缓存命中率，并按行数比较不同 `num_warps` 配置。
