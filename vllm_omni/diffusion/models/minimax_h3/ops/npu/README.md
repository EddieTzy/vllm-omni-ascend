# MiniMax-H3-Image A3 scaled residual

源码基线为比赛镜像提交 `eb8b991ff692c3c304472044ef18772c65bc7eee`。
本目录包含一个**实验性 Triton-Ascend kernel**，计算 `x + branch * scale`，
已注册到图片 VAE 的接入框架。默认关闭，原实现回退始终保留。
**尚未在真实 A3 上编译或验证数值、完整图片质量和性能，不宣称加速收益。**

## 目录与接入

```text
ops/npu/
├── __init__.py                  # 每个 worker 导入时注册 lazy provider
├── dispatch.py                  # 总开关、A3 设备检查与原实现回退
├── scaled_residual_triton.py    # 输入 guards、可选依赖检测及 kernel 启动
├── _scaled_residual_kernel.py   # 逐元素 kernel
└── README.md
```

接入点是 `image_vae.py::_TransformerBlock.forward()` 的两处 residual。
这是图片 VAE 路径，不是视频 VAE 的 `ops/vae`，也没有修改 DiT、文本编码器、
权重名称或模型结构。模型权重仍放在独立目录，例如
`/home/model_weights/MiniMax-H3-Image`；本目录只放源码。

provider 名称：`scaled-residual-triton-a3-experimental`。
每个 spawned worker 会自动注册；不需要在父进程手动注册，也不要重复注册。

## 支持范围与回退

仅当 `VLLM_OMNI_H3_A3_OPS=1` 且以下条件全部满足时启动 kernel：

- 设备名称为保守白名单中的 `Ascend910_9382` 或 `Ascend910_9391`。
- 三个输入在同一 NPU；`x` 和 `branch` 是同 shape 的连续 `[B,S,H]`；
  `scale` 是连续的 `[H]`，沿最后一维广播。
- 同 dtype 的 FP32 / FP16 / BF16，或 FP32 的 `x/scale` 加 FP16/BF16 的 `branch`。
  其他混合 dtype 不支持。
- 输入非空，元素总数小于 `2**31`；strided layout，物理 NPU format 为 ND（2），
  没有 lazy conjugate/negative view。
- 关闭梯度；不在 `torch.compile` 或 NPU graph capture 内。
  缺少图捕获检测 API 时也回退。
- 存在兼容的 torch_npu 和 Triton Ascend backend。

未启用、缺少可选运行时、设备或输入不支持时，计算原表达式
`x + branch * scale`。provider 直接调用 `run()` 也会重新检查输入，
不支持时返回 `None`。CPU / CUDA 不加载该 kernel。

输入不会被覆盖，输出新分配。编译、kernel 或设备错误向上传播，
不会吞掉错误再假装已安全回退；如需强制禁用，重启服务前设置开关为 0。

## 数值与实现

kernel 使用带尾部 mask 的 1024 元素块，按 `offset % H` 读取 scale，
在目标 NPU 的 device context 下启动，不依赖当前默认设备。

计算先提升到 FP32 做乘法，再按原乘法输出 dtype 显式舍入，之后执行加法，
最后存储为 x 的 dtype。对于同 dtype FP16/BF16，这保留乘法的中间舍入；
对于 FP32 scale 的混合精度，乘法保持 FP32。
启动参数 `enable_fp_fusion=False` 禁止将乘加收缩为 FMA。
这些是实现意图；是否与具体 CANN/Triton 版本逐元素一致，需要真实设备测试确认，
特别是 subnormal、溢出、NaN/Inf 等边界。

当前没有 autotune 或吞吐收益承诺。单次 kernel 替代原来的乘法和加法，
是否降低完整图片生成耗时必须通过实测决定。

## 安装和启用

在 A3 容器中的本仓库源码根目录执行，不要求在开发者本机拉取：

```bash
# 前提：已有与比赛镜像匹配的 vLLM / vLLM-Ascend / PyTorch / torch_npu。
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation --no-deps
export VLLM_OMNI_H3_A3_OPS=1
# 然后启动服务；修改后重启所有 worker。
```

原比赛镜像记录的 Triton-Ascend 包版本为 3.6.0。
本实现按其编程模型编写，尚未在该二进制包上完成编译验证。
kernel 第一次调用时 JIT 编译，计时前需预热；正式复现应固定镜像 digest
及依赖，不要随意升级依赖。Ascend C/C++ 编译链不属于此实现。

禁用并恢复原路径：

```bash
export VLLM_OMNI_H3_A3_OPS=0
# 重启服务
```

权重目录继续通过比赛要求的 `start.sh --model-dir ...` 传入。

## 一键精度与性能测试

测试入口与算子源码分开存放：
[benchmarks/kernels/minimax_h3/a3_scaled_residual](../../../../../../benchmarks/kernels/minimax_h3/a3_scaled_residual/README.md)。
从仓库根目录运行：

```bash
bash benchmarks/kernels/minimax_h3/a3_scaled_residual/run.sh --device npu:0
```

脚本先验证真实 A3 精度及 provider 命中，再做预热后的同步微基准；
输出目录、计时口径及边界见测试说明。没有真实设备时不会生成通过或加速结论。

## 测试与验证边界

无需 PyTorch 的控制流检查：

```bash
python tests/diffusion/models/minimax_h3/test_a3_ops_dispatch.py
python tests/diffusion/models/minimax_h3/test_a3_scaled_residual_provider.py
```

这些测试只检查注册契约、输入 guards、回退和 launch 参数。
dispatcher 中另有可选的真实 CPU Tensor 检查；没有 PyTorch 时明确跳过。
**mock launch 成功不等于 kernel 编译、运行成功。**

真实 A3 环境：

```bash
pytest -q tests/diffusion/models/minimax_h3/test_a3_scaled_residual_npu.py
pytest -q tests/diffusion/models/minimax_h3/test_minimax_h3_image.py
```

A3 测试覆盖 dtype、混合精度、尾块、代表性 shape、中间舍入和特殊值、
输入不变性及不支持路径的 autograd 回退。没有 A3 时明确跳过。
测试要求支持条件成立，避免把原实现回退误当成 kernel 的正确性结果。

通过后再运行固定权重、提示词、seed、采样参数的完整图片对照、官方 CLIPScore
及预热后的端到端耗时。记录镜像 digest、硬件、依赖、提交、开关和 provider 名称。
当前尚未执行真实 A3 测试、完整模型回归或性能评测。

## 扩展

新增 kernel 时，在 wrapper 的 `supports()` 中明确允许已验证的输入，
不支持则拒绝；不要通过放宽设备/布局条件来掩盖验证缺口。
若需要多个候选 kernel，先设计明确的选择规则；现有 registry 只允许一个 provider。
