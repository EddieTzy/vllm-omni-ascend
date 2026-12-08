# MiniMax-H3-Image A3 算子开发

这是基于比赛镜像源码提交 `eb8b991ff692c3c304472044ef18772c65bc7eee`
新增的接入框架。当前**没有内置优化 kernel，也没有 A3 性能收益或精度验证结论**。
默认以及没有注册 provider 时，图片 VAE 继续执行原来的 PyTorch 表达式。

## 目录和实际接入点

```text
vllm_omni/diffusion/models/minimax_h3/
├── image_vae.py                # 图片 VAE 的 _TransformerBlock.forward 接入点
└── ops/npu/
    ├── __init__.py             # 对外入口；未来合格 provider 的导入/注册位置
    ├── dispatch.py             # A3 检查、provider 契约、开关及原实现回退
    └── README.md               # 本说明
tests/diffusion/models/minimax_h3/test_a3_ops_dispatch.py
```

当前只接入图片 VAE Transformer block 中两处 scaled residual：
`x + branch * scale`。attention、FFN、权重名称和模型结构保持原样。
这不是视频 VAE 的 `ops/vae` dispatcher，也没有修改 DiT 或文本编码器。

模型权重放在独立数据目录，例如 `/home/model_weights/MiniMax-H3-Image`；
本目录放算子源码。输出图片、性能日志和编译缓存不要加入权重或源码仓库。

## 默认执行与回退

执行条件依次为：

1. 已注册一个 `A3ScaledResidual` provider。
2. 服务进程环境中 `VLLM_OMNI_H3_A3_OPS=1`（默认未开启）。
3. 三个输入位于同一 NPU，设备名称是保守白名单中的
   `Ascend910_9382` 或 `Ascend910_9391`。
4. provider 的 `supports(x, branch, scale)` 明确接受输入。
5. provider 的 `run(...)` 返回结果；返回 `None` 表示放弃优化。

任一条件不满足，执行原来的 `x + branch * scale`。
设备名白名单只决定能否进入 provider，不表示该硬件已经验证过；
未识别的设备保持回退，扩充白名单前先在真实设备验证。

provider 不得修改三个输入，不得先写入再返回 `None`。
必须保持先乘后加的 dtype、广播、操作顺序和中间舍入行为；
数学等价的 FMA 不一定与原实现相同。必须检查 dtype、shape、stride、
NPU storage format，以及 eager/编译/图捕获/梯度模式是否受支持。
不支持梯度的实现应拒绝 `torch.is_grad_enabled()` 为真的调用。

**kernel 或设备异常会向上传播，不会通过广泛捕获异常静默回退。**
异步设备错误或原地写入后不能安全地假装调用没有发生。

## 添加你的 kernel

例如新增 `scaled_residual_triton.py`，提供：

```python
def supports(x, branch, scale) -> bool:
    # 在此检查本 kernel 已验证的输入和执行模式；未验证的条件返回 False。
    ...

def run(x, branch, scale):
    # 调用自己的 kernel；返回新结果，不覆盖输入。
    ...
```

完成验证后，在本目录 `__init__.py` 的现有导入之后增加：

```python
from . import scaled_residual_triton

register_scaled_residual(A3ScaledResidual(
    name="scaled-residual-triton-a3",
    supports=scaled_residual_triton.supports,
    run=scaled_residual_triton.run,
))
```

上面是未来实现的示例，当前文件并不存在。不要提前添加该导入。
注册在每个 worker 导入时完成；不能只在启动服务的父进程注册。
只允许一个 provider，重复注册会报错；不要在请求执行中动态更换 provider。
仅设置环境变量不会加载一个不存在或未注册的 kernel。

## 安装与编译

在真实 A3 容器的本仓库源码根目录执行（不是要求在开发者本机下载）：

```bash
# 前提：比赛容器已有匹配的 vLLM、vLLM-Ascend、PyTorch/torch_npu 等依赖。
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation --no-deps
```

- 调用已有 `torch_npu` 算子：使用该环境已有的二进制包。
- Triton-Ascend：需要兼容的 Triton-Ascend；kernel 首次调用时 JIT 编译。
- Ascend C/C++：本框架没有 CMake/自定义算子的编译安装链，需要为具体
  kernel 单独提供构建、安装和加载步骤；上述 pip 命令不会替你编译它。

修改代码或开关后重启所有服务 worker。启用与禁用分别在启动服务前设置：

```bash
export VLLM_OMNI_H3_A3_OPS=1  # 仅对已注册且通过 guards 的 provider 有效
export VLLM_OMNI_H3_A3_OPS=0  # 强制原实现；默认行为相同
```

构建/安装和启用操作应由最终启动脚本完整复现；权重目录继续通过比赛要求的
`start.sh --model-dir ...` 传入，不要将权重路径硬编码到算子中。

## 验证

```bash
python tests/diffusion/models/minimax_h3/test_a3_ops_dispatch.py
# 完整依赖环境中的现有图片模型回归：
pytest tests/diffusion/models/minimax_h3/test_minimax_h3_image.py
```

独立测试不导入整套模型依赖，覆盖开关、设备白名单、输入拒绝、无 provider、
provider 放弃、重复注册、结果分派和异常传播。装有 PyTorch 时还检查真实
CPU Tensor 在 FP32/FP16/BF16 下的逐元素回退及输入不变性；否则该项明确跳过。
路由测试不等同于真实 A3 kernel 验证。

加入实际 kernel 后，还需新增代表性 shape、边界输入、原实现数值对照及输入
不变性测试；在固定权重、提示词、seed、采样参数和硬件下，比较完整图片结果、
官方 CLIPScore 和预热后的端到端耗时。记录镜像 digest、设备信息、依赖版本、
源码提交、开关和 provider 名称；先确认命中 kernel，再声明性能收益。
