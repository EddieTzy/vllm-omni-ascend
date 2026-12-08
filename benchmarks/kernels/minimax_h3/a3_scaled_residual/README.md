# A3 scaled residual：一键精度与性能测试

入口：`run.sh`。脚本只测试已经接入 H3 图片 VAE 的实验性 scaled residual，
不下载模型、不启动文生图服务、不安装依赖，也不自动修改运行环境。
需要在真实 A3 上运行；这里没有预先填写的性能结果。

## 目录分工

```text
vllm_omni/diffusion/models/minimax_h3/ops/npu/   # 算子实现、guards、原实现回退
benchmarks/kernels/minimax_h3/a3_scaled_residual/
├── run.sh                                  # 一键入口，可从任意工作目录调用
├── benchmark.py                            # 检查、精度 gate、计时与结果输出
└── README.md                               # 本说明
tests/diffusion/models/minimax_h3/
├── test_a3_scaled_residual_npu.py            # 真实 A3 精度/边界/回退测试
└── test_a3_scaled_residual_benchmark.py      # 测试脚本自身的 CPU 控制流测试
```

输出放在运行时单独指定的目录，**不要提交到 GitHub**。
不指定时使用 `/tmp/vllm-omni-a3-scaled-residual/<UTC时间>/`，容器回收可能丢失；
正式跑分建议选择已有持久化挂载下的新目录。

## 前提

- A3、匹配的驱动/CANN，以及比赛镜像兼容的 Python、PyTorch/torch_npu、
  Triton-Ascend、vLLM、vLLM-Ascend 和 pytest。
- A3 容器里已有本仓库最新源码。需要安装时，从源码根目录执行：
  `VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation --no-deps`。
- 选择空闲的逻辑 NPU。脚本不分配整张物理卡，不停止其他进程，也不保证独占；
  共享设备的争用会影响结果。

## 一条命令

在源码根目录：

```bash
bash benchmarks/kernels/minimax_h3/a3_scaled_residual/run.sh \
  --device npu:0 \
  --output-dir /workspace/results/a3-scaled-residual/run-001
```

请使用**不存在的新输出目录**；已有目录会被拒绝，避免覆盖证据。
如目录所在路径不是持久化挂载，请换成实际持久化路径。

少量迭代试跑（仍完整执行真实 A3 精度回归）：

```bash
bash benchmarks/kernels/minimax_h3/a3_scaled_residual/run.sh \
  --device npu:0 --shape 1x3x257 --dtype fp32-bf16-fp32 \
  --warmup 5 --iterations 10 --repeats 3
```

其他选项：

- `--shape BxSxH` 可重复；默认 `1x3x257`、`1x261x2048`、`2x261x2048`。
- `--dtype` 可重复：`fp32`、`fp16`、`bf16`、
  `fp32-fp16-fp32`、`fp32-bf16-fp32`；默认全部。
  三段名称依次是 x、branch、scale 的 dtype。
- 默认每种实现预热 20 次，5 轮、每轮连续调用 100 次。
- `--seed` 默认 42，输入从固定 CPU generator 生成后传入 NPU；
  传输和输入生成均不计入性能时间。
- `--image-digest` 可记录实际容器 digest；不填则报告为 null，不从标签猜测。
- `PYTHON=python3.12 bash .../run.sh --help` 可选择 Python 解释器。

## 执行顺序与失败行为

1. 检查真实 A3、显式设备编号和所导入算子是否来自当前仓库。
2. 执行已有 `test_a3_scaled_residual_npu.py`，保存完整日志和 JUnit XML。
   非零退出、空测试集、跳过或失败，均中止，不继续计时。
3. 对选定的每个 shape/dtype 再生成固定输入，验证 integrated dispatcher
   确实调用期望的 provider 且没有退回原实现，再对照原表达式：
   `rtol=0, atol=0, equal_nan=True`，另外检查零的符号、输入不变性和输出不别名。
4. 所有精度检查通过后才预热、计时。每轮交替先测原实现和新实现。
5. 写入 JSON、CSV，退出 0。精度或执行失败退出非零并保留失败阶段；
   变慢本身不算精度失败，speedup 可以小于 1。

新实现的编译/设备错误不会被吞掉。NPU 严重故障导致进程被终止时，报告可能仍
显示 running；不能把它视为通过。输出在各阶段持续写入，以便定位中断位置。

## 结果文件与读法

```text
run-001/
├── accuracy.log          # pytest 完整输出
├── accuracy.junit.xml    # 测试数量、失败、跳过
├── report.json           # 环境、阶段、精度结果、每轮原始时间及统计
└── performance.csv       # 已完成性能 case 的汇总；尚未计时则不存在
```

- `host_ms`：同步后的整批墙钟时间除以调用次数，包含 Python dispatch、
  输出分配、提交及末尾同步；更接近这条算子调用路径的实际成本。
- `event_ms`：NPU stream 的 event 间隔除以调用次数。可能包含主机提交空隙，
  **不是单个 kernel 的纯执行时间之和**；不能据此声称 kernel 指令级加速。
- 每项保留每轮样本，以及 median/min/max。speedup =
  原实现 median / 新实现 median；大于 1 表示该指标下新实现更快。
- 这是算子微基准，不能替代完整图片、CLIPScore、显存或端到端服务评测。
  没有缓存清空；JIT 经精度阶段和预热排除在计时之外。

报告记录源码提交、算子文件 SHA256、设备、运行时/包版本、可读版本文件中的
版本字段和用户提供的镜像 digest。字段缺失代表未取得，不能当作版本一致。
共享设备负载、温度、功耗和系统噪声仍可能影响结果，应在一致条件下重复确认。

## 脚本自身测试

无需 A3，也无需安装 PyTorch：

```bash
python tests/diffusion/models/minimax_h3/test_a3_scaled_residual_benchmark.py
```

这些 CPU 测试只验证参数、统计、失败报告、同步计时调用和设备传递，
不证明真实 A3 精度或性能。
