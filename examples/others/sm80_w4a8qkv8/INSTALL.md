# v0.29.0-sm80w4a8qkv8：Compact R930 组合修复版

本次版本为 `0.29.0+sm80w4a8qkv8.g32.fp8r6mm.compactr930.tools.20261118.cu132`。
保留 Compact R930 的 FP8 Dense/KV 和 BF16 视觉计算路径，合入两项修复：

- 自动识别 MoE targets 的旧 `experts.routed_experts.N` 和新 `experts.N`
  写法，也支持 `experts(?:\.routed_experts)?\.\d+` 的可选前缀表达式。
  原有权重、scale 和混合精度校验继续生效；这不是任意权重格式转换。
- 配套 XGrammar 修复 Qwen XML 中带 `minLength`/`maxLength` 的字符串边界。
  指定工具调用时，字符串不再错误吞入 `</parameter>` 和后续调用。
  不修改用户 schema、采样、EOS 或生成限制，不增加重复阻断。

## 必须一起安装两个 wheel

复读修复位于 XGrammar 依赖中，单独更新 vLLM wheel 不够。
通过 `VLLM_VERSION_OVERRIDE` 构建的 SM80 发布 wheel 元数据锁定 `xgrammar==0.2.8.dev0+qwenxml.3e3500e`。
这是固定上游 PR [#989](https://github.com/mlc-ai/xgrammar/pull/989) 的私有构建，
源码提交 `3e3500e9e8e4908575d0693f0e5812b73dd2dc93`，不是官方稳定版。
配套 wheel、源代码归档、校验和和验证记录随本次发布交付。

在已有匹配依赖的环境中，进入下载目录后执行：

```bash
sha256sum -c SHA256SUMS
uv pip install --python .venv/bin/python --offline --no-deps \
  ./xgrammar-0.2.8.dev0+qwenxml.3e3500e-cp312-cp312-linux_x86_64.whl \
  ./vllm-0.29.0+sm80w4a8qkv8.g32.fp8r6mm.compactr930.tools.20261118.cu132-cp312-cp312-linux_x86_64.whl
.venv/bin/python -c 'import importlib.metadata as m; import vllm, xgrammar; print(vllm.__version__, vllm.__file__); print(m.version("xgrammar"), xgrammar.__file__)'
```

`.venv/bin/python` 应替换为实际目标环境的 Python 路径。不要继续使用实验时的
`PYTHONPATH` 覆盖目录。完整重启服务后，两个包都应从目标环境的 site-packages 加载。
新建环境时需先准备 `runtime-cu132-constraints.txt` 所列依赖，再同时安装两个 wheel。
本包不捆绑 PyTorch、CUDA 运行库、TVM-FFI 或模型权重。

目标环境为 Linux x86_64、CPython 3.12、PyTorch 2.13.0+cu132、CUDA 13.2、
Triton 3.7.1 和 apache-tvm-ffi 0.1.11，GPU 为 A100（SM80）。
验证采用独立 venv 共享既有依赖，不代表在全新系统上重新下载全部依赖的测试。
配套 XGrammar 二进制需要 glibc >= 2.34、GLIBCXX_3.4.26 和 CXXABI_1.3.13。
wheel 使用 `linux_x86_64` 标签，不声称通用 manylinux 或跨 Python/CUDA ABI 兼容。
模型 JIT 路径还需要匹配的 CUDA toolkit、`nvcc` 和编译器环境。

## 启动

沿用部署时的启动参数，包括 FP8 KV、Graph、MTP 和默认异步调度。
使用 `<ggthink>` 权重时，插件需同时设置开始和结束标记：

```python
from vllm.parser.qwen3 import Qwen3Parser

Qwen3Parser.THINK_START = "<ggthink>"
Qwen3Parser.THINK_END = "</ggthink>"
```

实际 v20.1 部署示例（模型和插件路径按部署机器调整）：

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /sgl-workspace/sglang/pulse-v20-1-35b-a3b \
  --dtype bfloat16 --kv-cache-dtype fp8_e4m3 \
  --served-model-name Dayi-v20-1-35b-a3b \
  --max-model-len 262144 --gpu-memory-utilization 0.9 \
  --max-num-seqs 256 --max-cudagraph-capture-size 512 \
  --tensor-parallel-size 2 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser-plugin /sgl-workspace/sglang/qwen3_ggthink_plugin.py \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
  --trust-remote-code --host 0.0.0.0 --port 8000
```

这里的 MTP 方法对应实际验证的 Qwen3.5 MoE 架构。其他模型应使用其匹配的方法。
环境继承原 OMP/Torch 线程策略；不需要 BF16 QDQ 回退，也不需要关闭多模态。

## 从源码构建

在已有 CMake、GCC、patchelf、wheel、TVM-FFI 的构建环境中，使用本次提供的固定源码归档：

```bash
.venv/bin/python examples/others/sm80_w4a8qkv8/build-xgrammar-wheel.py \
  /path/to/xgrammar-qwen-boundary-src.tar.gz \
  /path/to/empty-xgrammar-build /path/to/companion-dist --cxx /usr/bin/g++
VLLM_VERSION_OVERRIDE=0.29.0+sm80w4a8qkv8.g32.fp8r6mm.compactr930.tools.20261118.cu132 \
  WHEEL_OUTPUT_DIR=/path/to/empty-vllm-dist \
  bash examples/others/sm80_w4a8qkv8/build-wheel.sh
```

XGrammar 脚本校验源码归档 SHA256，独立编译并保留源码提交、编译器和库哈希，
不下载依赖。vLLM 沿用 cu132/SM80 构建和相对 RPATH 修复流程。
两个构建输出目录分开；vLLM 的 repair-wheel.py 要求目录中只有一个 vLLM wheel。

针对工具 schema 边界、MoE 自动选择、原始请求及图文混合请求的回归结果见发布验证记录。
本次不是重新进行全量 base/r/enr 评分，也不宣称所有 JSON Schema 组合已经验证。
