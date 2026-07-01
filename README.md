# Qwen3-Omni 多模态模型工业部署实践：从 A100 到 910B 再到 V100 的踩坑之旅

## TL;DR

在 A100、华为 910B、V100 三种硬件上部署 Qwen3-Omni-30B 多模态模型的完整经历。核心结论：

- **V100 部署 MoE 模型慢 5.3 倍**：Triton 不支持 CC 7.x 导致回退到纯 PyTorch MoE，40 张 V100 总速度不如 16 张 A100
- **910B NPU 显存装不下 66GB 模型**：多卡分片推理效果不稳定，算子支持不完整
- **镜像选择需同时考虑 glibc 和 CUDA 版本**：GPU 驱动是宿主机决定的，换镜像改不了驱动
- **vLLM 在旧架构 GPU 上强制 spawn 模式**：需要 `if __name__ == '__main__':` 保护，否则子进程无限递归
- **vLLM 多实例端口用 `VLLM_PORT` 不是 `MASTER_PORT`**：设置错变量会导致端口冲突

---

## 背景

在多模态语音翻译数据处理流水线中，我需要同时运行三路 ASR 系统：讯飞 ED 模型、Qwen3-ASR 以及 Qwen3-Omni。三路结果最终汇入下游大模型做融合校正。其中前两路在 ARM 架构的华为 910B 集群上已经跑通，唯独 Qwen3-Omni 这一路最为折腾——模型本身是 MoE 结构的 30B 多模态模型，既要读视频画面又要读音频，对硬件和框架的要求都不低。

数据量大约是 52 万个视频切片，总时长约 2793 小时，平均每个片段 19.2 秒，推理量相当可观。

---

## 第一阶段：A100 跑通，但速度被否了

最初在 x86 架构的 A100 机器上完成了推理拉通，方案是 vLLM 框架，2 节点 × 8 卡 = 16 卡，TP=2，每节点 4 个实例并行，共 8 个实例同时推理。

这个阶段相对顺利，核心推理脚本的关键配置是：

```python
llm = LLM(
    model=MODEL_PATH,
    dtype="bfloat16",
    tensor_parallel_size=2,
    max_model_len=65536,
    enforce_eager=True,
)
```

Prompt 也经过了几轮调整，最终版是："请只转写视频中的语音为文本，带上标点。注意：1.只输出语音转写结果；2.忽略视频画面中出现的文字；3.不要输出时间戳、序号或字幕格式"——前几版的问题是模型会把 PPT 上的文字和字幕时间戳也输出进来，还有输出里带换行符导致后处理对不齐。

但 A100 只分到了 16 张卡，实测速度约 40.6 条/分钟，觉得太慢，于是我去 ARM 集群上试试——那边 910B 的卡更多。

---

## 第二阶段：910B 尝试，效果不理想

ARM 架构的 910B 集群上已经有 Qwen3-Omni 的 transformers 推理环境（torch_npu 2.7.1），但没有 vLLM，也没有 decord，视频读取后端只能用 torchvision。

这里遇到的核心问题是**显存装不下模型**。Qwen3-Omni-30B-A3B 的 safetensors 文件总共 66GB，但每张 910B 卡只有 61GB HBM。

陆续试了几种方案：

### 方案一：`low_cpu_mem_usage=True` 加载后 `.to(npu:0)`

先把模型装到 CPU 内存，再迁到单卡 NPU。结果 `.to(npu:0)` 时直接 OOM，因为 66GB 超过了 61GB 的上限。

### 方案二：`device_map="auto"` 8 卡自动分片

模型成功加载，自动分配到 6 张卡，但推理时触发 OOM——模型分散到太多卡后，每卡上权重少了，但 KV cache 和中间激活值还是需要大量显存，反而更紧张。

### 方案三：手动 `device_map` 2 卡分片

尝试手动指定前 24 层到 npu:0、后 24 层到 npu:1，但用 `ASCEND_VISIBLE_DEVICES="0,1"` 限卡没生效，NPU count 还是 8，分片计算出错。改用 `ASCEND_RT_VISIBLE_DEVICES="0,1"` 后设备数确实变成了 2，但本机的 NPU 卡被其他用户占用，实际可用显存只有 2.28GB，照样 OOM。

最终结论是：本机无法测试，需要提交到集群独占节点验证。最终提交了 `NUM_GPU=2` 的集群任务，`device_map="auto"` + `max_memory={0:"50GiB",1:"50GiB"}`，但跑出来效果不理想——模型推理结果不稳定，精度问题怀疑与 910B 对该模型的算子支持不完整有关。

最终放弃 910B 方案，返回 x86。

---

## 第三阶段：换 V100，从环境到推理逐层踩坑

回到 x86 后，这次分到的是 5 节点 × 8 卡 = 40 张 V100-48G，卡数多了，但 V100 是 Volta 架构（Compute Capability 7.0），与 A100 的 Ampere 架构（CC 8.0+）有根本性差异。接下来是两天的连续排障。

### 坑1：镜像启动被拦截

第一个问题出现在任务提交阶段，容器直接起不来：

```
nvidia-container-cli: requirement error: unsatisfied condition: cuda>=12.4
```

原因是沿用的镜像 `cuda12.4.1-rebuild` 启动时会硬性检查宿主机驱动版本，而 V100 节点的驱动 510.47.03 只支持到 CUDA 11.6，驱动版本检查直接过不了。

解决办法是换低门槛镜像 `nvidia-cuda:10.2-cudnn7-devel-ubuntu16.04` 绕过启动检查——但这埋下了后续 glibc 版本不足的隐患。

这里有个认知需要厘清：**GPU 驱动版本是宿主机物理节点决定的，不是镜像决定的，换镜像改不了驱动**。镜像只控制容器内部的 glibc、CUDA toolkit、PyTorch 版本，无法改变宿主机上安装的 GPU 驱动。

### 坑2：glibc 太旧，import torch 直接崩

换了低版本镜像后，`import torch` 报：

```
ImportError: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.28' not found
```

Ubuntu 16.04 的 glibc 是 2.23，而现代 PyTorch 要求 2.28，glibc 是操作系统底座库，容器里无法简单升级。

glibc 和 CUDA 没有直接关系，但通过**镜像选择**绑在了一起：新镜像（CUDA 12.4+）glibc 够新但驱动检查过不了，旧镜像（CUDA 10.2）驱动检查能过但 glibc 太旧——两个约束只能通过镜像一起选，找不到完美交叉点。

最终换用 `centos7-glibc_2.40` 镜像解决，这个镜像 glibc 足够新，同时对 CUDA 驱动版本没有强制检查。

### 坑3：V100 节点驱动太旧，CUDA 不可用

换镜像后，glibc 问题解了，但 `torch.cuda.is_available()` 返回 False：

```
The NVIDIA driver on your system is too old (found version 11060).
```

计算节点的驱动 510.47.03 支持到 CUDA 11.6，而 PyTorch cu128 需要 CUDA 12.x。`module load cuda/12.2` 加载的是 CUDA toolkit（用户态软件），改变不了宿主机的 GPU 驱动（内核模块）。

这个只能找管理员升级 V100 节点驱动到 535.54.03（支持 CUDA 12.2）。

### 坑4：PATH 被覆盖，基础命令全找不到

沿用同事的环境脚本，发现 `uname`、`mkdir` 等基础命令都报 `command not found`。原因是该脚本用 `=` 直接覆盖了 PATH 而非追加，`/bin`、`/usr/bin` 从 PATH 里消失了。加上这个脚本还会 `source .bashrc`（属于另一个用户，没有修改权限），`conda activate` 也会触发 `.bashrc`，多重破坏。

最终方案是把别人的 conda 环境复制到自己目录，新建环境脚本，不 `source .bashrc`，不 `source activate`，直接 `export PATH` 和 `CONDA_PREFIX`。**别人的环境脚本不可靠，只能自建**。

### 坑5：FlashAttention 不支持 V100

驱动和环境搞定后，模型加载阶段报：

```
RuntimeError: FlashAttention only supports Ampere GPUs or newer.
```

V100 是 Volta 架构（CC 7.0），FlashAttention 要求 Ampere+（CC 8.0+）。vLLM 主模型部分能自动回退到 XFormers，但 audio_tower 走的是 transformers 自己的 FlashAttention 路径，没有回退机制。

直接传 `attn_implementation="eager"` 参数不行，vLLM 的 `LLM` 类不支持这个参数；monkey-patch 也不可靠，因为 vLLM worker 是子进程。

最终方案是：把模型 config 复制到自己有写权限的目录，修改 `config.json` 中的 `_attn_implementation="eager"`，权重文件用 symlink 指向原始目录。既绕过了权限问题，也不需要拷贝几十 GB 的权重文件。

```bash
# 复制 config 到自己目录
cp -r /original/model/path /your/path/model_v100
# 删除权重文件
rm /your/path/model_v100/model*.safetensors
# 创建 symlink 指向原始权重
ln -s /original/model/path/model*.safetensors /your/path/model_v100/

# 修改 config.json
# _attn_implementation: "eager"
# text_config._attn_implementation: "eager"
# audio_config._attn_implementation: "eager"
```

### 坑6：spawn 多进程需要 `if __name__ == '__main__':`

在 V100 上启动多实例时，遇到了奇怪的报错：

```
RuntimeError: An attempt has been made to start a new process before the
current process has finished its bootstrapping phase.
```

原因是 vLLM 在检测到 CC < 8.0 时，日志里明确写了：

```
We must use the `spawn` multiprocessing start method.
```

Python 的 `spawn` 模式（不同于 `fork`）启动子进程时会重新 import 主模块，如果主模块顶层有创建进程的代码（如 `LLM(...)` 初始化），子进程又会执行这些代码，无限递归创建进程。原始脚本把所有逻辑都写在模块顶层，A100 上用 `fork` 模式不受影响，换到 V100 就爆了。

解决方法是把主逻辑包进 `def main()` 函数，加 `if __name__ == '__main__':` 保护：

```python
import os
# 环境变量必须在 if __name__ == '__main__' 之前设置
# spawn 子进程 import 时也需要这些变量
os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
os.environ["FLASH_ATTENTION_FORCE_BUILD"] = "FALSE"

def main():
    llm = LLM(model=MODEL_PATH, ...)
    # 推理循环
    ...

if __name__ == '__main__':
    main()
```

### 坑7：Triton fused_moe kernel 在 V100 上编译失败

修完 spawn 问题后，模型能成功加载（30.23 GiB），但在 KV cache profile 阶段崩溃：

```
RuntimeError: PassManager::run failed
```

调用链追下去，是 vLLM 的 fused_moe 模块触发了 Triton JIT 编译，Triton 在将 MLIR lowering 到 LLVM IR 时，V100 的 CC 7.x 导致编译失败。

之前已有人尝试把 Triton kernel 的 `compute_type` 从 `float16` 改为 `float32`，但这不够用——Triton 的 LLVM 后端在任何 `compute_type` 下都会在 V100 上失败，是结构性问题。

最终方案是修改 conda 环境的 `sitecustomize.py`（位于 site-packages，所有 Python 进程启动时自动执行），通过 import hook 在 `vllm.model_executor.layers.fused_moe.fused_moe` 模块加载时替换 `dispatch_fused_experts_func`，让它返回纯 PyTorch 实现而非 Triton kernel。

这里有个关键的 Python 机制：`fused_experts` 函数内部对 `dispatch_fused_experts_func` 的引用是通过模块的 `__globals__` 在运行时查找的，所以替换 `mod.dispatch_fused_experts_func` 能直接影响已定义函数的行为，不需要修改 vLLM 源码。sitecustomize.py 放在 site-packages 中，spawn 子进程也会自动执行，天然解决了多进程的兼容性问题。

核心 patch 代码：

```python
# sitecustomize.py
def _pytorch_fused_experts(hidden_states, w1, w2, topk_weights, topk_ids, ...):
    """纯 PyTorch MoE：逐 expert 迭代，避免 Triton 编译"""
    num_tokens, hidden_size = hidden_states.size()
    E = w1.size(0)
    out = torch.zeros(num_tokens, hidden_size, ...)
    
    for expert_idx in range(E):
        expert_w1 = w1[expert_idx]
        expert_w2 = w2[expert_idx]
        expert_mask = (topk_ids == expert_idx)
        if not expert_mask.any():
            continue
        
        gate_proj = F.linear(hidden_states, expert_w1)
        intermediate = F.silu(gate_proj[:, :intermediate_size]) * gate_proj[:, intermediate_size:]
        expert_output = F.linear(intermediate, expert_w2)
        
        for k in range(top_k_num):
            token_mask = expert_mask[:, k]
            if not token_mask.any():
                continue
            weights = topk_weights[:, k]
            out[token_mask] += expert_output[token_mask] * weights[token_mask].unsqueeze(-1)
    
    return out

# Import hook 替换 dispatch_fused_experts_func
class _V100MoePatchFinder:
    def find_module(self, fullname, path=None):
        if fullname == "vllm.model_executor.layers.fused_moe.fused_moe":
            return self
        return None
    
    def load_module(self, fullname):
        # ... 加载模块后替换函数
        mod.dispatch_fused_experts_func = _patched_dispatch_fused_experts_func
        return mod

sys.meta_path.insert(0, _V100MoePatchFinder())
```

### 坑8：多实例端口冲突

MoE patch 生效后，每节点 4 个实例同时启动，其中一个实例报：

```
RuntimeError: EADDRINUSE
```

原因是 `torch.distributed.init_process_group` 做 TCP rendezvous 时端口随机选择，多实例之间撞了端口。

踩了一个具体的坑：误以为设置 `MASTER_PORT` 能解决，但 vLLM 读取的是 `VLLM_PORT`（见 `vllm/utils/__init__.py:_get_open_port()`），设置 `MASTER_PORT` 完全不生效。

修改启动脚本，为每个实例计算唯一端口：

```bash
# 为每个实例分配不同的端口，避免 TCP rendezvous 端口冲突
# 基础端口 29500 + 节点编号*10 + 本地编号，确保全局唯一
VLLM_PORT=$((29500 + NODE_RANK * 10 + LOCAL_ID))

CUDA_VISIBLE_DEVICES=$CUDA_DEV VLLM_PORT=$VLLM_PORT python vllmtest_1.py \
    --shard $SHARD_ID --num_shards $NUM_SHARDS
```

### 坑9：torchvision fallback 路径 video_fps KeyError

推理过程中部分视频报 `ERROR: 'video_fps'`，追查是 decord 读取某些视频失败时 fallback 到 torchvision，但 `torchvision.io.read_video` 对部分视频格式返回的 info 字典里没有 `video_fps` 键，直接访问 `info["video_fps"]` 抛 KeyError。

修复方式是改视频读取代码的 torchvision fallback 路径，对 fps 做防御性处理：

```python
total_frames = video.size(0)
video_fps = info.get("video_fps", None)
if video_fps is None or video_fps <= 0:
    # torchvision 对某些视频格式不返回 video_fps
    # 此时用 decord 作为 fallback 获取 fps
    try:
        import decord
        vr = decord.VideoReader(video_path)
        video_fps = vr.get_avg_fps()
        del vr
    except Exception:
        video_fps = 25.0  # 最终兜底：假设 25fps
```

---

## 速度对比：V100 比 A100 慢多少，为什么

所有问题解决后，跑出了实测数据：

| 指标 | A100（16卡，8实例） | V100（40卡，20实例） |
|------|:---:|:---:|
| 单实例速度 | 5.08 条/分钟 | 0.95 条/分钟 |
| 合计速度 | 40.6 条/分钟 | 19.1 条/分钟 |
| 估算总时间（52万条） | ~9 天 | ~19 天 |

**V100 单实例比 A100 慢了 5.3 倍**，合计速度 20 个实例才勉强追上 A100 8 个实例速度的一半。

原因是 V100 的硬件限制触发了**级联回退**：

1. **Triton fused_moe 不可用 → 纯 PyTorch MoE（慢 3-4 倍）**：这是最主要的瓶颈。Qwen3-Omni-30B-A3B 是 MoE 结构，每次 forward 有多层 MoE，每层 128 个 expert、top-8 路由。A100 上 Triton 把所有 expert 的计算融合在少量 GPU kernel 里；V100 上纯 PyTorch 实现要循环 128 次 `F.linear` + `F.silu`，kernel launch 开销巨大。

2. **FlashAttention 不可用 → XFormers（慢 1.2-1.5 倍）**：视频+音频的输入序列很长，attention 计算占比大，XFormers 相比 FA2 IO 效率更低。

3. **vLLM V1 Engine 不可用 → V0 Engine（慢 1.1-1.2 倍）**：V0 是旧版引擎，调度效率略低。

4. **bfloat16 不可用 → float16**：对速度影响极小，主要是数值精度问题。

理论估算 3.96~7.2 倍，实测 5.3 倍，在范围内。这些都是**结构性限制，不是优化参数能绕过去的**。

---

## 几个可以直接复用的经验

### 1. 选镜像要同时看 glibc 和 CUDA

镜像把操作系统（含 glibc）和 CUDA runtime 打包在一起，选镜像时实际上在同时选两样东西。GPU 驱动是宿主机物理节点决定的，换镜像改不了驱动，但驱动决定了哪些 CUDA 版本可用，这三者需要一起考虑。

### 2. V100 部署 MoE 模型几乎是陷阱

Triton 对 CC 7.x 的 LLVM 后端支持不完善，fused_moe kernel 编译会失败，必须回退到纯 PyTorch 实现，而纯 PyTorch 的逐 expert 循环相比 fused kernel 慢 3-4 倍。如果模型是 MoE 结构，V100 的实际效率远低于纸面算力。

### 3. vLLM spawn 模式要求 `if __name__ == '__main__':`

CC < 8.0 时 vLLM 强制用 spawn 多进程，Python 的 spawn 模式下子进程会重新 import 主模块，主逻辑必须放在 `if __name__ == '__main__':` 保护内。这不是 vLLM 特有的要求，是 Python spawn 模式的通用要求，但 A100 上 fork 模式不会触发，容易被忽视。

### 4. vLLM 多实例端口用 `VLLM_PORT` 不是 `MASTER_PORT`

vLLM 通过 `envs.py` 定义自己的端口变量，读的是 `VLLM_PORT`，设置 `MASTER_PORT` 无效。

### 5. sitecustomize.py 是全局 patch 的可靠位置

放在 conda 环境的 site-packages 里，所有 Python 进程（包括 spawn 子进程）启动时都会自动执行，不需要改 vLLM 源码，适合做框架层的兼容性 patch。

---

## 总结

两周内在三种硬件（A100、910B、V100）上折腾同一个模型，结论是：**模型对硬件的兼容性不是线性的，旧架构硬件的实际效率可能远低于纸面算力，而且踩的坑是成链式出现的——解决一个会暴露下一个，需要逐层排查**。

最终 V100 方案虽然跑通了，但速度上 40 张 V100 还不如 16 张 A100，这个教训在选型阶段就应该更认真地评估架构兼容性，而不是只看卡数。

---

## 参考资料

- vLLM 官方文档：https://docs.vllm.ai/
- Triton 编译器：https://github.com/openai/triton
- Qwen 官方仓库：https://github.com/QwenLM/Qwen2.5
- FlashAttention：https://github.com/Dao-AILab/flash-attention

---

**本文同步发布于**：
- 知乎：https://zhuanlan.zhihu.com/p/2055613810233365788
- 掘金：（待发布）

如果你也在做大模型部署，遇到过类似的硬件兼容性问题，欢迎在 GitHub Issues 中交流讨论，或在知乎文章下评论。
