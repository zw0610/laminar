# Laminar Trainer API 与服务设计

[English](trainer-api.md) | 简体中文

Laminar 提供独立的 Trainer Service。Megatron 后端已实现，veOmni 后端计划后续接入。

Trainer 模块无需导入 verl。现有 recipe 仍使用原有训练入口。

[第三部分](#run) 介绍如何使用 Megatron 后端在单卡上启动 Trainer Service，并给出客户端示例。

## 一、公共 API

### 1. 训练接口

调用任一方法时，Client 提交请求并立即返回 `TrainerFuture[T]`。下表列出 Future 完成后得到的结果类型 `T`。

| 方法 | 操作 | 结果类型 |
| --- | --- | --- |
| `forward(batch, loss_fn, **kwargs)` | 只执行前向计算，不产生梯度，也不改变已累加的梯度 | `ForwardBackwardOutput` |
| `forward_backward(batch, loss_fn, **kwargs)` | 对一个 batch 执行前向和反向计算，将梯度累加到已有梯度上 | `ForwardBackwardOutput` |
| `optim_step(optim_params=None)` | 用已累加的梯度执行一次优化器更新，然后清空梯度 | `OptimStepResponse` |
| `train_step(batch, loss_fn, optim_params=None, **kwargs)` | 先清空已有梯度，再对整个 batch 执行前向、反向计算和一次优化器更新，最后清空梯度 | `TrainStepOutput` |
| `save_checkpoint(global_step)` | 保存 Trainer 状态，用调用方传入的 `global_step` 标记检查点 | `SaveWeightsResponse` |
| `get_session_state(session_id)` | 查询当前 session 的梯度累加状态 | `SessionState` |

假设从空梯度开始，先调用 `forward_backward(A, "ppo")`。

- 接着调用 `forward_backward(B, "ppo")` 和 `optim_step()`，使用 A 和 B 的累积梯度。
- 接着调用 `train_step(B, "ppo")`，先清空 A 的梯度，只使用 B 的梯度。

### 2. 输入

- **`batch`** 使用 Laminar 自定义的 `NeoTensorDict`。它继承 `NeoProto`，按字段名保存指向 Storage 的引用。调用 `to_local()` 或 `materialize()` 时才读取实际数据。`NeoTensorDict` 本身不限定训练字段。
- **`loss_fn`** 使用预定义名称。重算目标 token 的 log probs 时调用 `forward(batch, "cross_entropy")`。优化策略网络时，支持使用 `"ppo"` 和 `"gspo"`。各损失函数按需读取字段，额外参数通过 `**kwargs` 传入。
- **`optim_params`** 覆盖本次更新的优化器参数。Megatron 后端目前只支持覆盖学习率。传入 `optim_params={"lr": lr}` 可指定本次学习率，未指定时使用 Trainer 初始化时的默认值。Trainer 管理 Optimizer，调用方管理 LR Scheduler。

### 3. 异步调用与返回值

调用方可以连续提交请求，在训练期间准备下一批数据。同步代码通过 `future.result(timeout=None)` 获取结果，异步代码使用 `await future`。

`TrainerFuture[T]` 和下列结果类型均通过 Python 的 `Protocol` 定义公共接口，供 Megatron 和后续的 veOmni 实现共用。

| 结果类型 | 字段及含义 |
| --- | --- |
| `ForwardBackwardOutput` | `loss_fn_output_type: str` 标识输出类型，`loss_fn_outputs: NeoTensorDict` 保存整批输出的引用，`metrics: dict[str, float]` 保存汇总指标 |
| [`OptimStepResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/optimstepresponse/) | `metrics: Optional[dict[str, float]]` 保存本次优化器更新的指标 |
| `TrainStepOutput` | `metrics: dict[str, float]` 包含 loss、梯度范数等指标，`skipped_iter: bool` 表示本次是否跳过参数更新 |
| [`SaveWeightsResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsresponse/) | `path: str` 为检查点路径或 URI，`type: Optional[Literal["save_weights"]]` 为可选的类型标记 |
| `SessionState` | `accumulated_batch_size: int` 统计已完成梯度累加且梯度尚未清空的样本数，排队中和执行中的请求不计入 |

`forward` 和 `forward_backward` 共用返回类型。重算 log probs 时，调用方可以直接把输出引用挂到原 batch 上。

```python
result = await trainer.forward(batch, loss_fn="cross_entropy")
batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
```

后续接入 Tinker 时，在调用处分支处理输入和输出。将 `batch.to_local()` 的结果转换成 [`list[Datum]`](https://tinker-docs.thinkingmachines.ai/tinker/losses/)，再将 [Tinker 按样本返回的 `list[dict[str, TensorData]]`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/forwardbackwardoutput/) 转换成按字段组织的 `NeoTensorDict`。满足公共接口的 Tinker 原生对象可直接使用。

## 二、Trainer Service

### 1. 进程与通信

**Trainer Service 由一个独立的 HTTP Server 进程和一组 Worker 组成。** Client 在 Laminar 调用方运行。本节以 Megatron 后端为例。与 Megatron 预训练一样，Worker 通过 `torchrun` 等分布式启动器启动。

```mermaid
flowchart LR
    subgraph Service["Trainer Service"]
        H["HTTP Server<br/>asyncio.Queue"]
        subgraph Workers["Megatron Workers"]
            R["Global Rank 0"] -->|"Gloo 广播指令和元数据"| W["其他 Worker"]
            W -->|"结果引用和指标"| R
        end
        R -->|"/internal/next 长轮询"| H
        H -->|"指令或空闲信号"| R
        R -->|"/internal/result 回传结果或错误"| H
    end
    C["Laminar Client"] <-->|"HTTP"| H
    Workers <-->|"读写张量"| S[("Storage")]
```

HTTP Server 在自己的进程内维护一个 FIFO `asyncio.Queue`。**只有 Global Rank 0 拉取请求。** 无论 Worker 数量多少，同一时刻最多只有一个长轮询请求。

| HTTP Server 内部接口 | 用途 |
| --- | --- |
| `/internal/next` | Global Rank 0 通过 HTTP 长轮询获取下一条指令。Server 使用 `await asyncio.wait_for(queue.get(), timeout=...)` 限时等待，期间仍可接收 Client 提交的请求 |
| `/internal/result` | Global Rank 0 按 `request_id` 回传结果或错误，Server 将其返回给 Client，完成对应的 Future |

Worker 初始化时建立一个覆盖全部 rank 的 **Gloo 进程组**。Global Rank 0 使用 [`torch.distributed.broadcast_object_list`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/distributed_c10d.py#L3925-L3966) 广播指令、参数和完整的 `NeoTensorDict` 元数据（含 Storage 引用）。对象序列化、广播和反序列化均在主机内存中完成。模型训练通信继续使用 **NCCL**，输入和输出张量通过 **Storage** 读写。

对象广播是阻塞调用。Server 的长轮询超时时间应短于 HTTP 请求和 Gloo 进程组的超时时间。到期仍无指令时，Server 返回空闲信号，Global Rank 0 将其广播给所有 rank，随后发起下一次长轮询。空闲信号不触发训练，也不改变 session 状态。HTTP 通信失败按错误处理。

### 2. 请求执行与数据读取

每个 Trainer 只有一个 session，生命周期与 Trainer 一致。请求按 Client 提交顺序执行（FIFO）。某个请求执行失败时，中止后续排队请求，失败和被中止的请求均通过各自的 Future 返回错误。

每个 Worker 都运行自己的训练循环。外部 `DataLoader` 使用自定义 `IterableDataset`，每次提供一条请求。Megatron 内部的 data iterator 每次提供一个 micro-batch。

1. **入队。** Client 在后台按提交顺序向 HTTP Server 发送请求。上一条请求确认入队后即可发送下一条，无需等待训练完成。
2. **取指令。** 外层循环读取下一条请求时，Global Rank 0 调用 `/internal/next`。所有 rank 按相同顺序参与 Gloo 广播，从各自的外部 `DataLoader` 取得同一条指令。
3. **执行指令。** 根据操作类型选择执行路径。
   - `forward`、`forward_backward` 和 `train_step` 按数据并行（DP）rank 选取本地样本引用，再按 micro-batch 配置切分元数据。内部 iterator 只消费当前请求的 micro-batch。`QueueDataset` 按需调用 `to_local()`，从 Storage 读取数据并得到原生 `TensorDict`。
   - `optim_step`、`save_checkpoint` 和 `get_session_state` 由外层循环直接处理，无需读取训练数据。
4. **回传结果。** Worker 将输出张量写回 Storage。Global Rank 0 汇总结果引用、指标或状态，通过 `/internal/result` 回传。当前请求成功完成后，外层循环才读取下一条请求。

一次 `forward_backward` 消费完当前 batch 后保留梯度。只有 `optim_step` 和 `train_step` 会触发参数更新。

### 3. 模型加载与训练

- **首次加载 HF 模型。** 使用 Megatron-Bridge 的 [`AutoBridge`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.6.2/src/megatron/bridge/models/conversion/auto_bridge.py#L573-L629) 转换模型配置、加载 Hugging Face 权重。Bridge 只用于模型加载。
- **训练。** Laminar 实现外层训练循环，Megatron-Core 负责分布式初始化、模型并行、前向和反向计算、优化器更新及分布式 checkpoint。
- **梯度归一化。** 使用 `token-mean`。一次更新包含多个 `forward_backward` 请求时，按所有请求、所有 DP rank 参与 loss 计算的有效 token 总数统一归一化。`SessionState` 仍按样本数统计。

### 4. 一轮 RL 训练

假设一次采样得到 128 条 trajectory，每 32 条更新一次参数。在这个例子中，recipe 的一个 `global_step` 包含四次优化器更新。

1. Laminar 从 rollout 结果取得 `rollout_log_probs`、reward 和 mask，计算 advantage。
2. 调用方对整批 128 条 trajectory 执行一次 `forward(batch, "cross_entropy")`。Worker 使用更新前的模型以 [`forward_only=True`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.19.2/megatron/rl/rl_utils.py#L1449-L1527) 执行无梯度前向计算，将目标 token 的 log probs 按原样本顺序与 response 对齐后写入 Storage。
3. 调用方将 `logprobs` 引用挂到 `old_log_probs`。启用 rollout correction 时，调用方用整批 `old_log_probs` 和 `rollout_log_probs` 计算修正权重和 mask，并在拆分前将结果写回 batch。
4. 调用方把整批数据拆成四个 mini-batch，依次调用 `train_step`。四次更新复用同一次 `forward` 的结果。每次训练前向计算当前模型的 log probs，Trainer 据此计算 PPO 或 GSPO loss 并反向传播。

这里的 **mini-batch** 决定一次参数更新使用哪些样本，由调用方切分。**micro-batch** 是 Worker 每次送入模型的本地数据，由 Trainer 内部切分。

如果 recipe 每个 `global_step` 推进一次 LR Scheduler，调用方给四次 `train_step` 传入相同的 `optim_params={"lr": lr}`，完成四次更新后再推进 Scheduler。使用 `forward_backward` 累加梯度时，在 `optim_step` 传入本次学习率。

### 5. 保存与恢复

调用方在优化器更新完成后调用 `save_checkpoint(global_step)`。Trainer 保存模型、Optimizer、随机数状态和步数。Future 完成后返回 `SaveWeightsResponse`，其中的 `path` 字段指向检查点目录。存在未提交的累积梯度时保存会报错并中止 session。

恢复时通过 `--resume-from` 指定该目录，保留原 HF 配置、进程数和并行设置。

调用方按同一 `global_step` 保存和恢复 LR Scheduler 及数据读取进度。Trainer 的优化器更新次数和 recipe 的 `global_step` 分别记录。

<a id="run"></a>

## 三、使用 Megatron 后端在单卡上运行 Trainer Service

### 1. 启动服务和客户端

在 Linux CUDA 环境中执行 `uv sync --locked --extra megatron --extra dev`。若单独运行 Trainer，可在独立环境中给该命令加上 `--no-install-package verl`。现有 recipe 仍需安装 verl。以下三个终端均在仓库根目录执行 `source .venv/bin/activate`。

第一个终端启动单进程 HTTP Server。

```bash
python -m laminar.trainer.server --port 8080
```

第二个终端将 `MODEL_PATH` 设为 Megatron-Bridge 支持的 Hugging Face 文本模型目录，再启动 Worker。省略 `--backend` 时默认使用 `megatron`。

```bash
torchrun --standalone --nproc-per-node=1 -m laminar.trainer.worker \
  --backend megatron \
  --url http://127.0.0.1:8080 --model-path "$MODEL_PATH" \
  --storage-dir /tmp/laminar/tensors --checkpoint-dir /tmp/laminar/checkpoints \
  --micro-batch-size 1 --lr 1e-6
```

第三个终端运行下面的 Python 示例。它用两条样本重算 old log probs、执行一次 GSPO 更新并保存 checkpoint。

```python
import torch
from tensordict import TensorDict

from laminar.trainer import FileStorage, NeoTensorDict, TrainerClient

storage = FileStorage("/tmp/laminar/tensors")
data = TensorDict(
    {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7]]),
        "response_mask": torch.ones(2, 2, dtype=torch.bool),
        "advantages": torch.tensor([[1.0, 1.0], [-1.0, -1.0]]),
    },
    batch_size=[2],
)
batch = NeoTensorDict.from_tensordict(data, storage)
with TrainerClient("http://127.0.0.1:8080", storage) as trainer:
    old = trainer.forward(batch, "cross_entropy").result()
    batch["old_log_probs"] = old.loss_fn_outputs["logprobs"]
    step = trainer.train_step(batch, "gspo", optim_params={"lr": 1e-6}).result()
    print(step.metrics)
    print(trainer.save_checkpoint(1).result().path)
batch.release()
```

`FileStorage` 使用 Client 和所有 Worker 都能读写的共享目录。切片、拼接和赋值共享文件。所有消费这些引用的请求完成后，对原始输入和输出调用 `release()`。**释放一个 batch 会删除它引用的所有文件，指向这些文件的其他引用也会失效。** 示例中 `batch` 已包含输出引用，只需调用一次 `batch.release()`。

### 2. 输入与运行限制

B 表示 batch size，S 表示序列长度，R 表示 response 窗口的宽度。

| 字段 | 形状 | 用法 |
| --- | --- | --- |
| `input_ids` | [B, S] | 整数，最后 R 列是 response 窗口 |
| `attention_mask`、`position_ids` | [B, S] | 两者均可选。省略 `attention_mask` 时所有位置有效。有效 token 的位置编号须连续 |
| `response_mask` | [B, R] | 选中参与 loss 的 token。每个被选中的 token 必须有前文 |
| `old_log_probs`、`advantages` | [B, R] | PPO、GSPO 必填。另可传入同形状的 `rollout_is_weights` |
| `weights` | [B, R] | 可选的交叉熵权重 |

- 当前使用 BF16 和稠密因果注意力。支持左右 padding，暂不支持拼接多段独立序列或多模态位置编码。长序列显存和多卡吞吐需在目标模型上验证。
- 并行参数为 `--tp`、`--pp`、`--cp`、`--ep`，默认均为 1。B 须为 DP 大小的正整数倍。本地尾批可以小于 `--micro-batch-size`。
- 一个 Server 对应一个 Client 和一组 Worker。默认只监听本机。跨主机使用时请在可信网络中运行，为三方设置相同的 `LAMINAR_TRAINER_TOKEN`，并配置可达的 `--host` 和 `--url`。
- 队首请求等待结果超过 `--worker-timeout`（默认 1800 秒）或 Worker 报错时，Server 中止整个 session。无法确认更新是否生效时，请重启服务并从最近成功的 checkpoint 恢复，避免重复更新。

### 3. 测试

```bash
python -m pytest -q tests/test_trainer*_on_cpu.py
torchrun --standalone --nproc-per-node=1 -m pytest -q tests/test_trainer_megatron_on_gpu.py
```

CPU 测试包含真实 HTTP 通信和两个 Gloo 进程，使用小型 PyTorch 模型验证请求处理。GPU 测试自动创建小型 Llama，比较 HF 与 Megatron 的 log probs，并检查梯度累加和断点恢复。将 `--nproc-per-node` 改为 2 可比较两个 DP rank 在更新后对同一样本的输出。

## 四、接入新的训练后端

公共 API、HTTP 通信、Worker 请求循环、数据读取、token 对齐和 loss 计算在 `src/laminar/trainer/`。Megatron 的训练引擎在 `backends/megatron/engine.py`，模型加载、优化器初始化和 checkpoint 在 `backends/megatron/setup.py`。

Worker 按 `--backend` 指定的包名加载后端。接入 veOmni 时，实现训练引擎并在 `backends/veomni/__init__.py` 中提供两个函数，无需在公共代码里注册。

- `add_arguments(parser)` 定义后端的启动参数。Worker 统一处理 `--backend`、`--url`、`--storage-dir` 和 `--micro-batch-size`。
- `build_engine(**kwargs)` 接收后端自己的参数，初始化默认分布式进程组，返回符合 `worker.Engine` 接口的引擎。

实现后可用 `python -m laminar.trainer.worker --backend veomni --help` 查看该后端的参数。调用方的 Trainer API 保持不变。
