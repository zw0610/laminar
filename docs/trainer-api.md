# Laminar Trainer API and Service Design

English | [简体中文](trainer-api-cn.md)

Laminar provides a standalone Trainer Service. The Megatron backend is implemented, and the veOmni backend is planned.

The trainer modules run without importing verl. Existing recipes still use their original training entry points.

For setup instructions and a sample client, see [Run the Trainer Service with Megatron on one GPU](#run).

## 1. Public API

### 1.1 Training methods

When you call a method, the client submits a request and immediately returns a `TrainerFuture[T]`. The table lists the type `T` of the result you receive when the future completes.

| Method | Behavior | Result type |
| --- | --- | --- |
| `forward(batch, loss_fn, **kwargs)` | Run a forward pass without computing gradients. Leave accumulated gradients intact. | `ForwardBackwardOutput` |
| `forward_backward(batch, loss_fn, **kwargs)` | Run forward and backward passes on one batch and add its gradients to the accumulated gradients. | `ForwardBackwardOutput` |
| `optim_step(optim_params=None)` | Apply the accumulated gradients in one optimizer step, then clear them. | `OptimStepResponse` |
| `train_step(batch, loss_fn, optim_params=None, **kwargs)` | Clear existing gradients, run forward and backward passes on the entire batch, take one optimizer step, and clear gradients again. | `TrainStepOutput` |
| `save_checkpoint(global_step)` | Save the trainer state and label the checkpoint with the caller's `global_step`. | `SaveWeightsResponse` |
| `get_session_state(session_id)` | Return the current session's gradient accumulation state. | `SessionState` |

Suppose you start with no accumulated gradients and call `forward_backward(A, "ppo")`.

- If you then call `forward_backward(B, "ppo")` followed by `optim_step()`, the update uses the accumulated gradients from A and B.
- If you instead call `train_step(B, "ppo")`, the trainer clears the gradients from A and updates the model using only B.

### 1.2 Inputs

- **`batch`** is a `NeoTensorDict`, a Laminar subclass of `NeoProto`. It maps field names to references in storage and reads the tensors only when you call `to_local()` or `materialize()`. A `NeoTensorDict` does not require any specific training fields.
- **`loss_fn`** names a predefined loss. Call `forward(batch, "cross_entropy")` to recompute target-token log probabilities. `"ppo"` and `"gspo"` are supported when optimizing the policy network. Each loss reads the fields it needs and accepts extra options through `**kwargs`.
- **`optim_params`** overrides optimizer settings for a single update. With Megatron, the only supported override is the learning rate. Pass `optim_params={"lr": lr}` to set it for this update. Otherwise, the trainer uses the learning rate set at initialization. The trainer manages the optimizer. The caller manages the learning rate scheduler.

### 1.3 Asynchronous calls and results

The caller can submit requests in sequence and prepare the next batch while training runs. Synchronous code gets the result with `future.result(timeout=None)`. Asynchronous code uses `await future`.

Python `Protocol` classes define the public interfaces for `TrainerFuture[T]` and the result types below. These interfaces are common to the Megatron backend and the planned veOmni backend.

| Result type | Fields |
| --- | --- |
| `ForwardBackwardOutput` | `loss_fn_output_type: str` identifies the output type. `loss_fn_outputs: NeoTensorDict` holds references to the outputs for the entire batch. `metrics: dict[str, float]` holds aggregate metrics. |
| [`OptimStepResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/optimstepresponse/) | `metrics: Optional[dict[str, float]]` holds metrics for this optimizer step. |
| `TrainStepOutput` | `metrics: dict[str, float]` includes loss and gradient norm. `skipped_iter: bool` indicates whether the optimizer skipped the update. |
| [`SaveWeightsResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsresponse/) | `path: str` is the checkpoint path or URI. `type: Optional[Literal["save_weights"]]` is an optional type tag. |
| `SessionState` | `accumulated_batch_size: int` counts samples from completed requests whose gradients are still accumulated. It excludes queued and in-flight requests. |

`forward` and `forward_backward` share the same result type. After recomputing log probabilities, the caller can attach the output reference directly to the original batch.

```python
result = await trainer.forward(batch, loss_fn="cross_entropy")
batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
```

For the planned Tinker integration, the caller will branch on the backend to handle Tinker inputs and outputs. Convert the result of `batch.to_local()` to [`list[Datum]`](https://tinker-docs.thinkingmachines.ai/tinker/losses/) and convert [Tinker's per-sample `list[dict[str, TensorData]]`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/forwardbackwardoutput/) to a `NeoTensorDict` organized by field. Native Tinker objects that satisfy the public interfaces can be used directly.

## 2. Trainer Service

### 2.1 Processes and communication

**The Trainer Service consists of a dedicated HTTP server process and a group of workers.** The client runs in the calling Laminar process. This section uses the Megatron backend as an example. As in Megatron pretraining, a distributed launcher such as `torchrun` starts the workers.

```mermaid
flowchart LR
    subgraph Service["Trainer Service"]
        H["HTTP Server<br/>asyncio.Queue"]
        subgraph Workers["Megatron Workers"]
            R["Global Rank 0"] -->|"Broadcast commands and metadata over Gloo"| W["Other workers"]
            W -->|"Output references and metrics"| R
        end
        R -->|"Long poll /internal/next"| H
        H -->|"Command or idle signal"| R
        R -->|"Return result or error via /internal/result"| H
    end
    C["Laminar Client"] <-->|"HTTP"| H
    Workers <-->|"Read and write tensors"| S[("Storage")]
```

The HTTP server maintains a FIFO `asyncio.Queue` in its own process. **Only global rank 0 polls for commands.** At most one long poll is active at a time, regardless of the number of workers.

| Internal HTTP endpoint | Purpose |
| --- | --- |
| `/internal/next` | Global rank 0 long-polls for the next command. The server waits with `await asyncio.wait_for(queue.get(), timeout=...)` and can still accept new requests during the wait. |
| `/internal/result` | Global rank 0 sends the result or error with its `request_id`. The server forwards it to the client to complete the corresponding future. |

At startup, the workers create a **Gloo process group** spanning all ranks. Global rank 0 uses [`torch.distributed.broadcast_object_list`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/distributed_c10d.py#L3925-L3966) to broadcast the command, arguments, and full `NeoTensorDict` metadata, including storage references. Serialization, broadcast, and deserialization use host memory. Model training uses **NCCL** for communication. Workers read input tensors from **storage** and write output tensors back to it.

Object broadcast is a blocking call. The server's long-poll timeout should be shorter than both the HTTP request timeout and the Gloo process group timeout. If no command arrives before the timeout, the server returns an idle signal. Global rank 0 broadcasts it to all ranks and starts the next long poll. An idle signal does not trigger training or change the session state. HTTP communication failures are treated as errors.

### 2.2 Request execution and data loading

Each trainer has a single session that lasts for its lifetime. The service executes requests in the order the client submits them (FIFO). If a request fails during execution, the service aborts all requests queued behind it. Each failed or aborted request reports an error through its own future.

Each worker runs a training loop. The outer `DataLoader` uses a custom `IterableDataset` that yields one request at a time. Megatron's inner data iterator yields one micro-batch at a time.

1. **Enqueue the request.** The client sends requests to the HTTP server in the background, in submission order. Once the server confirms that a request is queued, the client can send the next one without waiting for training to finish.
2. **Fetch the command.** When the outer loop needs the next request, global rank 0 calls `/internal/next`. All ranks participate in Gloo broadcasts in the same order, so each worker's outer `DataLoader` yields the same command.
3. **Execute the command.** The worker selects the execution path based on the operation.
   - For `forward`, `forward_backward`, and `train_step`, the worker selects sample references for its data-parallel (DP) rank and slices the metadata into micro-batches. The inner iterator consumes only the current request's micro-batches. `QueueDataset` calls `to_local()` on demand to read tensors from storage into a native `TensorDict`.
   - The outer loop handles `optim_step`, `save_checkpoint`, and `get_session_state` directly, without reading training data.
4. **Return the result.** Workers write output tensors to storage. Global rank 0 collects the output references, metrics, or state and sends them to `/internal/result`. The outer loop fetches the next request only after the current request succeeds.

`forward_backward` retains gradients after consuming the batch. Only `optim_step` and `train_step` trigger an optimizer step.

### 2.3 Model loading and training

- **Initial model load.** Megatron-Bridge's [`AutoBridge`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.6.2/src/megatron/bridge/models/conversion/auto_bridge.py#L573-L629) converts the model configuration and loads Hugging Face (HF) weights. The trainer uses Bridge only for model loading.
- **Training.** Laminar runs the outer training loop. Megatron-Core handles distributed initialization, model parallelism, forward and backward passes, optimizer steps, and distributed checkpoints.
- **Gradient normalization.** The trainer uses `token-mean` normalization. If an update spans multiple `forward_backward` requests, the trainer normalizes the accumulated gradients by the total number of tokens contributing to the loss across all requests and DP ranks. `SessionState` still counts samples.

### 2.4 One RL training iteration

Suppose the recipe collects 128 trajectories in one round of sampling and updates the model every 32 trajectories. In this example, one recipe `global_step` includes four optimizer steps.

1. Laminar reads `rollout_log_probs`, rewards, and masks from the rollout results and computes advantages.
2. The caller runs `forward(batch, "cross_entropy")` once on all 128 trajectories. Before any updates, workers run a forward pass without gradients using [`forward_only=True`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.19.2/megatron/rl/rl_utils.py#L1449-L1527). They align target-token log probabilities with the responses, preserve the original sample order, and write the results to storage.
3. The caller assigns the `logprobs` reference to `old_log_probs`. If rollout correction is enabled, the caller computes correction weights and masks from `old_log_probs` and `rollout_log_probs` over the full batch and adds them to the batch before splitting it.
4. The caller splits the batch into four mini-batches and calls `train_step` on each in turn. All four updates reuse the same `forward` result. Each training forward pass computes log probabilities under the current model. The trainer uses them to compute the PPO or GSPO loss and runs backpropagation.

The caller splits the batch into **mini-batches**, each containing the samples for one optimizer step. The trainer splits each worker's local data into **micro-batches**. A micro-batch is the data a worker feeds to the model in one pass.

If the recipe advances the learning rate scheduler once per `global_step`, the caller passes the same `optim_params={"lr": lr}` to all four `train_step` calls and advances the scheduler after the fourth update. When accumulating gradients with `forward_backward`, the caller passes the learning rate for the update to `optim_step`.

### 2.5 Saving and resuming

The caller invokes `save_checkpoint(global_step)` after an optimizer step. The trainer saves the model, optimizer, random number generator states, and step counters. The future resolves to a `SaveWeightsResponse` whose `path` field contains the checkpoint directory. Saving with pending accumulated gradients raises an error and aborts the session.

To resume, pass that directory to `--resume-from` and use the original HF configuration, process count, and parallelism settings.

The caller saves and restores the learning rate scheduler and data loading progress at the same `global_step`. The trainer tracks its optimizer step count separately from the recipe's `global_step`.

<a id="run"></a>

## 3. Run the Trainer Service with Megatron on one GPU

### 3.1 Launch the service and client

On Linux with CUDA, run `uv sync --locked --extra megatron --extra dev`. If you run the trainer on its own in a separate environment, you can add `--no-install-package verl` to this command. Existing recipes still require verl. In each of the three terminals below, run `source .venv/bin/activate` from the repository root.

In the first terminal, start the HTTP server as a single process.

```bash
python -m laminar.trainer.server --port 8080
```

In the second terminal, set `MODEL_PATH` to a Hugging Face text model directory that Megatron-Bridge supports. Then launch the worker. If you omit `--backend`, the worker uses `megatron`.

```bash
torchrun --standalone --nproc-per-node=1 -m laminar.trainer.worker \
  --backend megatron \
  --url http://127.0.0.1:8080 --model-path "$MODEL_PATH" \
  --storage-dir /tmp/laminar/tensors --checkpoint-dir /tmp/laminar/checkpoints \
  --micro-batch-size 1 --lr 1e-6
```

In the third terminal, run this Python example. It recomputes the old log probabilities for two samples, performs one GSPO update, and saves a checkpoint.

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

`FileStorage` uses a shared directory that the client and every worker can read and write. Slices, concatenations, and assignments share the underlying files. Wait for all requests that use these references to finish before calling `release()` on the original inputs and outputs. **Releasing a batch deletes all files it references and invalidates every alias of those files.** In this example, `batch` already holds the output reference, so a single `batch.release()` is sufficient.

### 3.2 Input fields and limits

Let B be the batch size, S the sequence length, and R the width of the response window.

| Field | Shape | Usage |
| --- | --- | --- |
| `input_ids` | [B, S] | Integer token IDs. The last R columns form the response window. |
| `attention_mask`, `position_ids` | [B, S] | Both are optional. Without `attention_mask`, all positions are valid. Position IDs must be consecutive across valid tokens. |
| `response_mask` | [B, R] | Selects the tokens that contribute to the loss. Each selected token must have preceding context. |
| `old_log_probs`, `advantages` | [B, R] | Required for PPO and GSPO. Optionally supply `rollout_is_weights` with the same shape. |
| `weights` | [B, R] | Optional cross-entropy weights. |

- The trainer uses BF16 and dense causal attention. It supports left and right padding. Packed independent sequences and multimodal position IDs are currently unsupported. Long-sequence memory usage and multi-GPU throughput still need validation on the target model.
- The parallelism options `--tp`, `--pp`, `--cp`, and `--ep` each default to 1. B must be a positive multiple of the DP group size. The last local micro-batch may be smaller than `--micro-batch-size`.
- Each server handles one client and one worker group. By default, it listens only on the local host. For multiple hosts, use a trusted network, set the same `LAMINAR_TRAINER_TOKEN` on the server, client, and workers, and configure reachable `--host` and `--url` values.
- The server aborts the entire session if a worker reports an error or if the request at the front of the queue receives no result within `--worker-timeout` (default 1,800 seconds). If you cannot tell whether an update took effect, restart the service and resume from the latest successful checkpoint to avoid applying the update twice.

### 3.3 Tests

```bash
python -m pytest -q tests/test_trainer*_on_cpu.py
torchrun --standalone --nproc-per-node=1 -m pytest -q tests/test_trainer_megatron_on_gpu.py
```

The CPU tests use a live HTTP server, two Gloo processes, and a small PyTorch model to verify request handling. The GPU test creates a small Llama model, compares HF and Megatron log probabilities, and checks gradient accumulation and checkpoint recovery. You can set `--nproc-per-node` to 2 to compare the two DP ranks' outputs on the same sample after an update.

## 4. Add a training backend

The public API, HTTP transport, worker request loop, data loading, token alignment, and loss computation live in `src/laminar/trainer/`. The Megatron backend keeps its training engine in `backends/megatron/engine.py` and its model loading, optimizer initialization, and checkpoint code in `backends/megatron/setup.py`.

The worker loads the backend package named by `--backend`. To add veOmni, implement the engine and expose two functions in `backends/veomni/__init__.py`. No registration in shared code is required.

- `add_arguments(parser)` defines backend-specific command-line options. The worker handles `--backend`, `--url`, `--storage-dir`, and `--micro-batch-size`.
- `build_engine(**kwargs)` receives only the backend's arguments, initializes the default distributed process group, and returns an engine that implements `worker.Engine`.

Once the backend is implemented, you can run `python -m laminar.trainer.worker --backend veomni --help` to see its options. The caller continues to use the same Trainer API.
