# 在 Apptainer 中运行 Nano-vLLM 示例

仓库根目录的 `run.sh` 调用 `/data1/liyifan/vllm-learning/run.sh`，共用已有的 `python312-dev.sif`、Python 3.12 虚拟环境和 `--nv` 配置。

## 进入开发环境

在服务器终端或 VS Code 的 Remote - SSH 终端中运行以下命令。

```bash
cd /data1/liyifan/nano-vllm
./run.sh
command -v python   # /data1/liyifan/vllm-learning/.venv/bin/python
```

`exit` 返回宿主机。也可以从任意目录直接运行 `/data1/liyifan/nano-vllm/run.sh python -V`。启动器将工作目录设为仓库根目录，将仓库和 `flash_attn`、`xxhash` 所在的依赖目录加入容器的 `PYTHONPATH`，并默认只读挂载 `/data1/liyifan/模型`。

交互式 Bash 会加载个人 `~/.bashrc`。本项目入口只在容器中关闭 Conda 的 `base` 自动激活，保留共享启动器放在 `PATH` 首位的虚拟环境。VS Code 通过 Remote - SSH 打开宿主机时，解释器选择器属于宿主机。在集成终端里运行 `./run.sh python 文件名.py` 会使用容器解释器。

## 运行示例

已在 GPU 2（RTX 3090）上实测生成两条结果。首次执行会预热模型并编译部分算子，进度条可能稍后才出现。

```bash
cd /data1/liyifan/nano-vllm
nvidia-smi

sed 's|^    path = .*|    path = "/data1/liyifan/模型/Qwen3-0.6B"|' example.py |
  CUDA_VISIBLE_DEVICES=2 ./run.sh python -B -u -
```

- 把 `CUDA_VISIBLE_DEVICES=2` 改成空闲的 GPU 编号。脚本创建的是单卡 Nano-vLLM 引擎。
- `sed` 只在送进 Python 的代码中替换模型路径。仓库中的 [example.py](../example.py) 目前指向 Qwen3-VL，实测会在 [Config.__post_init__](../nanovllm/config.py) 读取 `max_position_embeddings` 时失败。这个字段在 Qwen3-VL 的 `text_config` 里，而 [ModelRunner](../nanovllm/engine/model_runner.py) 固定构造文本版 `Qwen3ForCausalLM`。
- 运行成功时会打印两条 `Completion:`。

## 依赖或权重缺失时

给 Nano-vLLM 单独补齐 `flash_attn` 和 `xxhash`。下面的 wheel 对应这台容器里的 PyTorch 2.9、CUDA 12、Python 3.12 和 C++11 ABI，安装目标独立于原有的 vLLM 虚拟环境。 [FlashAttention 官方发行页](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)

```bash
runner=/data1/liyifan/vllm-learning/run.sh
wheel='flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
bash "$runner" python -m pip install --no-deps \
  --target "$HOME/.cache/nano-vllm/apptainer/deps" \
  'xxhash==3.6.0' \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/$wheel"
```

文本模型约 1.5 GB。 [Qwen3-0.6B 模型文件](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main)

```bash
APPTAINER_BIND='/data1/liyifan/模型:/data1/liyifan/模型' \
  APPTAINERENV_HF_HUB_DISABLE_XET=1 \
  bash /data1/liyifan/vllm-learning/run.sh hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir /data1/liyifan/模型/Qwen3-0.6B \
  --include '*.json' 'merges.txt' 'model.safetensors'
```
