# Pro6000 VLM environment

```bash
# Interactive login: conda was initialized for $HOME/.bashrc.
conda activate snooker-vlm
# Noninteractive Bash: source hook explicitly before conda activate.
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate snooker-vlm
cd $HOME/code/snooker-vlm
```

Environment: `$DATA_ROOT/conda-envs/snooker-vlm`.
CUDA 12.8 compiler tools: `$DATA_ROOT/conda-envs/cuda128-tools`.
System CUDA13 and conda base were not replaced. Activation configures CUDA_HOME,
CPATH and LIBRARY_PATH for the conda target layout, SSD caches and VERL_FSDP_ONLY.
The default source root is $HOME/code/snooker-vlm via a plain .pth file.
For a preserved code version, set PYTHONPATH to its root explicitly.
Do not reinstall the old development requirements over this environment:
this GPU profile uses NumPy2.2.6 to satisfy current vLLM/OpenCV; old source files
were preserved. 122 existing source tests passed under this NumPy profile.

Versions, installation timings and actual smoke measurements: result.json.
Reproducible Python package versions: requirements.lock.txt.
Core/compiled package install scripts and logs are retained in this directory.
FlashAttention was built from official source for SM120 using CUDA12.8, with
FLASH_ATTN_CUDA_ARCHS=120, MAX_JOBS=16, NVCC_THREADS=2 and no build isolation.
causal-conv1d 1.6.0 was built from official source with the same toolchain.
The first FlashAttention failure due to split header paths is retained separately;
CPATH/LIBRARY_PATH fix and final tests verify the working installation.

Checks: BF16 matmul/backward, existing source tests, actual 9B single-image
inference on HF and vLLM, disposable LoRA optimizer update, FlashAttention
head_dim256 and causal_conv1d forward/backward, eight-GPU NCCL all-reduce.
These are environment checks, not a full multi-GPU RL training or quality benchmark.
No model checkpoint was saved or modified. Source prompts/rewards/splits unchanged.
Short generation speed uses batch1, 32 new tokens after 8-token warmup, one image
capped at262144pixels, thinking disabled. It excludes initial model/kernel setup
but includes per-request prefill and decoding. Do not extrapolate long CoT training
throughput from this short measurement.
