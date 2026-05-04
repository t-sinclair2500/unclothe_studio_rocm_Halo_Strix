# Unsloth Studio on AMD ROCm (Linux)

Documentation for running **[Unsloth Studio](https://unsloth.ai/docs/new/studio)** on **Linux** with **AMD ROCm**, focused on **GPU fine-tuning** (including LoRA/QLoRA) through the Studio UI. Topics include **`+cpu` PyTorch** in the Studio virtualenv, **bitsandbytes** on AMD, **`import unsloth`** failures on some ROCm stacks, compile-cache placement, and **`uv`/`pip` upgrades** that pull CUDA wheels instead of ROCm PyTorch.

This repo **supplements** the official **[AMD GPU install guide](https://unsloth.ai/docs/get-started/install/amd.md)** with Studio-specific layout (`~/.unsloth/studio/unsloth_studio/`), diagnostics, and **`/api/health`**. It does not replace upstream documentation.

**Validated hardware (example):** AMD **Strix Halo** / **Ryzen AI Max+**–class APU with **ROCm 7.2.x**; the steps apply broadly to supported **AMD GPU + ROCm** Studio installs unless gfx-specific HIP errors require overrides.

---

## Documentation

| File | Description |
| --- | --- |
| [INSTALL.md](INSTALL.md) | Installation and troubleshooting: diagnostics, PyTorch wheel index, bitsandbytes, MoE/import issues, compile cache, Studio CLI, verification. |
| [AGENT-RUNBOOK.md](AGENT-RUNBOOK.md) | Compact command sequence for automation or agents. |
| [APPENDIX-STRIX-HALO.md](APPENDIX-STRIX-HALO.md) | Supplementary runbook: symptom tables, disk figures, copy-paste checks. |

---

## Quick start

1. Install **ROCm** on the host (`rocm-smi`, `hipcc`); follow your OS and [AMD ROCm](https://rocm.docs.amd.com/).
2. Install Studio: `curl -fsSL https://unsloth.ai/install.sh | sh` — interpreter at `~/.unsloth/studio/unsloth_studio/bin/python`.
3. Install **ROCm PyTorch** into that venv using the **PyTorch wheel index** that matches your ROCm (e.g. `rocm7.2` for ROCm 7.2.x). If version pins from the official doc fail to resolve, use the unpinned install in [INSTALL.md](INSTALL.md).
4. Install **bitsandbytes** using the **current** wheel URL from [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md).
5. Verify: PyTorch is not **`+cpu`**, `import unsloth` succeeds, and with Studio running, `curl -s http://127.0.0.1:8888/api/health` reports **`chat_only: false`** when the GPU training backend is available.

---

## Upstream

- [unslothai/unsloth](https://github.com/unslothai/unsloth)
- [Unsloth Studio](https://unsloth.ai/docs/new/studio)
- [Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md)

---

## License

[LICENSE](LICENSE) — CC BY 4.0.
