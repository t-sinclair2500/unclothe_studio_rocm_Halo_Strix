# Unsloth Studio on AMD ROCm (Linux)

Community documentation for running **[Unsloth Studio](https://unsloth.ai/docs/new/studio)** fine-tuning on **AMD GPUs** with **ROCm**. The main guide is **generic** (any supported AMD + ROCm + Studio venv). **AMD Strix Halo** / **Ryzen AI Max+** class APUs (large **UMA**, integrated dGPU) are a common hobbyist target; ROCm on consumer silicon can be finicky, so the guide focuses on **verifiable** checks (`torch` build, `hipcc`, `/api/health`) rather than hardware-specific branches unless you hit clear gfx errors.

## Files in this bundle

| File | Role |
| --- | --- |
| [AGENT_RUNBOOK_UNSLOTH_STUDIO_ROCM.md](AGENT_RUNBOOK_UNSLOTH_STUDIO_ROCM.md) | **Agent-oriented:** minimal steps, pass/fail, commands only; use for automated or tool-driven installs. |
| [GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md](GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md) | Full installation and troubleshooting: CPU-only PyTorch, bitsandbytes, `import unsloth` segfaults, compile cache, upgrades. |
| [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) | Strix Halo / **gfx1151** primary path (TheRock nightlies), alternate **PyTorch.org** track, kernel and **bitsandbytes** notes, checklists. |
| [CHANGELOG.md](CHANGELOG.md) | Release-style summary of doc bundle revisions. |

## Quick path

1. Install and validate **ROCm** at the OS level (`rocm-smi`, `hipcc`); use your distribution or [AMD ROCm documentation](https://rocm.docs.amd.com/).
2. Install Studio: `curl -fsSL https://unsloth.ai/install.sh | sh` and confirm `~/.unsloth/studio/unsloth_studio/bin/python` exists.
3. **Pick your PyTorch-on-AMD track** (do **not** mix indexes):
   - **Strix Halo / gfx1151:** install **`rocm[libraries,devel]`** and **`torch` / `torchvision` / `torchaudio`** from **`https://rocm.nightlies.amd.com/v2/gfx1151/`** only (TheRock gfx1151 nightlies — align pip **`rocm`** / **`rocm-sdk-*`** build ids with **`torch`**). Validated example stack **as of 2026-05:** see [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.1.
   - **Other AMD GPUs:** reinstall **`torch` / `torchvision` / `torchaudio`** from **PyTorch.org** **`rocmX.Y`** matching your OS ROCm (e.g. **`rocm7.2`** for ROCm 7.2.x), per [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md).
4. **Hard gate:** `python -c "import torch; x=torch.tensor([1.0],device='cuda'); print(x)"` must **exit 0** (not 139). See the guide if it fails (kernel / stack sensitivity on some laptops).
5. Install **bitsandbytes** using the **current** URL from [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md); on **HIP 7.13** you may need **`BNB_ROCM_VERSION=71`** with the preview wheel (explained in [GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md](GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md)).
6. Run the end-to-end checks in the guide; with Studio up, `curl -s http://127.0.0.1:8888/api/health` should show **`chat_only: false`** when ROCm PyTorch is loaded.

## Upstream references

- [unslothai/unsloth](https://github.com/unslothai/unsloth) — `install.sh`, Studio under `studio/`
- [Unsloth Studio docs](https://unsloth.ai/docs/new/studio)
- [AMD / ROCm install for Unsloth](https://unsloth.ai/docs/get-started/install/amd.md)

## Provenance

Steps reflect hands-on debugging on **AMD Strix Halo–class** hardware (**gfx1151**, **HIP 7.13.x / gfx1151 nightlies**, Studio venv **Python 3.13**, Ubuntu **24.04** OEM kernel notes), plus generic **PyTorch.org `rocmX.Y`** recovery paths. Upstream marketing copy may lag the repo; trust the diagnostics in the guide, **[APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md)** for the validated gfx1151 track, and the current **[AMD GPU install](https://unsloth.ai/docs/get-started/install/amd.md)** page. This bundle **supplements** that page (Studio paths, `+cpu` recovery, health API, gfx1151 index); it does not replace it.

## Standalone repository

To publish this as its own GitHub repository, use this directory as the repo root (`git init` here), or copy these files into a new repo. If you also maintain a larger monorepo, keep **one** authoritative copy of the markdown to avoid drift; refresh this bundle before tagging a release.

## License

See [LICENSE](LICENSE) (CC BY 4.0).
