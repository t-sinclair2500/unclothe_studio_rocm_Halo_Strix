# Changelog

## 2026-05-05 — Strix Halo / gfx1151 validated path

- **Two-track** ROCm PyTorch install: **AMD gfx1151 nightlies** (`https://rocm.nightlies.amd.com/v2/gfx1151/`) for Strix Halo vs **PyTorch.org `rocmX.Y`** for generic AMD.
- **Hard gate** and optional **`rocm_debug_snapshot.sh`** / **`EXIT_CODE`** documented.
- **bitsandbytes** on **HIP 7.13:** **`BNB_ROCM_VERSION=71`** / **`sitecustomize.py`** when preview wheel lacks **`rocm713`** shared object.
- **Canonical `sitecustomize.py`:** MoE, compile cache, BNB, **`HF_HUB_ENABLE_HF_TRANSFER=0`**, tokenizers.
- **Kernel / Ubuntu:** **LP #2149766**, **`amdxdna` SVA** log noise vs HIP gate.
- **`unsloth train`:** YAML **`local_dataset` as list**; CLI **`--local-dataset`** path pitfall.
- **Studio `.env`:** load pattern without secrets.
- **Ops:** many **`offload-arch`** children after stuck jobs — recovery hint.
- Example version pins (**`7.13.0a20260424`**, kernel **6.17.0-1017-oem**) are **illustrative**; nightlies move.

Files touched: [README.md](README.md), [GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md](GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md), [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md), [AGENT_RUNBOOK_UNSLOTH_STUDIO_ROCM.md](AGENT_RUNBOOK_UNSLOTH_STUDIO_ROCM.md).

Internal research notes (not in this bundle): `studio/rocm_cli_tests/DOC_REFRESH_SOURCE_NOTES.md` in the Unsloth workspace.

## 2026-05-05 follow-up — Reddit-style clarity

- **§Why Strix Halo** in the GUIDE now matches **Track A** (gfx1151 is primary when applicable), not “generic unless errors.”
- **`rocm_debug_snapshot.sh`** documented as **optional** and **not** in this markdown bundle; fallback commands listed.
