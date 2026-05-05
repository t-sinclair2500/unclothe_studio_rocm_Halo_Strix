# Unsloth Studio on AMD ROCm (Linux): installation and troubleshooting guide

This guide walks through installing **[Unsloth Studio](https://unsloth.ai/docs/new/studio)** on **Linux** with an **AMD GPU** and **ROCm**, fixing the common failure mode where **PyTorch is CPU-only** (`+cpu`) even though the system has a working ROCm stack. It also covers follow-up issues we have seen in the field: **bitsandbytes** on AMD, an **`import unsloth` segfault** on some ROCm setups, and **keeping Unsloth upgrades** from pulling **NVIDIA CUDA** PyTorch by mistake.

**Primary references (always check for updates):**

- [Unsloth on GitHub](https://github.com/unslothai/unsloth) — `install.sh`, `studio/`, `unsloth` CLI
- [Unsloth Studio documentation](https://unsloth.ai/docs/new/studio)
- [Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md) (ROCm PyTorch, `unsloth[amd]`, bitsandbytes)

**Relationship to the AMD install page:** That page is the **authoritative** reference for **which PyTorch wheel index** to use (`rocm7.1`, `rocm7.2`, …), **`unsloth[amd]`** for a **library-only** venv, **bitsandbytes** preview installs, and optional **`HSA_OVERRIDE_GFX_VERSION`** for MI300-class GPUs. This guide **does not replace it**; it adds **Unsloth Studio–specific** paths (`~/.unsloth/studio/unsloth_studio`), **CPU-only torch** recovery, Studio **`/api/health`**, and issues we saw on ROCm (segfault on import, compile cache, upgrades pulling CUDA wheels). Where the live doc shows **version-pinned** `uv pip install … torch …` and an example index such as **`rocm7.1`**, **pick the index that matches your installed ROCm** (for ROCm **7.2.x**, use **`rocm7.2`** — PyTorch publishes matching wheels). If the doc’s **pinned** constraints fail to resolve, use the **unpinned** triple in [Step 1](#step-1-install-rocm-pytorch-into-the-studio-venv) and re-verify.

**Scope:** This document is about **Unsloth Studio’s Python environment** and **ROCm torch**, not about installing the operating-system ROCm stack itself (use your distribution or [AMD’s documentation](https://rocm.docs.amd.com/) for that).

### Upstream documentation vs this guide

The public [Introducing Unsloth Studio](https://unsloth.ai/docs/new/studio) page may still say that **AMD training in Studio** is “coming soon.” In practice, when the Studio virtualenv uses **ROCm PyTorch** (not **`+cpu`**), the stack exposes the usual CUDA-compatible APIs over HIP, and Studio’s health endpoint can report **`chat_only: false`**. Treat that marketing line as **possibly outdated** and rely on the [quick diagnostic](#quick-diagnostic-is-pytorch-actually-rocm) and **`/api/health`** on your machine.

### Why AMD Strix Halo shows up here

**AMD Strix Halo** systems (including **Ryzen AI Max+** class APUs with **large unified memory**) are a common hobbyist path: the integrated dGPU can access a lot of RAM for fine-tuning without an NVIDIA card. **ROCm on consumer silicon can still be finicky** (kernel, distro, firmware). If your iGPU/dGPU is **gfx1151** (e.g. **Radeon 8060S**), use **[Track A — gfx1151 nightlies](#track-a--amd-gfx1151--strix-halo-therock-nightlies)** and [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.1 as the **primary** wheel source—not generic **`rocm7.2`** alone. Other AMD GPUs use **Track B** or [optional env overrides](#optional-hsa_override_gfx_version) only when HIP reports ISA/gfx mismatch.

---

## Audience and prerequisites

You should be comfortable with a terminal, `pip`/`uv`, and basic HTTP checks (`curl`). You need:

| Requirement | Notes |
| --- | --- |
| **AMD GPU + ROCm** | `rocm-smi` and `hipcc` work; ROCm version matches the PyTorch wheel index you choose (e.g. `rocm7.2` for ROCm 7.2.x). PyTorch’s ROCm wheels require **ROCm 6.0 or newer** ([AMD Unsloth install](https://unsloth.ai/docs/get-started/install/amd.md)); older ROCm has no supported wheels. |
| **Disk space** | Plan for **roughly 20–25 GiB** for the Studio venv once PyTorch and dependencies are installed (varies by release). |
| **Network** | First install downloads **multi-gigabyte** PyTorch wheels. |
| **Python** | Unsloth Studio uses its **own venv** (often Python 3.12 or 3.13). Do not assume your system `python3` is the one training will use. |

**You do not need** the NVIDIA CUDA toolkit or NVIDIA drivers. ROCm PyTorch still uses `torch.cuda.*` APIs; on HIP that stack maps to your AMD GPU.

---

## What gets installed where

Understanding three layers avoids confusion when debugging:

| Layer | Role | Typical location |
| --- | --- | --- |
| **A. System ROCm** | Drivers, HIP, compilers (`hipcc`), `rocm-smi` | `/opt/rocm` (layout varies by distro) |
| **B. Studio virtualenv** | ROCm PyTorch, Unsloth, TRL, bitsandbytes, Studio backend + UI | `$HOME/.unsloth/studio/unsloth_studio/` |
| **C. Studio data** | Auth database, downloads cache, optional llama.cpp checkout, Unsloth compile cache | `$HOME/.unsloth/studio/` and `$HOME/.unsloth/` |

Upstream installers use ([`install.sh`](https://github.com/unslothai/unsloth/blob/main/install.sh)):

- `STUDIO_HOME="$HOME/.unsloth/studio"`
- `VENV_DIR="$HOME/.unsloth/studio/unsloth_studio"`

The CLI you should use for Studio commands is:

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth"
```

If that path is awkward, add it once per shell:

```bash
export PATH="$HOME/.unsloth/studio/unsloth_studio/bin:$PATH"
```

**Legacy installs** sometimes used `$HOME/.unsloth/studio/.venv`. New installs should use **`unsloth_studio`**. If you rename directories by hand, every script under `unsloth_studio/bin/` must point at the correct interpreter in its shebang line.

---

## Quick diagnostic: is PyTorch actually ROCm?

Run this **using the Studio venv’s Python**, not system Python:

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
"$VENV_PY" -c "import torch; print('torch', torch.__version__); print('hip', getattr(torch.version,'hip',None)); print('cuda_available', torch.cuda.is_available())"
```

| Observation | Interpretation |
| --- | --- |
| Version ends with **`+cpu`** | Wrong wheel family: you have **CPU-only** PyTorch from default PyPI. |
| **`torch.version.hip`** is **`None`** | Not a ROCm/HIP build. |
| **`torch.cuda.is_available()`** is **False** | No GPU backend for training in this interpreter. |

If ROCm is healthy at the OS level but the above shows CPU-only PyTorch, proceed to [Install ROCm PyTorch into the Studio venv](#step-1-install-rocm-pytorch-into-the-studio-venv).

Symptoms in Unsloth itself often match [this class of issue](https://github.com/unslothai/unsloth/issues/5180): Unsloth detects AMD hardware but reports **no usable HIP accelerator** because PyTorch was not built for ROCm.

Studio’s health endpoint should reflect GPU readiness after the fix:

```bash
curl -s http://127.0.0.1:8888/api/health
```

When ROCm PyTorch is loaded, **`chat_only`** should be **`false`**. If it stays **`true`**, the server still thinks you are in a CPU-only or GGUF-only style configuration.

---

## Choose your ROCm PyTorch track (read before Step 1)

| Hardware | Primary wheel source | Notes |
| --- | --- | --- |
| **AMD Strix Halo / gfx1151** (e.g. integrated **Radeon 8060S**) | **`https://rocm.nightlies.amd.com/v2/gfx1151/`** only for **`rocm`** pip metas + **`torch`** / **`torchvision`** / **`torchaudio`** | Do **not** use PyPI as the primary index for **`torch`** during install; align **`rocm-sdk-devel`** / **`rocm-sdk-libraries-gfx1151`** to the **same build id** as **`torch`**. Example validated recipe: [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.1. Nightlies **date-stamp** — match whatever build id your index serves. |
| **Other AMD GPUs** (RDNA desktop, MI-class, etc.) | **`https://download.pytorch.org/whl/rocmX.Y/`** matching **OS ROCm** | Same family as [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) (`rocm7.1`, **`rocm7.2`**, …). |

After installing either track, run the **hard gate** (below). **Exit 139** on a minimal **`cuda`** tensor means **stop** — fix ROCm/kernel before fine-tuning ([APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.3–4.4).

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/python" -c \
  "import torch; print(torch.__version__); x=torch.tensor([1.0], device='cuda'); print(x)"
echo "exit_code=$?"
```

Optional full snapshot: if you maintain a checkout that includes Unsloth Studio layout, you may have **`$HOME/.unsloth/studio/rocm_debug_snapshot.sh`** (not shipped inside this markdown bundle); run it and confirm **`EXIT_CODE=0`** in the output. Otherwise rely on the hard gate above plus **`rocm-smi`** and **`journalctl -k -n 200`** for kernel context.

---

## Recommended install flow

### 0. Install or update Unsloth Studio (official entry point)

Use the official installer so the **`unsloth_studio`** venv and Studio assets exist:

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

Then confirm the venv path exists:

```bash
test -x "$HOME/.unsloth/studio/unsloth_studio/bin/python" && echo "Studio venv OK"
```

If you skip this and only `pip install unsloth` into a random venv, paths and Studio packaging may not match what this guide assumes.

---

### Step 1: Install ROCm PyTorch into the Studio venv

Follow the **track** you chose in [Choose your ROCm PyTorch track](#choose-your-rocm-pytorch-track-read-before-step-1).

#### Track A — AMD gfx1151 / Strix Halo (TheRock nightlies)

Use **`python -m pip`** or **`uv pip`** with **`--index-url https://rocm.nightlies.amd.com/v2/gfx1151/`** as the **only** primary index for **`rocm`** and **`torch`** installs (avoid PyPI resolving **CUDA** **`torch`**).

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
IDX="https://rocm.nightlies.amd.com/v2/gfx1151/"
"$VENV_PY" -m pip install --index-url "$IDX" "rocm[libraries,devel]"
"$VENV_PY" -m pip install --index-url "$IDX" --pre torch torchvision torchaudio
```

If pip reports version skew, install **`rocm-sdk-devel`** / **`rocm-sdk-libraries-gfx1151`** / **`rocm-sdk-core`** at the **same build id** as **`torch`** from that index. Example **informational** pins (`7.13.0a20260424`) appear in [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.1 — **do not treat as permanent**.

#### Track B — PyTorch.org `rocmX.Y` (generic AMD)

Pick a **PyTorch wheel index** that matches **your ROCm major.minor** (see [PyTorch Get Started](https://pytorch.org/get-started/locally/) and [Unsloth’s AMD doc](https://unsloth.ai/docs/get-started/install/amd.md)). **Try** the AMD doc’s **pinned** pattern first with **`--index-url`** set to **your** tag (e.g. **`https://download.pytorch.org/whl/rocm7.2/`** on ROCm 7.2.x).

**When pins fail:** install the **unpinned** triple from the matching index:

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
uv pip install --python "$VENV_PY" \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.2/ \
  --upgrade --force-reinstall
```

Replace **`rocm7.2`** with the tag that matches your OS ROCm.

**After either track:** confirm **`torch`** is **not** **`+cpu`**, **`torch.version.hip`** is set, and **`torch.cuda.is_available()`** is true (see [Quick diagnostic](#quick-diagnostic-is-pytorch-actually-rocm)). Run the **hard gate** command in [Choose your ROCm PyTorch track](#choose-your-rocm-pytorch-track-read-before-step-1).

**`unsloth[amd]`:** the AMD page’s **`uv pip install unsloth[amd]`** step targets a **fresh library-only** environment. **Unsloth Studio’s installer** already installs Unsloth into the Studio venv; you normally **do not** repeat that unless you are rebuilding the venv — focus here on **ROCm PyTorch** and **bitsandbytes** first.

**Verify again** using [Quick diagnostic](#quick-diagnostic-is-pytorch-actually-rocm).

---

### Step 2: Install ROCm-friendly bitsandbytes (QLoRA / 4-bit)

AMD setups need a **preview** bitsandbytes build. Upstream notes that **versions ≤ 0.49.2** can hit a **4-bit decode NaN bug** on AMD GPUs ([AMD Unsloth install](https://unsloth.ai/docs/get-started/install/amd.md)). **Always** take the **current** download URL and flags from that page: filenames on GitHub releases **change over time**; do not treat any example below as authoritative.

Use **`pip`** for that wheel if the doc says **`uv`** rejects prerelease filenames.

Example shape only (replace URL with the doc’s current wheel):

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/pip" install --force-reinstall --no-cache-dir --no-deps \
  "https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl"
```

**HIP 7.13 + preview wheel:** if import logs **`libbitsandbytes_rocm713.so` not found**, the preview wheel may only ship **`libbitsandbytes_rocm71.so`**. Set **`BNB_ROCM_VERSION=71`** (or add **`os.environ.setdefault("BNB_ROCM_VERSION", "71")`** to **`sitecustomize.py`** on a **ROCm-only** venv). **Unset** when debugging mistaken **CUDA** installs.

---

### Step 3: If `import unsloth` crashes with exit code 139 (segmentation fault)

On some ROCm configurations, Unsloth Zoo probes **`torch._grouped_mm`** during import; that probe can **SIGSEGV** instead of raising Python exceptions.

**Mitigation:** force the MoE backend to **`native_torch`** before Unsloth imports:

1. Add **`sitecustomize.py`** in the venv’s **`site-packages`**. **Recommended** full content for **AMD Studio venvs** (MoE, compile dir, bitsandbytes lib selection, HF Hub download mode):

   ```python
   from __future__ import annotations
   import os
   from pathlib import Path

   _compile_dir = Path.home() / ".unsloth" / "studio" / "unsloth_compiled_cache"
   _compile_dir.mkdir(parents=True, exist_ok=True)
   os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(_compile_dir.resolve()))
   os.environ.setdefault("UNSLOTH_MOE_BACKEND", "native_torch")
   os.environ.setdefault("BNB_ROCM_VERSION", "71")
   os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
   os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
   ```

   Adjust or omit **`BNB_ROCM_VERSION`** if you use **CUDA** PyTorch in the same venv (not recommended).

2. Optionally mirror **`UNSLOTH_MOE_BACKEND`** at the top of **`$HOME/.unsloth/studio/unsloth_studio/bin/unsloth`** before `unsloth_cli` imports (CLI-only safety net).

**Source-tree installs:** if **`misc.py`** still runs **causal_conv1d** CUDA probes on ROCm, patch to skip when **`torch.version.hip`** is set. Ensure **`synthetic.py`** does not override **`HF_HUB_ENABLE_HF_TRANSFER`** when **`sitecustomize`** set **`0`**.

This is appropriate for **AMD-only** Studio machines; do not blindly apply on NVIDIA-focused environments.

---

### Step 4: Pin the Unsloth compile cache (optional but recommended)

By default, Unsloth uses a directory named **`unsloth_compiled_cache`** resolved relative to the **current working directory**, so imports from different git repos can litter caches across projects.

Set an **absolute** path via **`UNSLOTH_COMPILE_LOCATION`** (see [`moe_utils.py` / compile location](https://github.com/unslothai/unsloth/blob/main/unsloth_zoo/temporary_patches/moe_utils.py)). The **Step 3** **`sitecustomize.py`** block already sets **`UNSLOTH_COMPILE_LOCATION`** to **`$HOME/.unsloth/studio/unsloth_compiled_cache/`**.

**Note:** `sitecustomize.py` lives under **`site-packages/`** and can be overwritten if you recreate the venv or reinstall packages aggressively; keep a copy of your snippet to reapply.

**Git repositories:** If you run training from a project checkout, add **`unsloth_compiled_cache/`** to that repo’s **`.gitignore`** so a cwd-relative cache is never committed by mistake.

---

## Upgrading `unsloth` without breaking ROCm PyTorch

**Problem:** `uv pip install -U unsloth` (or `unsloth[amd]` depending on metadata) can pull **CUDA** builds of **`torch`** and **`nvidia-*`** wheels from PyPI, **replacing** your ROCm PyTorch.

**Recovery:** Re-run [Step 1](#step-1-install-rocm-pytorch-into-the-studio-venv) for **your track** (gfx1151 index or PyTorch.org **`rocmX.Y`**).

**Habit:** After upgrading Unsloth, **reinstall** `torch` / `torchvision` / `torchaudio` from the ROCm index, or upgrade Unsloth with **`--no-deps`** and manage PyTorch explicitly.

**Disk:** Mistaken CUDA pulls may leave **`site-packages/nvidia/`** using several gigabytes on a ROCm-only box. Remove CUDA-specific pip packages only if you understand what else in that venv might depend on them.

---

## Running Studio

| Task | Command |
| --- | --- |
| Start web UI (all interfaces) | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio -H 0.0.0.0 -p 8888` |
| Local only | replace `-H 0.0.0.0` with `-H 127.0.0.1` |
| Stop | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio stop` |
| Reset admin password | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio reset-password` then **restart** Studio |

After **`reset-password`**, the auth database is removed. On next start, the default user **`unsloth`** is recreated and a new random password is written to **`$HOME/.unsloth/studio/auth/.bootstrap_password`**.

Open **`http://localhost:8888`** in a browser (use SSH port forwarding if you are remote: `ssh -L 8888:127.0.0.1:8888 user@host`).

Optional: set **`HF_TOKEN`** for higher Hugging Face Hub rate limits when downloading models (e.g. `export HF_TOKEN=...` in **`~/.unsloth/studio/.env`** and load before Studio — **never commit secrets**).

Optional: if Hugging Face downloads misbehave on AMD setups, the AMD guide suggests **`export HF_HUB_DISABLE_XET=1`** ([Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md)).

**`unsloth train` + local JSONL:** prefer a **YAML config** with **`local_dataset` as a list** of absolute paths. Passing **`--local-dataset /path/file.jsonl`** alone can break path parsing (string iterated per-character in some CLI builds). Use **`--dataset`** with a Hugging Face dataset id as an alternative.

**Training stack:** on AMD, **Flash Attention 2** is often unavailable; Unsloth typically falls back to **xFormers** with comparable behavior — an informational warning can usually be ignored ([same AMD page](https://unsloth.ai/docs/get-started/install/amd.md)).

---

## End-to-end verification checklist

```bash
V="$HOME/.unsloth/studio/unsloth_studio"

# ROCm userland
command -v hipcc && hipcc --version | head -2

# Torch in the Studio venv
"$V/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available(), getattr(torch.version,'hip',None))"

# Hard gate (must exit 0)
"$V/bin/python" -c "import torch; x=torch.tensor([1.0], device='cuda'); print(x)"; echo "gate_exit=$?"

# Import Unsloth from a neutral cwd (not inside a random repo)
cd /tmp
"$V/bin/python" -c "import os; print('MOE', os.environ.get('UNSLOTH_MOE_BACKEND')); print('compile', os.environ.get('UNSLOTH_COMPILE_LOCATION')); import unsloth; print('unsloth ok')"

# With Studio running
curl -s http://127.0.0.1:8888/api/health
```

---

## Optional: `HSA_OVERRIDE_GFX_VERSION`

Use only when HIP errors clearly indicate an **unsupported ISA** or **gfx mismatch**. Values are **hardware-specific**; do not copy data-center defaults (for example MI300 examples) onto consumer or mobile-class GPUs without verification against AMD’s tables for your ASIC.

---

## Disk space (order of magnitude)

Figures vary by Unsloth and PyTorch releases; treat as planning estimates:

| Path | Rough size | Contents |
| --- | ---: | --- |
| `$HOME/.unsloth/studio/unsloth_studio/` | ~20–25 GiB | Mostly `torch`, Triton, transformers stack, Studio UI |
| `$HOME/.unsloth/llama.cpp/` | hundreds of MiB | GGUF / llama.cpp support (if installed) |
| `$HOME/.unsloth/studio/unsloth_compiled_cache/` | a few MiB | Regenerable Unsloth trainer patch cache |
| Hugging Face cache | varies | Often `$HOME/.cache/huggingface` unless redirected |

---

## Example validated hardware (informational only)

One **end-to-end** validation pass used **AMD Strix Halo–class** silicon (**gfx1151**), **AMD Radeon 8060S**, **Ubuntu 24.04**, OEM kernel **6.17.0-1017-oem**, **HIP 7.13.x**, **`torch 2.11.0+rocm7.13.0a20260424`** from **`https://rocm.nightlies.amd.com/v2/gfx1151/`**, large **UMA**, **Python 3.13** in the Studio venv, **Unsloth 2026.4.x**, FastLanguageModel smoke, **bitsandbytes** + **`BNB_ROCM_VERSION`**, **`unsloth train`** one-step smoke, and Studio **HTTP** health. Your kernel and nightly **build ids** will differ; always prefer diagnostics and [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) over this paragraph.

---

## Changelog

| Date | Change |
| --- | --- |
| 2026-05-03 | Public guide derived from internal runbook `UNSLOTH_STUDIO_ROCM_STRIX_HALO.md`: restructured for external readers, generalized repo-specific notes, added audience and quick diagnostic sections. |
| 2026-05-04 | Added upstream-doc disclaimer, Strix Halo / UMA context, and bitsandbytes “always follow AMD doc URL” emphasis for standalone publication. |
| 2026-05-05 | Cross-check vs [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md): ROCm 6.0+ prerequisite, pinned-vs-unpinned PyTorch flow, `unsloth[amd]` scope, bnb ≤0.49.2 note, optional `HF_HUB_DISABLE_XET` / Flash–xFormers alignment. |
| 2026-05-05 | Added **gfx1151 / TheRock nightlies** track vs **PyTorch.org `rocmX.Y`**; **hard gate**; **`BNB_ROCM_VERSION`**; full **`sitecustomize.py`**; **`unsloth train` local dataset** note; recovery path for CUDA mistaken install; validated example references **HIP 7.13** gfx1151 stack. |

---

## License and attribution

Unsloth Studio UI components are subject to upstream licensing (see [Unsloth FAQ](https://unsloth.ai/docs/new/studio)); the core library uses Apache 2.0 with dual-licensing details on GitHub. This guide is instructional text and is not affiliated with Unsloth AI; always verify steps against current upstream documentation.
