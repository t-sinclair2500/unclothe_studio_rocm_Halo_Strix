# Unsloth Studio + ROCm on AMD Strix Halo (reference machine)

This document is a **standalone runbook** for an agent or human bringing **Unsloth Studio** up on a **clean Linux box** with **AMD GPU + ROCm** (no NVIDIA). **Two ROCm PyTorch tracks** are documented below: **(A)** **AMD gfx1151 nightlies** (primary for **Strix Halo / gfx1151**, validated end-to-end including fine-tuning smoke tests), and **(B)** **PyTorch.org `rocmX.Y` wheels** (generic AMD desktop when gfx1151 builds are not required). Reference hardware: **gfx1151**, **AMD Radeon 8060S**, large **UMA**, Ubuntu **24.04**, OEM kernel **6.17.0-1017-oem**, Studio venv **Python 3.13**, HIP **7.13.x** / torch **`2.11.0+rocm7.13.0a20260424`** (example **as of 2026-05** — nightlies move; match **build ids** from the index). System Python may be **3.14+** while the Studio venv uses **3.13**.

Official Unsloth repo: [unslothai/unsloth](https://github.com/unslothai/unsloth). Studio lives under `studio/`; installers use `install.sh` / `unsloth studio`. AMD library install doc: [Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md).

---

## 1. Mental model: three layers

| Layer | What it is | Typical path on this machine |
| --- | --- | --- |
| **A. OS ROCm** | Drivers, HIP, `hipcc`, `rocm-smi` | `/opt/rocm` (and related) |
| **B. Studio Python venv** | PyTorch ROCm wheels, Unsloth, TRL, bitsandbytes, Studio FastAPI + UI | `~/.unsloth/studio/unsloth_studio/` |
| **C. Studio data + extras** | Auth DB, HF-ish caches, llama.cpp checkout, **Unsloth compile cache** | `~/.unsloth/studio/` (sibling dirs), `~/.unsloth/llama.cpp/` |

CUDA **toolkit from NVIDIA is not required**. ROCm PyTorch still exposes `torch.cuda.*` (HIP implements the CUDA API surface).

---

## 2. Canonical paths (upstream contract)

From [install.sh](https://github.com/unslothai/unsloth/blob/main/install.sh) (same constants in [studio/setup.sh](https://github.com/unslothai/unsloth/blob/main/studio/setup.sh)):

- `STUDIO_HOME` = **`$HOME/.unsloth/studio`**
- `VENV_DIR` = **`$HOME/.unsloth/studio/unsloth_studio`**

The **`unsloth`** CLI that must run Studio commands is:

```text
$HOME/.unsloth/studio/unsloth_studio/bin/unsloth
```

If `unsloth` is not on `PATH`, always invoke that path (or add `export PATH="$HOME/.unsloth/studio/unsloth_studio/bin:$PATH"`).

**Legacy layout:** older installs used **`$STUDIO_HOME/.venv`**. Upstream migrates or recreates; on this machine we **renamed** `.venv` to **`unsloth_studio`** to match canonical `VENV_DIR`. After any rename, **every script in `unsloth_studio/bin/`** that had a shebang pointing at **`.../studio/.venv/bin/python`** must be rewritten to **`.../studio/unsloth_studio/bin/python`** or the CLI breaks.

**Non-standard duplicate:** a separate venv at **`$HOME/unsloth_studio`** (not under `.unsloth/studio/`) was an accidental duplicate; it was **removed** after the canonical venv was fixed.

---

## 3. Symptoms we hit on a “working ROCm” OS with a broken Studio stack

| Symptom | Meaning |
| --- | --- |
| `torch.__version__` ends with **`+cpu`** | PyTorch was installed from **CPU** wheels (default PyPI), not ROCm. |
| `torch.cuda.is_available()` is **False** | No GPU tensor backend for training in that interpreter. |
| `torch.version.hip` is **`None`** | Not a ROCm/HIP build of PyTorch. |
| `import unsloth` prints a warning about **AMD ROCm detected** but **no usable HIP accelerator** | Same root cause as above (see [unsloth#5180](https://github.com/unslothai/unsloth/issues/5180) class of reports). |
| `GET /api/health` returns **`"chat_only": true`** | Studio thinks there is **no** GPU training backend (CPU / Mac-style path). After fixing ROCm torch, expect **`chat_only`: false**. |

---

## 4. Fix A: install ROCm PyTorch into the Studio venv

Use **`uv`** or **`python -m pip`** targeting **`$HOME/.unsloth/studio/unsloth_studio/bin/python`**, not system Python. Do **not** use **PyPI as the primary index** when reinstalling **`torch`** on AMD: resolvers can pull **CUDA** builds and **`nvidia-*`** wheels.

Pick **one** track below. **Strix Halo / gfx1151:** use **§4.1** first; generic RDNA/MI systems without gfx1151 wheels: **§4.2**.

### 4.1 Primary track (validated): AMD gfx1151 / TheRock nightlies — Strix Halo

**Index (canonical):** `https://rocm.nightlies.amd.com/v2/gfx1151/` — gfx1151-specific builds (do **not** mix this URL with generic PyPI as primary for `torch`).

**Pattern** (install **`rocm`** metapackage and HIP libraries first, then PyTorch prerelease wheels from the **same** index; align versions if pip reports drift):

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
IDX="https://rocm.nightlies.amd.com/v2/gfx1151/"
"$VENV_PY" -m pip install --index-url "$IDX" "rocm[libraries,devel]"
"$VENV_PY" -m pip install --index-url "$IDX" --pre torch torchvision torchaudio
```

If resolver errors mention **`rocm-sdk-devel`** or **`rocm-sdk-core`**, install the **same build id** as `torch` / `rocm` from that index (example shape only — versions change nightly):

```text
rocm==7.13.0a20260424
rocm-sdk-core==7.13.0a20260424
rocm-sdk-devel==7.13.0a20260424
rocm-sdk-libraries-gfx1151==7.13.0a20260424
torch==2.11.0+rocm7.13.0a20260424
```

**Example validated combo (informational):** torch **`2.11.0+rocm7.13.0a20260424`**, HIP **`7.13.26162`**, kernel **`6.17.0-1017-oem`** — others may need different Ubuntu OEM/HWE kernels ([Launchpad #2149766](https://bugs.launchpad.net/ubuntu/+source/linux/+bug/2149766); see §4.4).

---

### 4.2 Alternate track: PyTorch.org `rocmX.Y` wheels (generic AMD)

When **gfx1151 nightlies are not required**, use **[Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md)** — **version-pinned** installs and **`ROCM_TAG`** — with **`--index-url`** matching **your** OS ROCm (e.g. **`https://download.pytorch.org/whl/rocm7.2/`** for ROCm 7.2.x). PyTorch ROCm wheels need **ROCm 6.0+** per that page.

**Fallback command pattern** (when pinned resolution fails):

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
uv pip install --python "$VENV_PY" \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.2/ \
  --upgrade --force-reinstall
```

Replace **`rocm7.2`** with the tag that matches **`rocm-smi`** / distro packages.

**Pinned install** with tight caps sometimes **fails resolution** (`uv` unsatisfiable). **Fix:** **unpinned** triple from the matching index.

**Result seen on an earlier pass:** `torch==2.11.0+rocm7.2` plus **`triton-rocm`**. Expect **multi-gigabyte** downloads.

---

### 4.3 Hard gate (mandatory before trusting GPU training)

Minimal allocation on the HIP device must **exit 0**. **Exit 139** (SIGSEGV) means **stop** — fix ROCm/kernel/stack before Unsloth phases ([PyTorch#173367](https://github.com/pytorch/pytorch/issues/173367), [TheRock#2850](https://github.com/ROCm/TheRock/issues/2850) discuss kernel sensitivity).

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/python" -c \
  "import torch; print(torch.__version__); x=torch.tensor([1.0], device='cuda'); print(x)"
echo "exit_code=$?"
```

---

### 4.4 Kernel and `amdxdna` messages (Ubuntu OEM/HWE)

On some **6.17** OEM/HWE kernels, **`amdxdna`** may log **SVA bind** failures (e.g. **ret -19**) in **`journalctl -k`**. These can appear on the **NPU/XDNA** path even when **HIP GPU** allocation works. Treat **`journalctl` noise as non-blocking** only if **§4.3 passes**. If the hard gate **segfaults**, consider **linux-oem / linux-image** updates or **-proposed** builds tied to [LP #2149766](https://bugs.launchpad.net/ubuntu/+source/linux/+bug/2149766), then reboot and re-run §4.3.

---

### 4.5 Environment snapshot script

Optional full dump (versions, **`pip`**, minimal gate, **`journalctl -k`** tail). The script ships with the **Studio workspace** layout (for example next to `studio/` in an Unsloth tree); it is **not** part of this standalone doc bundle. If the file is missing, collect the same signals manually: **`uname -r`**, **`rocm-smi`**, **`pip show torch rocm`**, the **§4.3** one-liner, and **`journalctl -k -n 200`**.

```bash
# If present (customary path on installs that used Unsloth Studio setup):
test -x "$HOME/.unsloth/studio/rocm_debug_snapshot.sh" && \
  "$HOME/.unsloth/studio/rocm_debug_snapshot.sh"
# default output: ~/rocm_debug_snapshot.txt — check EXIT_CODE=0 line
```

---

### Verify either track

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/python" -c \
  "import torch; print(torch.__version__); print('hip', getattr(torch.version,'hip',None)); \
   print('cuda', torch.cuda.is_available()); \
   print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Expect: **no** **`+cpu`**, **`hip`** set, **`cuda` True**, AMD GPU name — then run **§4.3**.

**Metadata caveat:** `unsloth` may declare **`torch<2.11`** while gfx1151 nightlies ship **2.11+**; treat as upstream matrix lag unless training breaks.

---

## 5. Fix B: bitsandbytes for AMD (QLoRA / 4-bit)

Follow [AMD Unsloth install](https://unsloth.ai/docs/get-started/install/amd.md): install the **preview** manylinux wheel with **`pip`** and **`--no-deps`** (their doc notes `uv` can reject prerelease wheel filenames). The same page warns that **bitsandbytes ≤ 0.49.2** can show a **4-bit decode NaN bug** on AMD.

Example pattern (URL may change; always take the current URL from the doc):

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/pip" install --force-reinstall --no-cache-dir --no-deps \
  "https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl"
```

**Result here:** `bitsandbytes` **0.50.0.dev0** (replacing older `0.49.x` that is problematic on AMD per doc).

**HIP 7.13 + preview wheel native library name:** PyTorch may report HIP **7.13.x**, so bitsandbytes looks for **`libbitsandbytes_rocm713.so`**. The **continuous_release_main** preview wheel often ships **`libbitsandbytes_rocm71.so`** but **not** `rocm713`. Set **`BNB_ROCM_VERSION=71`** so the loader uses the bundled **rocm71** shared object (see bitsandbytes `cextension.py`). For a **ROCm-only Studio venv**, `sitecustomize.py` may include:

```python
os.environ.setdefault("BNB_ROCM_VERSION", "71")
```

**Warning:** do **not** apply **`BNB_ROCM_VERSION`** blindly on a **CUDA** PyTorch venv (bitsandbytes will error). Clear with **`unset BNB_ROCM_VERSION`** when debugging wrong-backend installs.

---

## 6. Fix C: never let `uv upgrade unsloth` silently replace ROCm torch with CUDA torch

**What went wrong:** `uv pip install -U "unsloth[amd]"` reported **no `amd` extra** on the installed `unsloth` version, but the resolver still **pulled CUDA PyTorch** and **`nvidia-*`** wheels from PyPI, **overwriting** the ROCm `torch` build.

**Recovery:** rerun **your ROCm torch track** from **§4.1** (gfx1151 index) or **§4.2** (PyTorch.org `rocmX.Y`). **Never** recover **`torch`** using PyPI as the **only** index.

**Safe upgrade habits:**

- Prefer `uv pip install -U unsloth` **then** re-run the **ROCm torch** triple install; or
- Use `uv pip install -U unsloth --no-deps` and manage dependencies deliberately.

**Optional disk cleanup:** after a mistaken CUDA pull, **`site-packages/nvidia/`** may hold **several GB** unused on a ROCm-only box; remove with care (`pip uninstall` matching `nvidia-*` packages) only after confirming nothing else in that venv needs them.

---

## 7. Fix D: `import unsloth` segfault (MoE / `torch._grouped_mm` probe on ROCm)

**Symptom:** `python -c "import unsloth"` exits with **139** (SIGSEGV). `PYTHONFAULTHANDLER=1` showed the crash inside **`unsloth_zoo/temporary_patches/moe_utils.py`** in **`_check_torch_grouped_mm_supported()`** calling **`torch._grouped_mm`**. On ROCm this can **hard-crash** the process; **`try/except` does not help**.

**Fix:** use **`sitecustomize.py`** in the venv’s **`site-packages/`** (and optionally the same env defaults at the top of **`$VENV_DIR/bin/unsloth`** before **`unsloth_cli`** imports). **AMD-only Studio venv** — do not copy blindly to NVIDIA-focused environments.

**Canonical `sitecustomize.py`** (MoE, compile cache, bitsandbytes ROCm lib selection, HF transfer, tokenizers):

```python
"""Unsloth on ROCm — Studio venv bootstrap."""
from __future__ import annotations

import os
from pathlib import Path

_compile_dir = Path.home() / ".unsloth" / "studio" / "unsloth_compiled_cache"
_compile_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(_compile_dir.resolve()))

os.environ.setdefault("UNSLOTH_MOE_BACKEND", "native_torch")

# Preview wheel may ship libbitsandbytes_rocm71.so; HIP 7.13 expects rocm713 filename — load bundled lib.
os.environ.setdefault("BNB_ROCM_VERSION", "71")

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
```

**Editable / source checkout installs:** ensure **`unsloth_zoo/temporary_patches/misc.py`** skips the **causal_conv1d** CUDA probe when **`torch.version.hip`** is set (otherwise SIGSEGV on ROCm). Ensure **`unsloth/dataprep/synthetic.py`** does not reset **`HF_HUB_ENABLE_HF_TRANSFER`** when **`sitecustomize`** already set **`0`**.

---

## 8. Fix E: compile cache behavior (same file as §7)

Unsloth resolves **`UNSLOTH_COMPILE_LOCATION`** with **`os.path.abspath`**, which makes the cache **cwd-relative** unless you set an absolute path ([`moe_utils.py`](https://github.com/unslothai/unsloth/blob/main/unsloth_zoo/temporary_patches/moe_utils.py)). The block in **§7** pins **`$HOME/.unsloth/studio/unsloth_compiled_cache/`**, so imports from **`/tmp`** or random git checkouts do not litter repos.

**Re-apply warning:** **`sitecustomize.py`** lives under **`site-packages/`**. Venv rebuilds can wipe it; restore **§7** if **`import unsloth`** crashes again.

---

## 9. Optional: `HSA_OVERRIDE_GFX_VERSION`

Only if HIP errors mention **unsupported ISA** / gfx mismatch. Example in AMD docs is for **MI300X** (`HSA_OVERRIDE_GFX_VERSION=9.4.2`); **do not** copy MI300 values to Strix blindly. Use AMD tables for your ASIC if needed.

---

## 10. Disk footprint (order-of-magnitude)

Measured with `du -sh` on this reference machine:

| Path | Approx. size | Notes |
| --- | ---: | --- |
| `~/.unsloth/studio/unsloth_studio/` | ~21 GiB | Mostly `site-packages/torch`, plus `triton`, transformers stack, Studio UI bundle |
| `~/.unsloth/llama.cpp/` | ~236 MiB | GGUF / llama.cpp side |
| `~/.unsloth/studio/unsloth_compiled_cache/` | ~3 MiB | Regenerable trainer patch cache |
| Archived duplicate venv (removed) | was ~2.1 GiB | `~/unsloth_studio.archived.*` |

---

## 11. Studio operations (CLI)

Always prefer the **venv-resolved** `unsloth` binary (see Section 2).

| Task | Command |
| --- | --- |
| Start web UI | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio -H 0.0.0.0 -p 8888` |
| Stop | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio stop` |
| Reset admin password | `"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio reset-password` then **restart** Studio |

After **`reset-password`**, **`auth.db`** is removed; next start recreates default user **`unsloth`** and writes a new random password to **`~/.unsloth/studio/auth/.bootstrap_password`**.

**Health:**

```bash
curl -s http://127.0.0.1:8888/api/health
```

Expect `"chat_only": false` when ROCm PyTorch is loaded.

**Browser:** `http://localhost:8888` (or SSH port-forward `-L 8888:127.0.0.1:8888`).

**HF downloads:** optional **`HF_TOKEN`** for higher rate limits when pulling models.

**Load secrets / `.env`:** do **not** paste tokens into docs or logs. Pattern:

```bash
set -a && [ -f "$HOME/.unsloth/studio/.env" ] && . "$HOME/.unsloth/studio/.env" && set +a
"$HOME/.unsloth/studio/unsloth_studio/bin/unsloth" studio -H 127.0.0.1 -p 8888
```

**`unsloth train` with local JSONL:** the CLI flag **`--local-dataset /path/file.jsonl`** may be parsed as a **string** and iterated **character-by-character**, breaking paths. Use a **YAML / JSON config** with **`local_dataset` as a YAML list**:

```yaml
data:
  local_dataset:
    - /absolute/path/to/train.jsonl
```

Or use **`--dataset`** pointing at a Hugging Face dataset id instead of local files.

**Operational:** a stuck **`python`** job doing GPU/bitsandbytes work can spawn many **`offload-arch`** helper processes (high load average, fans). Check **`ps aux | grep offload-arch`**; terminate the parent **`python`** job or **`pkill -f 'unsloth_studio/bin/.*offload-arch'`** after confirming no legitimate training run.

---

## 12. End-to-end verification checklist (copy-paste)

```bash
V="$HOME/.unsloth/studio/unsloth_studio"
# 1) ROCm userland
command -v hipcc && hipcc --version | head -2
rocm-smi --showproductname 2>/dev/null | head -5

# 2) Torch / HIP
"$V/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available(), getattr(torch.version,'hip',None))"

# 2b) Hard gate (must exit 0)
"$V/bin/python" -c "import torch; x=torch.tensor([1.0],device='cuda'); print(x)"; echo "gate_exit=$?"

# 3) MoE + compile env + import from non-repo cwd
cd /tmp
"$V/bin/python" -c "import os; print(os.environ.get('UNSLOTH_MOE_BACKEND'), os.environ.get('UNSLOTH_COMPILE_LOCATION')); import unsloth; print('unsloth ok')"

# 4) Studio health (server must be running)
curl -s http://127.0.0.1:8888/api/health
```

---

## 13. Clean-machine prerequisites (agent checklist)

1. **ROCm installed** and **`rocm-smi`** / **`hipcc`** work.
2. **`uv`** available (`~/.local/bin` is common).
3. **Disk:** tens of GiB free for PyTorch + dependencies.
4. **Network:** first-time wheel download from **AMD gfx1151 index** and/or **`download.pytorch.org`**, plus GitHub (bitsandbytes preview).
5. Run **`curl -fsSL https://unsloth.ai/install.sh | sh`** for a first-time Studio install, **then** apply Sections 4–8 if the installer leaves **`+cpu`** torch on AMD (verify Section 12).

---

## 14. Git repositories and the compile cache

If you keep training configs or notebooks in a **git project**, add **`unsloth_compiled_cache/`** to that repository’s **`.gitignore`** so a cwd-relative cache is never committed. After setting **`UNSLOTH_COMPILE_LOCATION`** as in Section 8, the cache should live under **`~/.unsloth/studio/`** (or the path you chose) regardless of cwd.

---

## Document history

- **2026-05-03:** Initial runbook from validated Strix Halo + ROCm 7.2 + Unsloth Studio 2026.4.x session; compile cache centralized under `~/.unsloth/studio/`; archived duplicate venv removed.
- **2026-05-04:** Replaced project-specific git note with generic `.gitignore` guidance for public reuse.
- **2026-05-05:** Aligned Fix A / Fix B wording with [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) (try pinned + `ROCM_TAG` first; ROCm 6.0+; bnb NaN note).
- **2026-05-05 (revision):** Split **§4** into **gfx1151 nightlies (primary)** vs **PyTorch.org `rocmX.Y` (alternate)**; added **hard gate**, **kernel / LP #2149766**, **`rocm_debug_snapshot.sh`**, **`BNB_ROCM_VERSION`**, canonical **`sitecustomize.py`**, **`unsloth train` YAML local_dataset**, **`.env` loader**, **`offload-arch`** troubleshooting; validated torch/HIP/kernel examples **as of May 2026** (nightlies date-stamped).
