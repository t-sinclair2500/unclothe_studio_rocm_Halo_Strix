# Unsloth Studio + ROCm on AMD Strix Halo (reference machine)

This document is a **standalone runbook** for an agent or human bringing **Unsloth Studio** up on a **clean Linux box** with **AMD GPU + ROCm** (no NVIDIA), specifically the class of hardware we validated: **Strix Halo / integrated dGPU path** (example: **gfx1151**, device name **AMD Radeon 8060S**), **ROCm 7.2.x**, **`hipcc` present**, system Python may be **3.14+** while the Studio venv uses **Python 3.13**.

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

## 4. Fix A: install ROCm PyTorch into the Studio venv (the main fix)

Use **`uv`** (or `pip`) targeting **the venv’s Python**, not system Python. **[Fine-tuning LLMs on AMD GPUs with Unsloth](https://unsloth.ai/docs/get-started/install/amd.md)** documents **version-pinned** installs and a **`ROCM_TAG`** helper — **prefer that recipe** with an index matching your ROCm (e.g. **`rocm7.2`** for ROCm 7.2.x). PyTorch ROCm wheels need **ROCm 6.0+** per that page.

**Fallback command pattern** (when pinned resolution fails or you need the shortest proof-of-life):

```bash
VENV_PY="$HOME/.unsloth/studio/unsloth_studio/bin/python"
uv pip install --python "$VENV_PY" \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/rocm7.2/ \
  --upgrade --force-reinstall
```

**Match `rocm7.2` to your ROCm** (e.g. from `rocm-smi` / distro packages). The AMD Unsloth doc uses the same index family: [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md).

### What failed here (do not repeat blindly)

**Pinned install** with `torch>=2.4,<2.11.0` against `rocm7.2` **failed dependency resolution** in this environment (`uv` reported unsatisfiable). **Fix:** use the **unpinned** triple above and let the index pick compatible builds.

**Result on this machine:** `torch==2.11.0+rocm7.2`, matching `torchvision` / `torchaudio` for the same index, plus **`triton-rocm`**. Expect **multi-gigabyte** downloads and long first install.

**Verify:**

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/python" -c \
  "import torch; print(torch.__version__); print('hip', getattr(torch.version,'hip',None)); \
   print('cuda', torch.cuda.is_available()); \
   print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Expect: version **without** `+cpu`, **`hip`** non-null, **`cuda` True**, AMD GPU name.

**Metadata caveat:** `unsloth` wheel metadata may declare `torch<2.11` while ROCm wheels ship **`2.11.0+rocm7.2`**. If `pip check` complains but runtime works, treat as upstream matrix lag; if training breaks, align versions per PyTorch/Unsloth release notes.

---

## 5. Fix B: bitsandbytes for AMD (QLoRA / 4-bit)

Follow [AMD Unsloth install](https://unsloth.ai/docs/get-started/install/amd.md): install the **preview** manylinux wheel with **`pip`** and **`--no-deps`** (their doc notes `uv` can reject prerelease wheel filenames). The same page warns that **bitsandbytes ≤ 0.49.2** can show a **4-bit decode NaN bug** on AMD.

Example pattern (URL may change; always take the current URL from the doc):

```bash
"$HOME/.unsloth/studio/unsloth_studio/bin/pip" install --force-reinstall --no-cache-dir --no-deps \
  "https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_x86_64.whl"
```

**Result here:** `bitsandbytes` **0.50.0.dev0** (replacing older `0.49.x` that is problematic on AMD per doc).

---

## 6. Fix C: never let `uv upgrade unsloth` silently replace ROCm torch with CUDA torch

**What went wrong:** `uv pip install -U "unsloth[amd]"` reported **no `amd` extra** on the installed `unsloth` version, but the resolver still **pulled CUDA PyTorch** and **`nvidia-*`** wheels from PyPI, **overwriting** the ROCm `torch` build.

**Recovery:** rerun **Section 4** `uv pip install ... --index-url https://download.pytorch.org/whl/rocm7.2/` to **restore** ROCm PyTorch.

**Safe upgrade habits:**

- Prefer `uv pip install -U unsloth` **then** re-run the **ROCm torch** triple install; or
- Use `uv pip install -U unsloth --no-deps` and manage dependencies deliberately.

**Optional disk cleanup:** after a mistaken CUDA pull, **`site-packages/nvidia/`** may hold **several GB** unused on a ROCm-only box; remove with care (`pip uninstall` matching `nvidia-*` packages) only after confirming nothing else in that venv needs them.

---

## 7. Fix D: `import unsloth` segfault (MoE / `torch._grouped_mm` probe on ROCm)

**Symptom:** `python -c "import unsloth"` exits with **139** (SIGSEGV). `PYTHONFAULTHANDLER=1` showed the crash inside **`unsloth_zoo/temporary_patches/moe_utils.py`** in **`_check_torch_grouped_mm_supported()`** calling **`torch._grouped_mm`**. On ROCm this can **hard-crash** the process; **`try/except` does not help**.

**Fix:** force MoE backend **`native_torch`** before Unsloth imports:

1. **`sitecustomize.py`** in the venv’s `site-packages` (runs on interpreter startup):

   - Set `os.environ.setdefault("UNSLOTH_MOE_BACKEND", "native_torch")`.

2. **`$VENV_DIR/bin/unsloth`** wrapper: same `setdefault` **before** `from unsloth_cli import app` (belt and suspenders for CLI entry).

This is **appropriate for an AMD-only Studio venv**; do not copy blindly to a CUDA-focused venv.

---

## 8. Fix E: pin Unsloth compile cache outside random git repos

Unsloth resolves **`UNSLOTH_COMPILE_LOCATION`** (default directory name `unsloth_compiled_cache`) with **`os.path.abspath`**, which makes the cache **cwd-relative** unless you set an absolute env var ([`moe_utils.py` pattern](https://github.com/unslothai/unsloth/blob/main/unsloth_zoo/temporary_patches/moe_utils.py)).

**On this machine** the cache was relocated to:

```text
$HOME/.unsloth/studio/unsloth_compiled_cache/
```

**`sitecustomize.py`** also does:

```python
from pathlib import Path
_compile_dir = Path.home() / ".unsloth" / "studio" / "unsloth_compiled_cache"
_compile_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("UNSLOTH_COMPILE_LOCATION", str(_compile_dir.resolve()))
```

So running `python -c "import unsloth"` from **`/tmp`** or from **any project checkout** no longer creates a stray **`unsloth_compiled_cache`** inside unrelated repos.

**Re-apply warning:** `sitecustomize.py` lives under **`site-packages/`**. Aggressive reinstalls or venv rebuilds can wipe it; if `import unsloth` segfaults again, restore this file.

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

**HF downloads:** optional `HF_TOKEN` for higher rate limits when pulling models.

---

## 12. End-to-end verification checklist (copy-paste)

```bash
V="$HOME/.unsloth/studio/unsloth_studio"
# 1) ROCm userland
command -v hipcc && hipcc --version | head -2
rocm-smi --showproductname 2>/dev/null | head -5

# 2) Torch / HIP
"$V/bin/python" -c "import torch; print(torch.__version__, torch.cuda.is_available(), getattr(torch.version,'hip',None))"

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
4. **Network:** first-time wheel download from `download.pytorch.org` and GitHub (bitsandbytes preview).
5. Run **`curl -fsSL https://unsloth.ai/install.sh | sh`** for a first-time Studio install, **then** apply Sections 4–8 if the installer leaves **`+cpu`** torch on AMD (verify Section 12).

---

## 14. Git repositories and the compile cache

If you keep training configs or notebooks in a **git project**, add **`unsloth_compiled_cache/`** to that repository’s **`.gitignore`** so a cwd-relative cache is never committed. After setting **`UNSLOTH_COMPILE_LOCATION`** as in Section 8, the cache should live under **`~/.unsloth/studio/`** (or the path you chose) regardless of cwd.

---

## Document history

- **2026-05-03:** Initial runbook (Strix Halo + ROCm 7.2 + Unsloth Studio 2026.4.x); compile cache centralized under `~/.unsloth/studio/`; archived duplicate venv removed.
- **2026-05-04:** Replaced project-specific git note with generic `.gitignore` guidance for public reuse.
- **2026-05-05:** Aligned Fix A / Fix B wording with [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) (try pinned + `ROCM_TAG` first; ROCm 6.0+; bnb NaN note).
