# Agent runbook: Unsloth Studio + AMD ROCm (Linux)

**Goal:** Studio venv has ROCm PyTorch (not `+cpu`), working `import unsloth`, `chat_only: false` when Studio runs.

**Refs:** [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) (wheel index, pins, bnb URL), [install.sh](https://github.com/unslothai/unsloth/blob/main/install.sh) (`STUDIO_HOME`, `VENV_DIR`).

**Constants:**

```text
V="$HOME/.unsloth/studio/unsloth_studio"
VENV_PY="$V/bin/python"
UNSLOTH_CLI="$V/bin/unsloth"
```

**Generic AMD:** `ROCM_WHL_INDEX=https://download.pytorch.org/whl/rocm7.2/` (match `rocmX.Y` to installed ROCm; [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) `ROCM_TAG` snippet).

**Strix Halo / gfx1151:** use **`GFX1151_IDX=https://rocm.nightlies.amd.com/v2/gfx1151/`** — install **`rocm[libraries,devel]`** then **`--pre torch torchvision torchaudio`** from **that index only** (align **`rocm-sdk-*`** to **`torch`** build id). See [APPENDIX_STRIX_HALO.md](APPENDIX_STRIX_HALO.md) §4.1.

---

## Preconditions

| Check | Command | Pass |
| --- | --- | --- |
| ROCm userland | `command -v hipcc && hipcc --version` | exits 0 |
| GPU stack | `rocm-smi --showproductname 2>/dev/null \| head -5` | sane output |
| ROCm age | ROCm **≥ 6.0** for PyTorch ROCm wheels | per [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) |
| Tools | `uv` or `pip` available | — |

Do **not** require NVIDIA CUDA. Studio training Python is **`$VENV_PY`**, not system `python3`.

---

## Layout

| Layer | Path |
| --- | --- |
| Studio venv | `$HOME/.unsloth/studio/unsloth_studio/` |
| Studio data | `$HOME/.unsloth/studio/`, `$HOME/.unsloth/` |
| CLI | `$UNSLOTH_CLI` |

Legacy venv name `.venv` may exist; canonical upstream dir is **`unsloth_studio`**. After renaming dirs, fix shebangs in `$V/bin/*` if broken.

---

## Procedure

### 1. Install Studio (creates venv)

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
test -x "$VENV_PY" || exit 1
```

### 2. Torch diagnostic

```bash
"$VENV_PY" -c "import torch; print(torch.__version__, getattr(torch.version,'hip',None), torch.cuda.is_available())"
```

- **Fail** (`+cpu`, `hip` is `None`, or `cuda.is_available()` False) → step 3.
- **Pass** → step 4 (and step 5 only if `import unsloth` crashes).

### 3. ROCm PyTorch into `$V`

**A (gfx1151 / Strix Halo).**

```bash
export GFX1151_IDX="https://rocm.nightlies.amd.com/v2/gfx1151/"
"$VENV_PY" -m pip install --index-url "$GFX1151_IDX" "rocm[libraries,devel]"
"$VENV_PY" -m pip install --index-url "$GFX1151_IDX" --pre torch torchvision torchaudio
# If resolver complains: pin rocm-sdk-devel / rocm-sdk-libraries-gfx1151 to same build id as torch (see APPENDIX §4.1).
```

**B (generic AMD — PyTorch.org).** Pinned install from [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md) with `--index-url` matching your ROCm; if unsatisfiable:

```bash
export ROCM_WHL_INDEX="https://download.pytorch.org/whl/rocm7.2/"   # adjust rocmX.Y
uv pip install --python "$VENV_PY" torch torchvision torchaudio \
  --index-url "$ROCM_WHL_INDEX" --upgrade --force-reinstall
```

Re-run step 2. **Hard gate:**

```bash
"$VENV_PY" -c "import torch; x=torch.tensor([1.0],device='cuda'); print(x)" || exit 1
```

### 4. bitsandbytes (QLoRA / 4-bit)

Use **exact** URL and `pip install … --no-deps` from current [install/amd.md](https://unsloth.ai/docs/get-started/install/amd.md). Do not hardcode stale filenames.

```bash
"$V/bin/pip" install --force-reinstall --no-cache-dir --no-deps "<URL_FROM_AMD_DOC>"
```

bnb ≤ 0.49.2: NaN risk on AMD per upstream doc.

**HIP 7.13:** if **`libbitsandbytes_rocm713.so` missing**, set **`BNB_ROCM_VERSION=71`** or add **`os.environ.setdefault("BNB_ROCM_VERSION","71")`** to **`sitecustomize.py`** (ROCm-only venv).

### 5. Segfault on `import unsloth` (exit 139)

MoE / compile env in **`sitecustomize.py`** next to that venv’s `site-packages`:

```bash
SITE_PACKAGES="$("$VENV_PY" -c "import sysconfig; print(sysconfig.get_path('purelib'))")"
# write "$SITE_PACKAGES/sitecustomize.py" (content below)
```

File content (AMD Studio venv — extend only if you understand CUDA vs ROCm bnb):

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

Optional: same **`UNSLOTH_MOE_BACKEND`** `setdefault` at top of **`$UNSLOTH_CLI`** before **`unsloth_cli`** import.

### 6. Upgrade safety

`uv pip install -U unsloth` may pull CUDA torch + `nvidia-*`. **Recovery:** rerun step **3A** or **3B** (gfx1151 index or `$ROCM_WHL_INDEX`). Prefer `uv pip install -U unsloth --no-deps` then manage torch explicitly.

### 7. Studio process

```bash
"$UNSLOTH_CLI" studio -H 0.0.0.0 -p 8888    # or -H 127.0.0.1
"$UNSLOTH_CLI" studio stop
"$UNSLOTH_CLI" studio reset-password        # then restart; password in $HOME/.unsloth/studio/auth/.bootstrap_password
```

Optional env: `HF_TOKEN`, `HF_HUB_DISABLE_XET=1` (HF issues on AMD per AMD doc).

---

## Acceptance checks

```bash
command -v hipcc && hipcc --version | head -2
"$VENV_PY" -c "import torch; assert not str(torch.__version__).endswith('+cpu'); assert torch.cuda.is_available(); assert getattr(torch.version,'hip',None)"
"$VENV_PY" -c "import torch; torch.tensor([1.0], device='cuda')"  # hard gate; must not segfault
cd /tmp
"$VENV_PY" -c "import unsloth"
curl -s http://127.0.0.1:8888/api/health   # with Studio running; expect chat_only false when GPU path OK
```

**Train smoke:** use **`unsloth train -c config.yaml`** with **`local_dataset` as YAML list** if using local JSONL (see [GUIDE](GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md)).

---

## Optional

- **`HSA_OVERRIDE_GFX_VERSION`:** only if HIP logs show unsupported ISA / gfx mismatch; never copy MI300 values to consumer GPUs without verification.
- **FlashAttention warning on AMD:** xFormers fallback is normal per AMD doc.

---

Human-oriented narrative + changelog: [GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md](GUIDE_UNSLOTH_STUDIO_ROCM_AMD.md).
