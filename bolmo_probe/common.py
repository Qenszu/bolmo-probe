"""Wspólne narzędzia: ładowanie modelu/tokenizera, sprzątanie pamięci, zapis wyników."""
import gc
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch

# Pakiet `xlstm` przy imporcie wymaga CUDA_HOME (dla kerneli sLSTM, których Bolmo nie używa).
# Bez zainstalowanego CUDA Toolkit wystarczy wskazać katalog torcha.
if "CUDA_HOME" not in os.environ and "CUDA_PATH" not in os.environ:
    os.environ["CUDA_HOME"] = os.path.dirname(torch.__file__)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL_ID = "allenai/Bolmo-1B"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def load_tokenizer(model_id: str = MODEL_ID):
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def load_model(dtype: str, device: str, model_id: str = MODEL_ID):
    # Bolmo wybiera backend mLSTM (Triton vs natywny PyTorch) wg torch.cuda.is_available(),
    # a nie wg urządzenia modelu. Dla CPU udajemy brak CUDA na czas konstrukcji modelu.
    orig = torch.cuda.is_available
    if not device.startswith("cuda"):
        torch.cuda.is_available = lambda: False
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=DTYPES[dtype], trust_remote_code=True
        )
    finally:
        torch.cuda.is_available = orig
    return model.to(device).eval()


FGATE_CLAMP = -1e4


def apply_fp16_fix(model):
    """Przycina preaktywację bramki zapominania mLSTM przed jądrem.

    Kod Bolmo ustawia ją na -100_000 w generate(); w fp16 to -inf -> NaN.
    sigmoid(-1e4) == 0, więc semantyka "zapomnij wszystko" zostaje zachowana.
    Zwraca uchwyty hooków (h.remove() cofa poprawkę).
    """
    def pre(_m, args, kwargs):
        if kwargs.get("f") is not None:
            kwargs["f"] = kwargs["f"].clamp(min=FGATE_CLAMP)
        return args, kwargs
    return [m.register_forward_pre_hook(pre, with_kwargs=True)
            for n, m in model.named_modules() if n.endswith("xlstm.mlstm_backend")]


def free():
    """Czyści pamięć po wcześniejszym `del model` u wywołującego."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device: str):
        self.device = device

    def __enter__(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.secs = time.perf_counter() - self.t0


def env_info(device: str) -> dict:
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        pass
    if device.startswith("cuda") and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 2),
                    compute_capability=f"{p.major}.{p.minor}",
                    bf16_supported=torch.cuda.is_bf16_supported())
    else:
        info["cpu"] = platform.processor() or platform.machine()
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass
    return info


def save_results(name: str, data: dict) -> Path:
    """Zapisuje do results/<name>_<znacznik czasu>.json i zwraca ścieżkę."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{name}_{stamp}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[zapisano] {path.relative_to(REPO_ROOT)}")
    return path
