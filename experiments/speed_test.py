"""Eksperyment: szybkość inferencji Bolmo-1B w bf16 vs fp16 (z poprawką bramki mLSTM).

Na GPU klasy Turing (compute 7.5) bf16 nie ma wsparcia sprzętowego, a fp16 ma (tensor cores).
Dla każdej długości promptu mierzy:
  * prefill: czas generate(max_new_tokens=1) ~ czas do pierwszego bajtu (TTFB);
  * dekodowanie: (czas generate(N) - prefill) / liczba wygenerowanych bajtów;
  * szczytowe VRAM;
oraz sprawdza, czy fp16 z poprawką generuje ten sam tekst co bf16.

  python experiments/speed_test.py
  python experiments/speed_test.py --lengths 64 512 2048 --new-tokens 128 --repeats 5
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bolmo_probe.common import (MODEL_ID, Timer, apply_fp16_fix, env_info, free,  # noqa: E402
                                load_model, load_tokenizer, save_results)

BASE_TEXT = (
    "Language models assign probabilities to sequences of symbols. Byte-level models operate directly on "
    "raw UTF-8 bytes instead of subword tokens, which removes the need for a fixed vocabulary but makes "
    "sequences several times longer. Hierarchical architectures group bytes into patches so that a large "
    "global model runs only once per patch, while small local models handle individual bytes. "
)


def make_prompt(n_bytes):
    text = BASE_TEXT * (n_bytes // len(BASE_TEXT) + 1)
    return text[:n_bytes]


class StopAfterBytes(StoppingCriteria):
    """Zatrzymuje generację po dokładnie n nowych bajtach.

    generate() Bolmo przekazuje kryteriom listę [ostatni bajt promptu, *wygenerowane bajty]
    i porównuje domyślny limit (prompt + max_new_tokens) tylko z wygenerowanymi bajtami,
    przez co max_new_tokens daje ok. n + długość promptu bajtów. Stąd własne kryterium.
    """

    def __init__(self, n):
        self.n = n

    def __call__(self, input_ids, scores, **kw):
        return torch.full((input_ids.shape[0],), input_ids.shape[1] - 1 >= self.n, dtype=torch.bool)


@torch.no_grad()
def timed_generate(model, ids, n, device):
    with Timer(device) as t:
        out = model.generate(ids, max_new_tokens=n + ids.shape[1] + 16, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([StopAfterBytes(n)]))
    return t.secs, out[0, ids.shape[1]:]


def run(variant, args, tok):
    dtype = "fp16" if variant.startswith("fp16") else variant
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    model = load_model(dtype, device)
    if variant == "fp16_fix":
        apply_fp16_fix(model)
    res = dict(variant=variant, dtype=dtype, per_length={})
    try:
        for L in args.lengths:
            ids = tok([make_prompt(L)], return_tensors="pt")["input_ids"].to(device)
            timed_generate(model, ids, 8, device)  # rozgrzewka (kompilacja jąder Triton dla tego kształtu)
            pre, full, nbytes = [], [], []
            for _ in range(args.repeats):
                pre.append(timed_generate(model, ids, 1, device)[0])
                secs, new = timed_generate(model, ids, args.new_tokens, device)
                full.append(secs)
                text = tok.decode(new, skip_special_tokens=True)
                nbytes.append(len(text.encode("utf-8")))
            p, f, b = statistics.median(pre), statistics.median(full), statistics.median(nbytes)
            res["per_length"][L] = dict(
                prompt_ids=ids.shape[1], prefill_s=round(p, 4), generate_s=round(f, 4),
                new_bytes=b, decode_bytes_per_s=round(b / (f - p), 2) if f > p and b else None,
                prefill_bytes_per_s=round(ids.shape[1] / p, 1),
                prefill_all=[round(x, 4) for x in pre], generate_all=[round(x, 4) for x in full],
                text_head=text[:80])
            r = res["per_length"][L]
            print(f"  {variant:9s} L={L:5d}  prefill={r['prefill_s']:.3f}s  "
                  f"dekodowanie={r['decode_bytes_per_s']} B/s  bajty={b}")
        res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        print("  BŁĄD:", res["error"])
    finally:
        del model
        free()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["bf16", "fp16_fix"], choices=["bf16", "fp16", "fp16_fix"])
    p.add_argument("--lengths", nargs="+", type=int, default=[64, 256, 1024, 2048])
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    tok = load_tokenizer()
    results = {}
    for v in args.variants:
        print(f"\n=== {v} ===")
        results[v] = run(v, args, tok)

    # zgodność tekstu fp16_fix z bf16 dla każdej długości
    if "bf16" in results and "fp16_fix" in results:
        results["text_match_fp16fix_vs_bf16"] = {
            L: results["bf16"]["per_length"].get(L, {}).get("text_head")
               == results["fp16_fix"]["per_length"].get(L, {}).get("text_head")
            for L in args.lengths}
        print("\nzgodność tekstu fp16_fix vs bf16:", results["text_match_fp16fix_vs_bf16"])

    save_results("speed_test", dict(experiment="speed_test", model=MODEL_ID, env=env_info("cuda"),
                                    args=vars(args), results=results))


if __name__ == "__main__":
    main()
