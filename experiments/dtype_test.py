"""Eksperyment: wpływ precyzji (bf16 / fp16 / fp32) na Bolmo-1B.

Dla każdego dtype mierzy:
  * zgodność logitów z referencją fp32 (teacher forcing na kilku tekstach):
    max |diff|, średnia KL(ref || dtype), zgodność top-1;
  * generację greedy: surowe ID, tekst (z i bez skip_special_tokens),
    pierwszy krok z NaN/inf w scores;
  * w których modułach (warstwach) pierwszy raz pojawia się NaN/inf podczas generacji;
  * czas generacji (po rozgrzewce, kilka powtórzeń) i szczytowe VRAM.
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bolmo_probe.common import (DTYPES, MODEL_ID, Timer, env_info, free, load_model,  # noqa: E402
                                load_tokenizer, save_results)

PROMPT = "Language modeling is "
EVAL_TEXTS = {
    "en": "The quick brown fox jumps over the lazy dog. Language models predict the next symbol given the previous ones.",
    "pl": "Zażółć gęślą jaźń. Modele językowe przewidują kolejny symbol na podstawie poprzednich.",
    "code": "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "num": "3.14159 + 2.71828 = 5.85987; 123456789 * 987654321",
}


def iter_tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_tensors(v)


class NonFiniteTracker:
    """Hooki forward na wszystkich modułach; zapisuje pierwsze wystąpienia NaN/inf."""

    def __init__(self, model, max_events=30):
        self.events, self.max_events, self.call = [], max_events, 0
        self.seen = set()
        self.handles = [m.register_forward_hook(self._hook(name))
                        for name, m in model.named_modules() if name]

    def _hook(self, name):
        def fn(_mod, _inp, out):
            self.call += 1
            if len(self.events) >= self.max_events or name in self.seen:
                return
            for t in iter_tensors(out):
                if t.is_floating_point() and not torch.isfinite(t).all():
                    self.seen.add(name)
                    self.events.append(dict(
                        module=name, call_index=self.call,
                        n_nan=int(torch.isnan(t).sum()), n_inf=int(torch.isinf(t).sum()),
                        finite_absmax=float(t[torch.isfinite(t)].abs().max()) if torch.isfinite(t).any() else None,
                        shape=list(t.shape)))
                    break
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def text_logits(model, tok, device):
    out = {}
    for key, text in EVAL_TEXTS.items():
        ids = tok([text], return_tensors="pt")["input_ids"].to(device)
        out[key] = model(ids).logits[0].float().cpu()
    return out


def compare_logits(ref, cur):
    res = {}
    for key in ref:
        r, c = ref[key], cur[key]
        n = min(r.shape[0], c.shape[0])
        r, c = r[:n], c[:n]
        finite = bool(torch.isfinite(c).all())
        entry = dict(positions=n, finite=finite)
        if finite:
            kl = F.kl_div(F.log_softmax(c, -1), F.log_softmax(r, -1), log_target=True,
                          reduction="none").sum(-1)
            entry.update(max_abs_diff=float((r - c).abs().max()),
                         mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                         top1_agreement=float((r.argmax(-1) == c.argmax(-1)).float().mean()))
        res[key] = entry
    return res


@torch.no_grad()
def generate(model, ids, max_new_tokens, scores=False):
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False)
    if scores:
        try:
            out = model.generate(ids, output_scores=True, return_dict_in_generate=True, **kw)
            return out.sequences, out.scores
        except Exception as e:  # własny generate Bolmo może nie wspierać scores
            print(f"  [uwaga] output_scores niedostępne: {type(e).__name__}: {e}")
    return model.generate(ids, **kw), None


def run_dtype(name, args, tok, ref_logits):
    device = args.device
    print(f"\n=== {name} na {device} ===")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    res = dict(dtype=name, device=device)
    model = None
    try:
        with Timer(device) as t:
            model = load_model(name, device)
        res["load_secs"] = round(t.secs, 2)
        res["param_dtype"] = str(next(model.parameters()).dtype)

        if ref_logits is not None:
            res["logits_vs_ref"] = compare_logits(ref_logits, text_logits(model, tok, device))

        ids = tok([PROMPT], return_tensors="pt")["input_ids"].to(device)

        # generacja diagnostyczna (służy też jako rozgrzewka)
        tracker = NonFiniteTracker(model)
        try:
            seqs, scores = generate(model, ids, args.max_new_tokens, scores=True)
        finally:
            tracker.remove()
        new = seqs[0, ids.shape[1]:]
        res["generation"] = dict(
            new_ids=len(new),
            raw_ids_head=new[:80].tolist(),
            text=tok.decode(new, skip_special_tokens=True),
            text_no_skip=tok.decode(new, skip_special_tokens=False),
        )
        res["generation"]["new_bytes"] = len(res["generation"]["text"].encode("utf-8"))
        if scores is not None:
            bad = [i for i, s in enumerate(scores) if not torch.isfinite(s).all()]
            res["generation"].update(n_score_steps=len(scores),
                                     first_nonfinite_score_step=bad[0] if bad else None,
                                     n_nonfinite_score_steps=len(bad))
        res["nonfinite_modules"] = tracker.events
        res["ok"] = res["generation"]["new_bytes"] > 0 and not tracker.events

        # pomiar czasu bez hooków
        times = []
        for _ in range(args.repeats):
            with Timer(device) as t:
                generate(model, ids, args.max_new_tokens)
            times.append(t.secs)
        res["gen_secs"] = dict(median=round(statistics.median(times), 3),
                               all=[round(x, 3) for x in times])
        res["bytes_per_sec"] = round(res["generation"]["new_bytes"] / statistics.median(times), 1)
        if device.startswith("cuda"):
            res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception as e:
        res.update(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
    finally:
        del model
        free()

    g = res.get("generation", {})
    print(f"  ok={res.get('ok')}  bajty={g.get('new_bytes')}  "
          f"nonfinite_score_step={g.get('first_nonfinite_score_step')}  "
          f"pierwszy_zly_modul={res.get('nonfinite_modules', [{}])[0].get('module') if res.get('nonfinite_modules') else None}")
    print(f"  tekst: {g.get('text')!r}")
    if "error" in res:
        print(f"  BŁĄD: {res['error']}")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtypes", nargs="+", default=list(DTYPES), choices=list(DTYPES))
    p.add_argument("--ref-device", default=None, help="urządzenie dla referencji fp32 (np. cpu na 6 GB GPU)")
    p.add_argument("--no-ref", action="store_true", help="pomiń porównanie logitów z fp32")
    p.add_argument("--max-new-tokens", type=int, default=50)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    tok = load_tokenizer()
    ref_logits = None
    if not args.no_ref:
        ref_dev = args.ref_device or args.device
        print(f"Referencja fp32 na {ref_dev}...")
        model = load_model("fp32", ref_dev)
        ref_logits = text_logits(model, tok, ref_dev)
        del model
        free()

    out = dict(experiment="dtype_test", model=MODEL_ID, env=env_info(args.device),
               args=vars(args), prompt=PROMPT, eval_texts=EVAL_TEXTS,
               results={d: run_dtype(d, args, tok, ref_logits) for d in args.dtypes})
    save_results("dtype_test", out)


if __name__ == "__main__":
    main()
