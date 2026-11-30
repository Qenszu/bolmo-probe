"""Diagnoza NaN w Bolmo-1B przy fp16 w generate().

Hipoteza: BolmoXLSTMLayer._original_forward ustawia preaktywację bramki zapominania
na -100_000 w pozycji startu sekwencji (sequence_start_indices). W fp16 (max 65504)
ta stała staje się -inf, a kernel mLSTM produkuje z niej NaN. Zwykły forward
nie przekazuje sequence_start_indices, więc działa; generate() zawsze przekazuje.

Test:
  1. jak -100_000 wygląda w bf16/fp16/fp32;
  2. forward z sequence_start_indices=None vs zeros -> czy logity skończone;
  3. które warstwy mLSTM dostają -inf w bramce f;
  4. obejście: pre-hook przycinający f do skończonej wartości -> czy generate() działa
     i czy tekst zgadza się z bf16.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bolmo_probe.common import DTYPES, MODEL_ID, env_info, free, load_model, load_tokenizer, save_results  # noqa: E402

PROMPT = "Language modeling is "
MAX_NEW = 50
CLAMP = -1e4  # skończone w fp16, a sigmoid(-1e4) i tak == 0 (pełne "zapomnienie")


def backends(model):
    return [(n, m) for n, m in model.named_modules() if n.endswith("xlstm.mlstm_backend")]


def add_inf_probe(model, log):
    def mk(name):
        def pre(_m, args, kwargs):
            f = kwargs.get("f")
            if f is not None:
                log.append(dict(module=name, f_has_neg_inf=bool(torch.isneginf(f).any()),
                                f_min=float(f.min()), f_dtype=str(f.dtype)))
        return pre
    return [m.register_forward_pre_hook(mk(n), with_kwargs=True) for n, m in backends(model)]


def add_clamp_fix(model):
    def pre(_m, args, kwargs):
        if kwargs.get("f") is not None:
            kwargs["f"] = kwargs["f"].clamp(min=CLAMP)
        return args, kwargs
    return [m.register_forward_pre_hook(pre, with_kwargs=True) for _, m in backends(model)]


@torch.no_grad()
def gen_text(model, tok, ids):
    out = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    device = "cuda"
    tok = load_tokenizer()
    ids = tok([PROMPT], return_tensors="pt")["input_ids"].to(device)
    res = dict(experiment="fp16_nan_diagnosis", model=MODEL_ID, env=env_info(device),
               constant_cast={k: str(torch.tensor(-100_000.0).to(v).item()) for k, v in DTYPES.items()})
    print("-100_000 po rzutowaniu:", res["constant_cast"])

    for dt in ["fp16", "bf16"]:
        model = load_model(dt, device)
        r = {}
        with torch.no_grad():
            zeros = torch.zeros(ids.shape[0], dtype=torch.long, device=device)
            r["forward_finite_ssi_none"] = bool(torch.isfinite(model(ids).logits).all())
            r["forward_finite_ssi_zeros"] = bool(
                torch.isfinite(model(ids, sequence_start_indices=zeros).logits).all())

        # sonda na bramce f podczas generate() (tylko tam -100_000 trafia do dekodera)
        log = []
        hs = add_inf_probe(model, log)
        try:
            r["generate_text"] = gen_text(model, tok, ids)
        finally:
            for h in hs:
                h.remove()
        r["f_gate_probe_generate_first_calls"] = log[:12]
        hs = add_clamp_fix(model)
        try:
            r["generate_text_with_clamp_fix"] = gen_text(model, tok, ids)
        finally:
            for h in hs:
                h.remove()
        res[dt] = r
        print(f"\n=== {dt} ===")
        print(f"  forward bez sequence_start_indices: finite={r['forward_finite_ssi_none']}")
        print(f"  forward z sequence_start_indices=0: finite={r['forward_finite_ssi_zeros']}")
        first_inf = next((x["module"] for x in log if x["f_has_neg_inf"]), None)
        print(f"  pierwsza warstwa z -inf w bramce f (generate): {first_inf}")
        print(f"  generate:              {r['generate_text']!r}")
        print(f"  generate + clamp fix:  {r['generate_text_with_clamp_fix']!r}")
        del model
        free()

    res["fix_matches_bf16"] = res["fp16"]["generate_text_with_clamp_fix"] == res["bf16"]["generate_text"]
    print("\nfp16 z poprawką == bf16:", res["fix_matches_bf16"])
    save_results("fp16_nan_diagnosis", res)


if __name__ == "__main__":
    main()
