# bolmo-probe

Empiryczna analiza bajtowego modelu językowego **Bolmo-1B** (Ai2,
[arXiv 2512.15586](https://arxiv.org/abs/2512.15586)): precyzja numeryczna,
segmentacja na patche, wydajność i odporność — czyli to, czego paper nie mierzy.

## Struktura

```
bolmo_probe/        wspólny kod (ładowanie modelu, zapis wyników)
experiments/        skrypty eksperymentów, każdy zapisuje JSON do results/
results/            podsumowania wyników (małe pliki, commitowane)
colab_runner.ipynb  notebook do uruchamiania eksperymentów w Colabie
```

## Uruchomienie w Colabie

1. W Colabie: 🔑 **Secrets** → dodaj `GH_TOKEN` (fine-grained token tylko do tego repo,
   uprawnienie *Contents: read & write*). Nigdy nie wklejaj tokena do kodu.
2. Otwórz `colab_runner.ipynb`, wybierz runtime GPU, uruchom komórki.
3. Wyniki trafiają do `results/` i są pushowane z powrotem do repo.

## Lokalnie

```bash
pip install -r requirements.txt
python experiments/dtype_test.py --device cuda --dtypes bf16 fp16
python experiments/dtype_test.py --device cpu --dtypes fp32
```

## Eksperymenty

| Skrypt | Co mierzy |
|---|---|
| `experiments/dtype_test.py` | bf16 / fp16 / fp32: poprawność generacji, NaN/inf w trakcie generacji (i w której warstwie), zgodność logitów z fp32 (KL, max diff, top-1), czas, VRAM |

## Licencje

Kod: MIT (patrz `LICENSE`). Model Bolmo i dane podlegają licencjom ich autorów (Ai2);
wagi nie są przechowywane w tym repozytorium.
