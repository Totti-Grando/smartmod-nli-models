# smartmod NLI models

Fine-tuned DeBERTa-v3 cross-encoders for grounding checks: given `(evidence, claim)` they return
probabilities for **entailment / neutral / contradiction**.

The weights are too large for git, so they are attached to the
[Releases](../../releases) page. This repo holds the code to run them.

| Model | Release asset | Size | Use |
|---|---|---|---|
| `large-blend-070` (best accuracy) | `large-blend-070-openvino.zip` | 814 MB | Intel GPU / CPU via OpenVINO |
| `base-blend-070` (about 3–4× faster) | `base-blend-070-openvino.zip` | 343 MB | Intel GPU / CPU via OpenVINO |
| `large-blend-070` | `large-blend-070-pytorch.zip` | 1.5 GB | PyTorch, for the server later |
| `base-blend-070` | `base-blend-070-pytorch.zip` | 619 MB | PyTorch, for the server later |

`base-blend-070` is the project's `blend-orig-stage3-070`. The OpenVINO copies store weights in half
precision; the PyTorch copies are the full-precision originals.

## Run on an Intel integrated GPU

Needs Python 3.9+ and a current Intel graphics driver. No PyTorch required.

```bash
git clone https://github.com/Totti-Grando/smartmod-nli-models
cd smartmod-nli-models
pip install -r requirements.txt

# download the weights from the release page (no login needed)
curl -L --create-dirs -o models/large-blend-070-openvino.zip https://github.com/Totti-Grando/smartmod-nli-models/releases/download/v1.0/large-blend-070-openvino.zip
python -m zipfile -e models/large-blend-070-openvino.zip models

python nli.py models/large-blend-070-openvino          # smoke test on the Intel GPU
python nli.py models/large-blend-070-openvino CPU      # same on CPU
```

```python
from nli import NLI

nli = NLI("models/large-blend-070-openvino")            # device="GPU" by default, falls back to CPU
probs = nli.predict([(evidence, claim), ...])           # numpy [n, 3]: entailment, neutral, contradiction
label, p = nli.classify(evidence, claim)
```

Notes:

- **Order matters:** evidence first, claim second. Evidence is truncated at 512 tokens in total; the claim is never cut.
- **Machines with two GPUs:** `device="GPU"` is OpenVINO's first GPU, normally the Intel one. Use `"GPU.0"` / `"GPU.1"` to pick.
- **First run is slower.** The GPU compiles the model once per input shape and caches it in `ov_cache/` next to the model. Lengths are padded to multiples of 32 tokens to keep the number of shapes small.
- Check `SHA256SUMS.txt` on the release if a download looks wrong.

## Speed

Measured on one laptop (Intel Core Ultra 9 275HX and its integrated graphics), 2,000 mixed benchmark pairs,
average 90 tokens, batches of 8, including one-off shape compilation:

| Model | Intel integrated GPU | CPU |
|---|---|---|
| `base-blend-070` | 21 ms per pair | 36 ms per pair (300-pair run) |
| `large-blend-070` | 63 ms per pair | 127 ms per pair (300-pair run) |

An older or smaller integrated GPU will be slower than this.

## Does the converted model match the original?

Checked against the PyTorch predictions on a random 2,000-pair sample of the benchmark, running on the Intel GPU:

| Model | Same label as PyTorch | Largest probability difference |
|---|---|---|
| `base-blend-070` | 99.8% | 0.064 |
| `large-blend-070` | at least 99.9% | 0.052 |

## Accuracy (PyTorch, 115,334 held-out pairs)

| Test set | Original base | `base-blend-070` | `large-blend-070` |
|---|---|---|---|
| SciFact dev | 69.4 | 81.2 | 86.8 |
| VitaminC test | 66.5 | 87.1 | 89.6 |
| FEVER test | 82.7 | 86.6 | 87.9 |
| ContractNLI test | 67.3 | 86.0 | 87.4 |
| ANLI round 1 / 2 / 3 | 70.9 / 54.6 / 49.7 | 71.3 / 54.2 / 51.6 | 78.8 / 68.4 / 63.3 |
| MultiNLI matched / mismatched | 90.3 / 90.3 | 90.3 / 90.1 | 91.0 / 90.6 |
| Climate-FEVER | 49.9 | 52.9 | 53.8 |
| DocNLI sample (2-way) | 60.8 | 66.6 | 69.4 |
| WiCE test (2-way) | 75.6 | 78.7 | 81.9 |

MultiNLI, Climate-FEVER, DocNLI and WiCE were never trained on.

## How the models were made

Starting points: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` and
`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`. Each was fine-tuned for two epochs on a mix of
VitaminC, FEVER, SciFact, ContractNLI, ANLI and generated examples, then blended in weight space
(30% original, 70% fine-tuned) to keep general ability.

Check the licences of the starting models and training sets before distributing these weights outside the team.

## Tools

- `tools/export_openvino.py <pytorch_dir> <out_dir>` – convert a checkpoint to OpenVINO (needs torch, transformers).
- `tools/verify_openvino.py` – compare a converted model with saved PyTorch predictions (needs the project's benchmark data).
- `tools/package.py` – build the release archives.
