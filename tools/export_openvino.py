"""Convert a fine-tuned DeBERTa NLI checkpoint to OpenVINO IR (half-precision weights).

    python export_openvino.py <pytorch_model_dir> <out_dir>
"""
import os, shutil, sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import openvino as ov
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src).float().eval()


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)[0]


ex = tok(["some evidence text here"] * 2, ["a claim"] * 2, return_tensors="pt", padding="max_length", max_length=32)
ov_model = ov.convert_model(
    Wrap(model),
    example_input={"input_ids": ex["input_ids"], "attention_mask": ex["attention_mask"]},
    input=[("input_ids", [-1, -1], ov.Type.i64), ("attention_mask", [-1, -1], ov.Type.i64)],
)
ov_model.outputs[0].get_tensor().set_names({"logits"})
ov.save_model(ov_model, os.path.join(out, "model.xml"), compress_to_fp16=True)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
    shutil.copy(os.path.join(src, f), os.path.join(out, f))
print("saved", out, {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)})
