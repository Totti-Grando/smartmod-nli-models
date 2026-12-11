"""Grounding NLI model on OpenVINO (Intel integrated GPU, or CPU).

    from nli import NLI
    nli = NLI("models/large-blend-070-openvino")          # device="GPU" by default
    probs = nli.predict([(evidence, claim), ...])           # [n, 3]: entailment, neutral, contradiction

Needs only: openvino, tokenizers, numpy.
"""
import json
import os

import numpy as np
import openvino as ov
from tokenizers import Tokenizer

LABELS = ["entailment", "neutral", "contradiction"]


class NLI:
    def __init__(self, model_dir, device="GPU", max_len=512, bucket=32, precision=None, cache_dir=None):
        """device: "GPU" (Intel graphics), "CPU", or "AUTO".
        bucket: sequence lengths are padded up to a multiple of this, so the GPU
                compiles a handful of shapes instead of one per length.
        precision: "f32" or "f16"; default is the device's own default."""
        cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        assert [cfg["id2label"][str(i)].lower() for i in range(3)] == LABELS
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len, strategy="only_first")
        self.tok.no_padding()
        self.pad_id = cfg.get("pad_token_id", 0)
        self.max_len, self.bucket = max_len, bucket
        core = ov.Core()
        props = {"CACHE_DIR": cache_dir or os.path.join(model_dir, "ov_cache"), "PERFORMANCE_HINT": "LATENCY"}
        if precision:
            props["INFERENCE_PRECISION_HINT"] = precision
        if device == "GPU" and not any(d.startswith("GPU") for d in core.available_devices):
            print("nli: no GPU visible to OpenVINO, using CPU")
            device = "CPU"
        self.device = device
        self.model = core.compile_model(os.path.join(model_dir, "model.xml"), device, props)
        self.req = self.model.create_infer_request()

    def _batch(self, encs):
        n = max(len(e.ids) for e in encs)
        n = min(self.max_len, -(-n // self.bucket) * self.bucket)
        ids = np.full((len(encs), n), self.pad_id, dtype=np.int64)
        mask = np.zeros((len(encs), n), dtype=np.int64)
        for i, e in enumerate(encs):
            ids[i, : len(e.ids)] = e.ids
            mask[i, : len(e.ids)] = 1
        return ids, mask

    def predict(self, pairs, batch_size=8):
        """pairs: list of (evidence, claim). Returns float32 [n, 3] probabilities."""
        if not pairs:
            return np.zeros((0, 3), dtype=np.float32)
        encs = self.tok.encode_batch([(p, h) for p, h in pairs])
        order = np.argsort([-len(e.ids) for e in encs])
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        for b in range(0, len(order), batch_size):
            idx = order[b : b + batch_size]
            ids, mask = self._batch([encs[i] for i in idx])
            logits = self.req.infer({"input_ids": ids, "attention_mask": mask})[0].astype(np.float32)
            logits -= logits.max(-1, keepdims=True)
            p = np.exp(logits)
            out[idx] = p / p.sum(-1, keepdims=True)
        return out

    def classify(self, evidence, claim):
        p = self.predict([(evidence, claim)])[0]
        return LABELS[int(p.argmax())], {l: float(v) for l, v in zip(LABELS, p)}


if __name__ == "__main__":
    import sys

    nli = NLI(sys.argv[1], device=sys.argv[2] if len(sys.argv) > 2 else "GPU")
    ev = "The Eiffel Tower was completed in 1889 and is 330 metres tall."
    for claim in ["The Eiffel Tower was finished in the 19th century.",
                  "The Eiffel Tower was completed in 1925.",
                  "The Eiffel Tower is painted brown."]:
        label, p = nli.classify(ev, claim)
        print(f"{claim:52s} {label:14s}", {k: round(v, 3) for k, v in p.items()})
