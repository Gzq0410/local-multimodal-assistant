"""Local CPU model backends. All vectors are returned as unit float32 rows."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from safetensors.numpy import load_file
from tokenizers import Tokenizer

REPOS = {
    "zh": "Xenova/chinese-clip-vit-base-patch16",
    "paper": "Xenova/multilingual-e5-small",
    "clip": "Xenova/clip-vit-base-patch32",
    "multi": "sentence-transformers/clip-ViT-B-32-multilingual-v1",
}
HASHES = {
    ("zh", "onnx/model_quantized.onnx"): "a2c2849329eafb24100acec5a9421a39f8cb445296444c5c98855b69e5e7a751",
    ("zh", "tokenizer.json"): "7dfbf1966ebf99d471c3796e9b457329d2b2182b817e144f1e904b957745c839",
    ("paper", "onnx/model_quantized.onnx"): "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    ("paper", "tokenizer.json"): "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ("clip", "onnx/vision_model_quantized.onnx"): "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    ("multi", "onnx/model_quint8_avx2.onnx"): "fbc8fbeaa5237d96bd1bf430057c70d34de8334a463e933a5faa305f6caeed9c",
    ("multi", "tokenizer.json"): "5b4e1a8171c81dfd666ae40265b9530c6e0b3d53923fe8ac493dcc84229adf81",
    ("multi", "2_Dense/model.safetensors"): "d12568dc7300970a4d3dbb49068ad16cd89b99840b74b026f8e48071e9414f74",
}


def asset(home, repo, name):
    target = home / "models" / repo / Path(name).name
    if target.is_file():
        return target
    if os.environ.get("AGENT_OFFLINE") == "1":
        raise FileNotFoundError(f"离线模式缺少 {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{host}/{REPOS[repo]}/resolve/main/{name}"
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with urlopen(url, timeout=120) as source, temp.open("wb") as dest:
            while block := source.read(1024 * 1024):
                digest.update(block)
                dest.write(block)
        if digest.hexdigest() != HASHES[repo, name]:
            raise ValueError(f"{name} 校验失败，请检查模型版本与下载源")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def session(path):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = min(4, os.cpu_count() or 1)
    return ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


class TextEncoder:
    """Use E5 for PDF chunks, or multilingual DistilBERT + projection for CLIP."""
    def __init__(self, home, repo="paper"):
        self.tok = Tokenizer.from_file(str(asset(home, repo, "tokenizer.json")))
        self.projection = None
        if repo == "paper":
            self.tok.enable_padding(pad_id=1, pad_token="<pad>")
            self.tok.enable_truncation(max_length=512)
            self.model = session(asset(home, repo, "onnx/model_quantized.onnx"))
        else:
            self.tok.enable_padding()
            self.tok.enable_truncation(max_length=128)
            self.model = session(asset(home, repo, "onnx/model_quint8_avx2.onnx"))
            weights = load_file(str(asset(home, repo, "2_Dense/model.safetensors")))
            self.projection = weights["linear.weight"].T

    def encode(self, texts, prefix=""):
        result = []
        for i in range(0, len(texts), 8):
            batch = self.tok.encode_batch([prefix + s for s in texts[i:i+8]])
            ids = np.array([t.ids for t in batch], dtype=np.int64)
            mask = np.array([t.attention_mask for t in batch], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask}
            if self.projection is None:
                inputs["token_type_ids"] = np.zeros_like(ids)
            hidden = self.model.run(None, inputs)[0]
            weights = mask.astype(np.float32)[..., None]
            vectors = (hidden * weights).sum(1) / weights.sum(1)
            if self.projection is not None:
                vectors = vectors @ self.projection
            result.append(unit(vectors))
        return np.vstack(result)


def pixels(rgb):
    values = np.asarray(rgb, dtype=np.float32) / 255
    values -= np.array([.48145466, .4578275, .40821073], np.float32)
    values /= np.array([.26862954, .26130258, .27577711], np.float32)
    return values.transpose(2, 0, 1)[None]


class ChineseClip:
    """The joint ONNX graph exposes both encoders as independent outputs."""
    def __init__(self, home):
        self.model = session(asset(home, "zh", "onnx/model_quantized.onnx"))
        self.tok = Tokenizer.from_file(str(asset(home, "zh", "tokenizer.json")))
        self.tok.enable_truncation(max_length=128)
        self.opts = ort.RunOptions()
        self.opts.only_execute_path_to_fetches = True

    def _run(self, output, ids, batch):
        inputs = dict(input_ids=ids, attention_mask=np.ones_like(ids), pixel_values=batch)
        return unit(self.model.run([output], inputs, self.opts)[0])

    def query(self, text):
        ids = np.array([self.tok.encode(text).ids], np.int64)
        return self._run("text_embeds", ids, np.zeros((1, 3, 224, 224), np.float32))[0]

    def image(self, path):
        with Image.open(path) as src:
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            batch = pixels(rgb.resize((224, 224), Image.Resampling.BICUBIC))
        return self._run("image_embeds", np.array([[101, 102]], np.int64), batch)


class VisionEncoder:
    def __init__(self, home):
        self.model = session(asset(home, "clip", "onnx/vision_model_quantized.onnx"))

    def encode(self, path):
        with Image.open(path) as src:
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            im = ImageOps.fit(rgb, (224, 224), Image.Resampling.BICUBIC)
            batch = pixels(im)
        return unit(self.model.run(None, {"pixel_values": batch})[0])
