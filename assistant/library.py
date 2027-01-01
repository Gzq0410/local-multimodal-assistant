"""File discovery, page-aware indexing, retrieval and topic-based organization."""
import re
import sqlite3
import warnings
from functools import cached_property
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from .models import ChineseClip, TextEncoder, VisionEncoder

SUFFIXES = {"paper": {".pdf"}, "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}}
ALIASES = {
    "cv": "Computer vision: image recognition, object detection and segmentation",
    "nlp": "Natural language processing: language models, machine translation and text understanding",
    "rl": "Reinforcement learning: agents, rewards, action policies and environments",
    "ml": "Machine learning algorithms, training and statistical inference",
    "多模态": "Multimodal learning: joint vision and language representations",
    "生成模型": "Generative modeling: diffusion, GAN and variational autoencoders",
    "具身智能": "Embodied AI: robots, manipulation and vision-language-action models",
}


def parse_topics(raw):
    topics = [s.strip() for s in re.split("[,，]", raw)]
    for s in topics:
        if (not s or s.endswith(".") or len(s) > 100 or re.search(r'[<>:"/\\|?*\x00-\x1f]', s)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", s)):
            raise ValueError(f"主题不能用作目录名 {s!r}")
    if len(set(s.casefold() for s in topics)) != len(topics):
        raise ValueError("请删除重复主题")
    return topics


def scan(root, kind):
    if not root.is_dir():
        raise ValueError(f"目录不存在 {root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUFFIXES[kind]
                  and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()))


def pages(path):
    chunks = []
    with path.open("rb") as f:
        reader = PdfReader(f)
        for page_no, page in enumerate(reader.pages, 1):
            text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", page.extract_text() or "")
            text = " ".join(text.split())
            pos = 0
            while pos < len(text):
                end = pos + 900
                if end < len(text):
                    boundary = text.rfind(" ", pos+760, end)
                    if boundary > pos:
                        end = boundary
                chunks.append((page_no, text[pos:end]))
                if end >= len(text):
                    break
                start = text.find(" ", end-120, end-80)
                pos = start+1 if start >= 0 else end-120
    if not chunks:
        raise ValueError("没有可提取文字，请先进行 OCR")
    return chunks


def signature(path):
    st = path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def query_terms(query):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]+|[\u4e00-\u9fff]{2,}", query)
    stop = {"the", "is", "how", "what", "for", "are", "and", "of", "to", "in", "on", "with"}
    return set(w.lower() for w in words) - stop


def passage_score(content, cosine, terms):
    # Prefer verbatim model names and show the region that contains them.
    lower = content.lower()
    matches = [lower.find(word) for word in terms if word in lower]
    if matches:
        cosine += .016 * len(matches) / len(terms)
    citations = re.findall(r"\[\s*(?:\d{1,4}|[A-Za-z]+\+?\d{2}[a-z]?)\s*\]", content)
    if len(citations) >= 4 or content.count("In:") >= 2:
        cosine -= .035
    start = max(0, min(matches, default=0) - 75)
    end = start + 240
    snippet = ("…" if start else "") + content[start:end].strip()
    return cosine, snippet + ("…" if end < len(content) else "")


def destination(path, root, label, reserved):
    folder = root / label
    if folder.is_symlink() or folder.resolve().parent != root.resolve():
        raise ValueError("目标目录不能是外部链接")
    candidate = folder / path.name
    if candidate == path:
        return path
    i = 1
    while candidate.exists() or candidate.is_symlink() or candidate in reserved:
        candidate = folder / f"{path.stem}_{i}{path.suffix}"
        i += 1
    return candidate


class Library:
    def __init__(self, home):
        self.home = home
        home.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(home / "library.db")
        self.db.execute("""CREATE TABLE IF NOT EXISTS items(
            path TEXT, kind TEXT, stamp TEXT, seq INTEGER, page INTEGER,
            content TEXT, vector BLOB, PRIMARY KEY(path,seq))""")
        self.db.execute("CREATE INDEX IF NOT EXISTS kinds ON items(kind)")

    @cached_property
    def paper(self):
        return TextEncoder(self.home)

    @cached_property
    def vision(self):
        return VisionEncoder(self.home)

    @cached_property
    def captions(self):
        return TextEncoder(self.home, "multi")

    @cached_property
    def chinese(self):
        return ChineseClip(self.home)

    def prepare(self, path, kind):
        before = signature(path)
        cached = self.db.execute(
            "SELECT page,content,vector FROM items WHERE path=? AND stamp=? ORDER BY seq",
            (str(path), before)).fetchall()
        if cached and (kind == "paper" or len(cached[0][2]) == 1024 * 4):
            return before, [(p, s) for p, s, _ in cached], np.stack(
                [np.frombuffer(v, np.float32) for _, _, v in cached]), True
        if kind == "paper":
            chunks = pages(path)
            vectors = self.paper.encode([s for _, s in chunks], "passage: ")
        else:
            chunks = [(0, "")]
            original = (np.frombuffer(cached[0][2], np.float32)[None]
                        if cached else self.vision.encode(path))
            vectors = np.concatenate([original, self.chinese.image(path)], axis=1)
        if signature(path) != before:
            raise ValueError("文件在索引时发生变化，请重试")
        return before, chunks, vectors, False

    def save(self, old, target, kind, stamp, chunks, vectors):
        with self.db:
            self.db.execute("DELETE FROM items WHERE path IN (?,?)", (str(old), str(target)))
            self.db.executemany("INSERT INTO items VALUES(?,?,?,?,?,?,?)", (
                (str(target), kind, stamp, i, page, text, v.astype(np.float32).tobytes())
                for i, ((page, text), v) in enumerate(zip(chunks, vectors, strict=True))))

    def ingest(self, paths, kind, root=None, topics=None, preview=False):
        reserved = set()
        counts = dict(scanned=len(paths), indexed=0, reused=0, moved=0, failed=0)
        changes, errors = [], []
        if topics:
            desc = [ALIASES.get(t.casefold(), t) for t in topics]
            queries = self.paper.encode(desc, "query: ")
        for path in paths:
            try:
                stamp, chunks, vectors, cached = self.prepare(path, kind)
                target = path
                if topics:
                    # Title and abstract usually occur in the first two chunks.
                    scores = queries @ vectors[:2].mean(axis=0)
                    label = topics[int(scores.argmax())]
                    target = destination(path, root, label, reserved)
                    reserved.add(target)
                    if target != path and not preview:
                        target.parent.mkdir(exist_ok=True)
                        if signature(path) != stamp:
                            raise ValueError("移动前文件发生变化")
                        # Exclusive creation prevents overwriting a concurrent arrival.
                        with target.open("xb"):
                            pass
                        try:
                            path.replace(target)
                        except OSError:
                            target.unlink(missing_ok=True)
                            raise
                        counts["moved"] += 1
                    changes.append(dict(source=str(path), target=str(target), topic=label,
                                        score=round(float(scores.max()), 4)))
                if not preview and (not cached or target != path):
                    self.save(path, target, kind, stamp, chunks, vectors)
                if not preview:
                    counts["reused" if cached else "indexed"] += 1
            except Exception as exc:
                errors.append(f"{path.name} — {exc}")
                counts["failed"] += 1
        return dict(**counts, preview=preview, changes=changes, errors=errors)

    def image_query(self, query):
        if re.search(r"[\u3400-\u9fff]", query):
            old = self.db.execute(
                "SELECT path,stamp FROM items WHERE kind='image' AND length(vector)=2048")
            for path, stamp in old:
                try:
                    if signature(Path(path)) != stamp:
                        continue
                except OSError:
                    continue
                warnings.warn("存在旧版图像索引，暂用多语言模型。请重新运行 index_images 升级。")
                break
            else:
                raw = self.chinese.query(query)
                photo = self.chinese.query(query + "的照片")
                return slice(512, 1024), (raw + photo) / 2
        return slice(0, 512), self.captions.encode([query])[0]

    def search(self, kind, query, limit):
        if not query.strip():
            raise ValueError("查询不能为空")
        if not self.db.execute("SELECT 1 FROM items WHERE kind=? LIMIT 1", (kind,)).fetchone():
            return []
        terms = query_terms(query)
        if kind == "paper":
            span = slice(None)
            q = self.paper.encode([query], "query: ")[0]
        else:
            span, q = self.image_query(query.strip())
        best = {}
        top_scores = {}
        opening = {}
        cursor = self.db.execute(
            "SELECT path,stamp,page,content,vector FROM items WHERE kind=? ORDER BY path,seq", (kind,))
        last, valid = None, False
        for name, stamp, page, content, blob in cursor:
            if name != last:
                last = name
                try:
                    valid = signature(Path(name)) == stamp
                except OSError:
                    valid = False
            if not valid:
                continue
            score = float(np.frombuffer(blob, np.float32)[span] @ q)
            snippet = ""
            if kind == "paper":
                opening.setdefault(name, score)
                score, snippet = passage_score(content, score, terms)
                top_scores[name] = sorted(top_scores.get(name, []) + [score], reverse=True)[:4]
            if name not in best or score > best[name]["score"]:
                best[name] = dict(path=name, score=score, page=page, snippet=snippet)
        for name, scores in top_scores.items():
            # Use the opening as a weak document-level signal, never as the snippet by default.
            best[name]["score"] = .5 * scores[0] + .3 * sum(scores) / len(scores) + .2 * opening[name]
        return sorted(best.values(), key=lambda row: -row["score"])[:limit]
