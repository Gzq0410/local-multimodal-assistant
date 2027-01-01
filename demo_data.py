"""Download the optional public demonstration set into a new directory."""
import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

PAPERS = ("1312.5602", "1506.02640", "1512.03385", "1706.03762", "1707.06347", "1810.04805")
COCO = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def fetch(url, path):
    print("GET", url)
    with urlopen(url, timeout=120) as response, path.open("xb") as file:
        shutil.copyfileobj(response, file)


def main():
    cli = argparse.ArgumentParser(description="下载六篇 arXiv 论文及 COCO128 的 128 张图片")
    cli.add_argument("folder", type=Path, nargs="?", default=Path("data"))
    out = cli.parse_args().folder.resolve()
    if out.exists():
        cli.error("目标已存在，请指定一个新的目录")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "sample"
        (stage / "papers").mkdir(parents=True)
        (stage / "inbox").mkdir()
        for number in PAPERS:
            folder = "inbox" if number == "1810.04805" else "papers"
            target = stage / folder / (number + ".pdf")
            fetch("https://arxiv.org/pdf/" + number, target)
            with target.open("rb") as f:
                if f.read(5) != b"%PDF-":
                    raise ValueError(f"无效 PDF {number}")
        archive = Path(tmp) / "coco.zip"
        fetch(COCO, archive)
        images = stage / "coco128/images/train2017"
        images.mkdir(parents=True)
        with zipfile.ZipFile(archive) as z:
            names = [s for s in z.namelist() if re.fullmatch(r"coco128/images/train2017/\d+\.jpg", s)]
            if len(names) != 128:
                raise ValueError("COCO128 文件数不符")
            for name in names:
                with z.open(name) as src, (images / Path(name).name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        stage.rename(out)
    print(out)


if __name__ == "__main__":
    main()
