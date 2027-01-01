"""论文整理和图文检索的命令行入口。"""
import argparse
import json
import os
import sys
from pathlib import Path

from assistant.library import Library, parse_topics, scan
from assistant.preview import section, write_page


def parser():
    cli = argparse.ArgumentParser(description="本地论文和图片管理助手")
    cli.add_argument("--home", type=Path, default=Path(os.getenv("AGENT_HOME", ".agent")),
                     help="模型和索引目录，默认 .agent")
    sub = cli.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("index_papers", "递归索引 PDF"), ("index_images", "递归索引图片"),
        ("add_paper", "分类并移动一篇 PDF"), ("organize_papers", "批量分类并移动 PDF"),
        ("search_paper", "按内容检索论文"), ("search_image", "通过文字检索图片")
    ]:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--json", action="store_true", help="输出 JSON")
        if name.startswith("search"):
            p.add_argument("query")
            p.add_argument("-k", "--top-k", type=int, default=5)
            p.add_argument("--files-only", action="store_true", help="仅返回文件路径")
            p.add_argument("--html", type=Path, help="生成可点击的本地预览页，指定新的 .html 文件")
        else:
            p.add_argument("path", type=Path)
            if name in {"add_paper", "organize_papers"}:
                p.add_argument("--topics", required=True, type=parse_topics)
                p.add_argument("--dry-run", action="store_true", help="预览，不移动或写入索引")
    return cli


def short(path):
    return Path(os.path.relpath(path)).as_posix() if Path(path).drive == Path.cwd().drive else str(path)


def main(argv=None):
    a = parser().parse_args(argv)
    kind = "image" if "image" in a.command else "paper"
    lib = Library(a.home.expanduser().resolve())
    try:
        if a.command.startswith("search"):
            if a.top_k < 1:
                raise ValueError("top-k 必须大于零")
            rows = lib.search(kind, a.query, a.top_k)
            if a.html:
                title = "论文检索" if kind == "paper" else "以文搜图"
                write_page(a.html, title, [section(kind, a.query, rows)])
            if a.json:
                print(json.dumps([r["path"] for r in rows] if a.files_only else rows, ensure_ascii=False))
            elif a.files_only:
                for r in rows:
                    print(r["path"])
            elif not rows:
                print("没有有效记录，请先索引文件。")
            else:
                for i, r in enumerate(rows, 1):
                    page = f"  p.{r['page']}" if r["page"] else ""
                    print(f"{i:02d}  {r['score']:.4f}  {short(r['path'])}{page}")
                    if r["snippet"]:
                        print("    " + r["snippet"])
            return 0
        raw = a.path.expanduser()
        root = raw.resolve()
        if a.command == "add_paper":
            if raw.is_symlink() or not root.is_file() or root.suffix.lower() != ".pdf":
                raise ValueError("请输入有效 PDF 文件路径，不支持符号链接")
            paths, root = [root], root.parent
            # 再次整理已经归档的论文时，避免出现 CV/CV 这样的目录。
            if root.name in a.topics:
                root = root.parent
        else:
            paths = scan(root, kind)
        result = lib.ingest(paths, kind, root, getattr(a, "topics", None), getattr(a, "dry_run", False))
        if a.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            for row in result["changes"]:
                print(f"{row['score']:.4f}  {short(row['source'])} -> {short(row['target'])}")
            if result["preview"]:
                print("预览完成，未移动文件或更新索引。")
            print("扫描 {scanned}  新建或更新 {indexed}  复用 {reused}  移动 {moved}  失败 {failed}".format(**result))
            for msg in result["errors"]:
                print(msg, file=sys.stderr)
        return 1 if result["failed"] else 0
    finally:
        lib.db.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"错误 — {exc}", file=sys.stderr)
        sys.exit(2)
