"""Write a static local preview with links to the original files."""
from html import escape
from pathlib import Path
from string import Template

PAGE = Template("""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file:; style-src 'unsafe-inline'">
<title>$title · 本地检索</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#16333a;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{width:min(1100px,92%);margin:44px auto}
header{font-weight:650;color:#17685c;letter-spacing:.07em;border-bottom:1px solid #c4d5d2;
padding-bottom:14px}h1{margin:26px 0 5px;font-size:clamp(24px,4vw,40px);line-height:1.3}
p{margin:4px 0;color:#475e62}section{margin:22px 0 42px;display:grid;gap:16px}
.image{grid-template-columns:repeat(auto-fill,minmax(min(298px,100%),1fr))}
a{display:block;overflow:hidden;border:1px solid #d6e1de;border-radius:14px;
background:white;text-decoration:none;color:inherit}a:hover,a:focus{border-color:#08725e}
img{display:block;width:100%;height:222px;object-fit:contain;background:#e6eeeb}
div{padding:18px 20px}small{color:#17685c;font:600 14px/1.5 monospace}
h2{font-size:18px;margin:6px 0 0}h1,h2,p{overflow-wrap:anywhere}
</style><main><header>本地多模态助手　 /　$title</header>$sections</main></html>""")


def section(kind, query, rows):
    cards = []
    is_image = kind == "image"
    for i, row in enumerate(rows, 1):
        file = Path(row["path"]).resolve()
        url = escape(file.as_uri())
        name = escape(file.name)
        preview = f'<img loading="lazy" alt="{name}" src="{url}">' if is_image else ""
        location = ""
        if not is_image:
            url += f'#page={int(row["page"])}'
            location = f' · 第 {int(row["page"])} 页'
        text = escape(row["snippet"])
        cards.append(f'<a href="{url}">{preview}<div><small>#{i:02} · {row["score"]:.4f}'
                     f'{location}</small><h2>{name}</h2><p>{text}</p></div></a>')
    action = "点击图片打开原图" if is_image else "点击条目打开 PDF 对应页"
    info = f"{len(rows)} 条结果　{action}" if rows else "没有有效结果，请先建立索引。"
    return (f'<h1>{escape(query)}</h1><p>{info}</p>'
            f'<section class="{kind}">{"".join(cards)}</section>')


def write_page(target, title, sections):
    if target.suffix.lower() != ".html":
        raise ValueError("预览文件需要使用 .html 扩展名")
    with target.open("x", encoding="utf-8") as out:
        out.write(PAGE.substitute(title=escape(title), sections="".join(sections)))
