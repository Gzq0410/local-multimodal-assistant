# 实验二：本地文献和图片管理助手

下载的论文经常只有一个编号，比如 `1706.03762.pdf`。如果只记得这篇文章讲了 Transformer 的结构，就很难靠文件名把它找出来。这次实验做了一个命令行工具，可以直接用中文或英文提问，查到论文所在的文件夹、页码和相关段落。它也能按主题整理论文，或者根据一句话在本地找图。

实验用了题目附录里的 6 篇论文和 COCO128 的全部 128 张图片。运行截图和两版程序的对比放在[实验结果](#实验结果)里。

## 运行环境

测试环境是 Windows、Python 3.11.7（64 位），用 CPU 跑模型。建议有 8 GB 内存，CPU 支持 AVX2。下面的命令都在 `main.py` 所在目录执行。

```bash
python -m venv .venv
```

Windows PowerShell 下用 `.\.venv\Scripts\Activate.ps1` 激活环境，macOS 和 Linux 下用 `source .venv/bin/activate`。然后安装依赖。

```bash
python -m pip install -r requirements.txt
python main.py --help
```

第一次用到某个模型时，程序会从 Hugging Face 下载相应文件。所有模型加起来约 555 MB，下完以后就能离线运行，不需要 API 密钥。Windows 下如果出现 DLL 初始化失败，可以检查 Visual C++ 运行库，或换用标准 CPython 创建的独立环境。

## 怎么用

### 1. 导入论文和图片

已经有论文和图片的话，跳过第一行，把后两行换成自己的目录就行。下面用的是实验数据。

```bash
python demo_data.py
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
```

`demo_data.py` 会下载 6 篇 arXiv 论文和 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 的图片。为了测试单篇分类，BERT 那篇放在 `data/inbox`，所以第一次扫描 `data/papers` 时只会找到 5 篇，这是正常的。若 `data` 已经存在，可以用 `python demo_data.py example` 换一个新目录，后面的路径也要相应修改。

建索引时会扫描子目录，原文件留在原处。论文需要是能选中文字的 PDF，扫描件要先做 OCR。图片支持 JPEG、PNG、WebP、BMP 和 TIFF。

### 2. 搜论文和图片

```bash
python main.py search_paper "Transformer 的核心架构是什么？" -k 1
python main.py search_paper "residual blocks and skip connections" -k 3 --files-only
python main.py search_image "长颈鹿在吃树叶" -k 2
python main.py search_image "a zebra" --json
```

搜论文时，同一篇文章只显示一次，页码从 PDF 第一页开始算。每条结果最多摘出 240 个正文字符。搜图片时按相似度从高到低列出文件。分数用来比较同一次搜索的结果，不能当成正确率。

| 参数 | 用法 |
| --- | --- |
| `-k` 或 `--top-k` | 指定返回几个结果，默认 5 个 |
| `--files-only` | 只输出文件的绝对路径，每行一个 |
| `--json` | 六个命令都支持，和 `--files-only` 一起用时得到路径数组 |
| `--html` | 把搜索结果另存成网页，可以直接看图或打开论文 |

例如，想把几张图片放在一起比较，可以生成一个本地网页。

```bash
python main.py search_image "一群斑马" -k 6 --html gallery.html
python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html reading.html
```

双击 HTML 文件就能查看。点击图片可以打开原图，论文链接带有页码，支持页码跳转的阅读器可以直接定位。网页引用的是本地文件，里面有完整路径，适合留在本机。重复导出时需要换一个文件名。

### 3. 按主题整理论文

**这一步会移动 PDF。** 先加 `--dry-run` 看一下准备分到哪里，确认后再执行下一条。以单独放在 `inbox` 里的 BERT 为例。

```bash
python main.py add_paper data/inbox/1810.04805.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper data/inbox/1810.04805.pdf --topics "CV,NLP,RL"
```

运行后，文件移到了 `data/inbox/NLP/1810.04805.pdf`，索引也跟着更新。其余 5 篇用批量命令处理。

```bash
python main.py organize_papers data/papers --topics "CV,NLP,RL" --dry-run
python main.py organize_papers data/papers --topics "CV,NLP,RL"
```

主题可以换成自己的，比如 `"机器翻译,目标检测,机器人控制"`。程序会从给出的主题里选一个最接近的，如果有些论文和所有选项都不太相关，预览时就要多留意。

目标目录有重名文件时，程序会给新文件加上 `_1`、`_2` 等后缀。已经分到正确目录的文件会留在原处。如果中途有一篇处理失败，前面已经移动的文件仍会保留在新位置。

## 实现思路

### 论文检索和分类

整篇论文只存一个向量的话，搜到文件后还得自己翻页。所以先用 pypdf 逐页提取文字，每页再切成最多 900 个字符的片段。相邻两段保留约 80 到 120 个字符的重叠，尽量避免一句话刚好被切开。每段都存下对应的文件路径和页码。

文本模型用的是 [Multilingual E5 Small](https://huggingface.co/Xenova/multilingual-e5-small)。问题前面加 `query: `，正文前面加 `passage: `，编码后各得到一个 384 维向量。每次最多处理 512 个词元，超出的部分会截断。

试搜时遇到过一个问题，参考文献里列了很多论文标题，有时会排到正文前面。于是给引用很密集的段落减了 0.035 分，直接出现查询词的段落按命中比例最多加 0.016 分。每篇论文最后按下面的公式排序。

```text
论文得分 = 0.5 × 最高段落分
         + 0.3 × 前四名段落的平均分
         + 0.2 × 第一段的原始相似度
```

不足四段时就用已有的段落求平均。第一段通常能反映论文主题，但具体答案可能在后面，所以显示页码时仍然用得分最高的那一段。

分类时取开头两段的向量平均值，再和各主题的描述算内积。CV、NLP、RL 这类缩写会先展开，再送进模型。

### 以文搜图

初版用 [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32) 配合[多语言文本编码器](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1)。同样搜斑马，输入 `a zebra` 能找到斑马，输入“一群斑马”时排第一的却是草地上的玩具熊。

后来给每张图多存了一份 [Chinese CLIP ViT-B/16](https://huggingface.co/Xenova/chinese-clip-vit-base-patch16) 的向量。查询里有汉字时，用中文模型分别算原句和加上“的照片”后的图文相似度，取平均值。其他查询继续用原来的模型。两份向量各有 512 维，检索时只用对应的那一份。

### 索引和模型文件

模型用 ONNX Runtime 在本地运行，向量用 SQLite 保存，检索时用 NumPy 算内积。实验数据量不大，直接逐条比较就够用。文件大小和修改时间都没变时，重新导入会复用之前的结果。手动移动或修改过文件后，要重新索引相应目录。

模型和索引默认放在 `.agent/`。数据库里有文件路径和论文原文，不需要上传。要换目录可以设置环境变量 `AGENT_HOME`，或者把 `--home` 放在子命令前面。

```bash
python main.py --home .agent index_papers data
python main.py --home .agent search_paper "自然语言处理" -k 3
```

如果用过初版，对每个图片目录再运行一次 `index_images` 就能补齐中文向量，额外需要下载约 191 MB。只要还有有效的旧版图片记录，程序就会提示并统一用原模型搜索。论文索引可以继续用。

## 实验结果

### 论文分类

单独添加的 BERT 分到了 NLP。批量整理时，YOLO 和 ResNet 分到了 CV，Transformer 分到了 NLP，Atari DQN 和 PPO 分到了 RL。再次运行批量命令，5 篇都复用了之前的索引，没有重复移动。

![单篇分类和批量整理后的文件路径](docs/archive.png)

### 论文检索

搜“Transformer 的核心架构是什么？”时，第一条是 [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) 第 2 页。返回的段落正好提到模型用注意力机制建立全局依赖。另两个问题分别找到了 [ResNet](https://arxiv.org/pdf/1512.03385) 第 4 页和 [PPO](https://arxiv.org/pdf/1707.06347) 第 3 页。公式和双栏排版有时会被提取成一串文字，遇到这种情况可以按页码回到原文查看。

![论文检索返回的页码和正文片段](docs/papers.png)

### 图片检索

128 张图片都成功建了索引。搜“长颈鹿在吃树叶”和“一列火车”，第一张分别是树旁的长颈鹿和轨道上的列车。搜“一群斑马”时终于找到了斑马，不过画面里只有一只，数量还是没对上。

![三次中文搜图的结果](docs/images.png)

### 两版结果对比

用相同的文件和问题，对比了初版 `bdb2049` 和改进后的结果。[评测记录](docs/metrics.json) 里有每个类别第一次命中的排名，也有每个论文问题实际返回的文件编号。

| 统计项 | 初版 | 改进后 |
| --- | ---: | ---: |
| 第 1 张图就包含目标类别 | 33/71（46.5%） | 50/71（70.4%） |
| 前 5 张图中有目标类别 | 58/71（81.7%） | 67/71（94.4%） |
| 第 1 篇论文符合预期 | 11/12 | 12/12 |

这里的 71 是这批图片中有标注的类别数。每个类别用中文名称搜一次，等所有图片排完序再读标注。前 5 张里只要有一张包含目标类别，就记一次命中。论文部分每篇设了两个问题，按返回的第一篇论文编号判断。

也有一些类别效果变差了。比如“椅子”原来排第 2，现在排第 8。“剪刀”虽然比之前好了一些，也要翻到第 20 张才找到。这批样例在调整方法时已经用过，表里的结果只能说明程序在这批数据上的表现。

## 复现评测

先按前面的步骤下载演示数据，再把 [COCO128 原始压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 保存为 `coco128.zip`，评测脚本会直接从里面读标注。这里单独用 `.bench` 存索引，避免把其他文件也搜进来。

```bash
python main.py --home .bench index_papers data
python main.py --home .bench index_images data/coco128/images/train2017
python evaluate.py --home .bench
python evaluate.py --home .bench coco128.zip
```

只想检查重名处理、索引更新、预览等功能，可以跑下面的单元测试。测试里用的是临时文件和固定向量，无需下载模型。

```bash
python -m unittest discover -s tests -v
```

## 其他说明

- `assistant/models.py` 负责模型下载和编码，`assistant/library.py` 负责文件处理和检索，`assistant/preview.py` 负责生成网页预览。
- 模型下载完后可以设置 `AGENT_OFFLINE=1`，关闭自动下载。需要用镜像时可以设置 `HF_ENDPOINT`。
- `main.py` 正常执行返回 0，有文件处理失败返回 1，参数或运行错误返回 2。
