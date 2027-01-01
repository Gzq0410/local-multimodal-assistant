# 本地多模态助手

用中英文问题检索本地 PDF，定位到具体页码和正文片段。也可以按主题移动论文，或用一句描述在本地图库中找图。所有推理都在 CPU 上完成，无需 API 密钥。

> **整理会移动 PDF。** 首次使用请先加 `--dry-run` 预览分类。只建索引时不移动文件。

## 安装与快速体验

建议使用 64 位 Python 3.11、8 GB 内存和支持 AVX2 的 x86-64 CPU。已在 Windows 上用 Python 3.11.7 测试。进入项目根目录后创建独立环境。

```bash
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 执行 `source .venv/bin/activate`。然后安装依赖并查看命令。

```bash
python -m pip install -r requirements.txt
python main.py --help
```

有自己的资料时，直接将下面命令的路径换成本地路径即可。想复现演示，可以先执行以下可选命令。脚本从 arXiv 下载 6 篇公开论文，从 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 提取全部 128 张图片。目标目录已存在时会停止，可改用另一个新目录，例如 `python demo_data.py example`。

```bash
python demo_data.py
python main.py index_papers data/papers
python main.py index_images data/coco128/images/train2017
python main.py search_paper "Transformer 的核心架构是什么？" -k 1
python main.py search_image "长颈鹿在吃树叶" -k 2
```

首次使用各项功能会按需从 Hugging Face 下载模型，全部约 555 MB。模型缓存与 SQLite 索引默认保存在当前目录的 `.agent/`。下载完成后可断网使用。环境变量 `AGENT_OFFLINE=1` 禁止自动下载，`HF_ENDPOINT` 可指定兼容的模型镜像。若 Windows 出现 DLL 初始化失败，请检查 Microsoft Visual C++ 运行库，建议使用独立的标准 CPython 环境。

## 六个命令

| 命令 | 输入与行为 |
| --- | --- |
| `index_papers` | 递归扫描目录，提取可选中文字的 PDF，按页切分并索引。 |
| `index_images` | 递归处理 JPEG、PNG、WebP、BMP 和 TIFF，只对像素内容编码。 |
| `add_paper` | 处理一篇 PDF，在其所在目录下按主题建子目录，移动文件并更新索引。若已在同名主题目录中，使用其上一级作为归档根目录。 |
| `organize_papers` | 递归处理整棵目录树，将文件归入输入目录下的主题子目录。 |
| `search_paper` | 各论文只保留最高分片段，显示路径、PDF 页序和最多 240 个正文字符，优先显示包含查询词的上下文。 |
| `search_image` | 将查询编码到图像向量空间，按余弦相似度从高到低返回路径。 |

### 单篇与批量归档

```bash
python main.py add_paper data/inbox/1810.04805.pdf --topics "CV,NLP,RL" --dry-run
python main.py add_paper data/inbox/1810.04805.pdf --topics "CV,NLP,RL"
python main.py organize_papers data/papers --topics "CV,NLP,RL" --dry-run
python main.py organize_papers data/papers --topics "CV,NLP,RL"
```

- 主题使用中英文逗号分隔。可自定义为“机器翻译,目标检测,机器人控制”等具体主题。文档总会归到所给主题中最相近的一项，因此请覆盖资料可能涉及的方向。
- 重名文件自动加 `_1`、`_2` 等后缀。已经在目标位置的文件不会再次移动。整理命令按文件执行，部分文件失败时保留其余成功结果，移动前请备份重要资料。
- 单篇命令执行后，原路径已变为 `data/inbox/NLP/1810.04805.pdf`。批量命令可重复执行。使用同一索引目录时，两处资料都能检索。

### 仅列出文件、设置数量或导出 JSON

```bash
python main.py search_paper "residual blocks and skip connections" -k 3 --files-only
python main.py search_paper "clipped surrogate objective function" --top-k 2 --json
python main.py search_image "一列火车" -k 1 --json
python main.py search_image "a zebra" --files-only -k 3
```

默认返回 5 个结果。`--files-only` 每行输出一个绝对路径。所有命令均支持 `--json`，与 `--files-only` 合用时输出路径数组。搜索分数用于同一查询内排序，不能解释为正确概率。返回码 0 表示执行成功，1 表示存在处理失败的文件，2 表示参数或运行错误。

### 在浏览器查看本地结果

```bash
python main.py search_image "一群斑马" -k 6 --html gallery.html
python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html reading.html
```

双击打开生成的 HTML。图片可以点开原图，论文链接带有页码，支持该功能的 PDF 阅读器会直接跳转。预览引用本机文件，含本地路径，不宜上传。为避免覆盖，重复导出请指定新的文件名。

### 管理索引

`--home` 放在子命令之前，或使用环境变量 `AGENT_HOME`。索引和检索请指定同一路径。

```bash
python main.py --home .agent index_papers data
python main.py --home .agent search_paper "自然语言处理" -k 3
```

从初版升级时，对每个图片目录再运行一次 `index_images`。这会复用原有图像向量，补充中文向量，额外下载约 191 MB。若仍有有效的旧版图片记录，中文查询会提示并统一使用原多语言模型。论文索引无需重建。

文件大小和修改时间未变时复用已有向量。外部移动、删除或修改后的旧记录不参与搜索，请对新位置重新索引。数据库包含绝对路径、文本与向量，请勿公开。模型可复用，本地数据库无需提交。

## 模型与计算方法

| 模块 | 实现 |
| --- | --- |
| 论文 | [Multilingual E5 Small](https://huggingface.co/Xenova/multilingual-e5-small) 将带有 `query: ` 与 `passage: ` 前缀的中英文文本映射到 384 维空间。pypdf 按页提取，每段最多 900 字符，相邻段重叠约 80 至 120 字符，分词后上限 512 个词元。 |
| 分类 | 对开头两段的向量取均值，与主题描述计算内积。CV、NLP、RL 等常见缩写先展开，以减少歧义。 |
| 中文搜图 | [Chinese CLIP ViT-B/16](https://huggingface.co/Xenova/chinese-clip-vit-base-patch16) 对完整图片缩放编码。查询含汉字时，对原句和追加“的照片”的描述分别编码，取两次图文余弦相似度的均值。 |
| 其他语言搜图 | [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32) 处理居中裁剪的 224 × 224 图像，[多语言 CLIP 文本编码器](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) 进行掩码均值池化，再通过原模型的线性投影得到 512 维向量。 |
| 检索与存储 | ONNX Runtime 运行量化模型。单位向量以 float32 存入 SQLite，NumPy 计算内积。两路图像向量各 512 维，独立匹配。论文段落按字面查询词覆盖率最多加 0.016 分，密集引文扣 0.035 分。文档总分取最佳段落的 50%、前四段高分结果均值的 30% 和开头段落原始相似度的 20%。 |

模型下载和编码位于 `assistant/models.py`，文件处理及检索位于 `assistant/library.py`，入口为 `main.py`。替换编码器后请使用新的索引目录。

## 演示报告

以下是本机实测命令及其标准输出在结果窗口中的截图。测试集采用题目附录中的 6 篇代表性论文和完整 COCO128，索引与检索只使用图片像素，基准评测在排序结束后才读取图像标注。

### 1 · 论文归档

单篇 BERT 被移入 NLP。批量整理另 5 篇时，YOLO 与 ResNet 进入 CV，Transformer 进入 NLP，Atari DQN 和 PPO 进入 RL。6 篇均符合预期。再次批量运行时复用 5 篇、移动 0 篇。

![单篇处理、批量处理和实际目标目录](docs/archive.png)

### 2 · 在论文中定位答案

中文架构问题返回 [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) 第 2 页，片段指出模型依赖注意力机制建立全局关系。关于残差连接和裁剪目标的查询分别命中 [ResNet](https://arxiv.org/pdf/1512.03385) 第 4 页和 [PPO](https://arxiv.org/pdf/1707.06347) 第 3 页。页码从 PDF 第一页起算。

![三次检索的文件路径、分数、页码和摘要片段](docs/papers.png)

### 3 · 以文搜图

全部 128 张图片成功建立索引。查看返回图片后确认，“长颈鹿在吃树叶”的第一名是树旁的长颈鹿，“一列火车”返回轨道上的列车，“一群斑马”返回草地上的斑马。重复导入复用全部 128 条记录。

![COCO128 索引和中文查询结果](docs/images.png)

### 4 · 版本对比

在同一台机器、同一组文件上比较初版 `bdb2049` 与当前版。[逐项评测数据](docs/metrics.json) 包含各中文类别首次命中的名次、论文问题和返回的论文编号。

| 指标 | 初版 | 优化后 |
| --- | ---: | ---: |
| 中文类别在第一张命中 | 33/71（46.5%） | 50/71（70.4%） |
| 中文类别在前五张内命中 | 58/71（81.7%） | 67/71（94.4%） |
| 论文问题在第一篇命中 | 11/12 | 12/12 |

图像评测对 COCO 的每个类别用一个中文名称查询，统计 128 张图片中确有标注的 71 类。只要前 K 张中有一张包含目标类别就算命中，每类权重相同。论文评测使用每篇两个问题，按第一名的文件编号判定。以上样本用于方案选择和调试，不能推断其他数据集的准确率。

**复现评测**　在独立索引下执行以下命令。假设已下载演示数据，另将 [COCO128 原始压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 保存为 `coco128.zip`。无需手动解压标注。

```bash
python main.py --home .bench index_papers data
python main.py --home .bench index_images data/coco128/images/train2017
python evaluate.py --home .bench
python evaluate.py --home .bench coco128.zip
```

### 局限与测试

“一群斑马”的首张从玩具熊变为单只斑马，类别正确但数量不符。“剪刀”首次命中排第 20，“椅子”从第 2 降到第 8。数量、小物体和背景仍会影响排序。扫描版 PDF 需要先做 OCR。双栏文字、公式的提取顺序可能有误，长段落也可能被分词器截断。当前逐行计算相似度，适合小型个人资料库。

下列测试使用临时目录和固定向量，验证文件处理逻辑，无需联网。上面的演示使用真实模型。

```bash
python -m unittest discover -s tests -v
```
