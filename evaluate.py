"""Evaluate sample papers or COCO128. Labels are read only after image ranking."""
import argparse
import json
import os
import zipfile
from pathlib import Path

from assistant.library import Library

PAPERS = {
    "1706.03762": ["Transformer 的核心架构是什么？", "multi-head attention mechanism"],
    "1506.02640": ["YOLO 的网络结构是什么？", "如何用单个网络检测物体的位置和类别？"],
    "1512.03385": ["深层网络里的残差连接", "residual blocks and skip connections"],
    "1810.04805": ["双向预训练语言模型", "BERT"],
    "1707.06347": ["PPO 如何优化强化学习策略？", "clipped surrogate objective function"],
    "1312.5602": ["用深度强化学习打游戏", "Atari games"],
}


def evaluate_papers(lib):
    rows = []
    for paper_id, questions in PAPERS.items():
        for query in questions:
            ranked = lib.search("paper", query, 7)
            if len(ranked) != 6 or {Path(row["path"]).stem for row in ranked} != set(PAPERS):
                raise ValueError("请使用仅索引了全部六篇示例论文的 --home")
            rows.append(dict(query=query, expected=paper_id, found=Path(ranked[0]["path"]).stem))
    return {"queries": len(rows), "hit@1": sum(r["expected"] == r["found"] for r in rows), "rows": rows}

NAMES = (
    "人 自行车 汽车 摩托车 飞机 公共汽车 火车 卡车 船 红绿灯 "
    "消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 "
    "大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 "
    "滑雪板 单板滑雪 运动球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 "
    "葡萄酒杯 杯子 叉子 餐刀 勺子 碗 香蕉 苹果 三明治 橙子 "
    "西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 "
    "餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 "
    "烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷"
).split()


def evaluate(lib, archive):
    with zipfile.ZipFile(archive) as z:
        files = {Path(s).stem for s in z.namelist() if s.startswith("coco128/images/") and s.endswith(".jpg")}
        if len(files) != 128:
            raise ValueError("需要 COCO128 原始压缩包")
        ranking = {}
        for name in NAMES:
            rows = lib.search("image", name, 129)
            hits = [Path(r["path"]).stem for r in rows]
            if len(hits) != 128 or set(hits) != files:
                raise ValueError("请在独立的 --home 下只索引完整 COCO128 图片目录")
            ranking[name] = hits
        truth = {s: set() for s in files}
        for entry in z.namelist():
            if entry.startswith("coco128/labels/") and entry.endswith(".txt") and Path(entry).stem in files:
                for line in z.read(entry).decode().splitlines():
                    if line.strip():
                        truth[Path(entry).stem].add(int(line.split()[0]))
    ranks = {}
    for i, name in enumerate(NAMES):
        rank = next((j for j, key in enumerate(ranking[name], 1) if i in truth[key]), None)
        if rank is not None:
            ranks[name] = rank
    return {"queries": len(ranks), "hit@1": sum(r == 1 for r in ranks.values()),
            "hit@5": sum(r <= 5 for r in ranks.values()), "first_hit": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coco_zip", type=Path, nargs="?", help="提供 COCO128 ZIP 时评测图片，否则评测论文")
    parser.add_argument("--home", type=Path, default=Path(os.getenv("AGENT_HOME", ".agent")))
    args = parser.parse_args()
    lib = Library(args.home)
    try:
        scores = evaluate(lib, args.coco_zip) if args.coco_zip else evaluate_papers(lib)
        print(json.dumps(scores, ensure_ascii=False, indent=2))
    finally:
        lib.db.close()
