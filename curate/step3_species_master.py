import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SCAN  # noqa: E402

import csv
import os

OUTPUT_DIR = SCAN
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "species_master.csv")

# 物种主表：(编码, 中文名, 拉丁名, 别名列表, 主要来源目录, 备注)
SPECIES_MASTER = [
    # ---- 苋类 (3xx) ----
    ("301", "长芒苋", "Amaranthus palmeri", [], "重新整理杂草数据集", ""),
    ("302", "反枝苋", "Amaranthus retroflexus", [], "重新整理杂草数据集", ""),
    ("303", "苋", "Amaranthus tricolor", [], "重新整理杂草数据集", ""),
    ("304", "绿穗苋", "Amaranthus hybridus", [], "重新整理杂草数据集", ""),
    ("306", "老鸦谷", "Amaranthus cruentus", [], "重新整理杂草数据集", ""),
    ("308", "皱果苋", "Amaranthus viridis", ["邹果苋"], "重新整理杂草数据集", "注意：目录中误写为'邹果苋'"),
    ("311", "假刺苋", "Amaranthus dubius", [], "重新整理杂草数据集", ""),
    ("313", "鲍氏苋", "Amaranthus powellii", [], "重新整理杂草数据集", ""),
    ("315", "合被苋", "Amaranthus polygonoides", [], "重新整理杂草数据集", ""),

    # ---- 瓜类 (4xx) ----
    ("401", "刺果瓜", "Sicyos angulatus", [], "重新整理杂草数据集", ""),
    ("403", "番马瓟", "Melothria pendula", [], "重新整理杂草数据集", ""),
    ("404", "马瓟儿", "Zehneria japonica", [], "重新整理杂草数据集", ""),
    ("407", "甜瓜", "Cucumis melo", ["绿宝石甜瓜"], "重新整理杂草数据集", ""),
    ("408", "黄瓜", "Cucumis sativus", [], "重新整理杂草数据集", ""),
    ("409", "丝瓜", "Luffa aegyptiaca", [], "重新整理杂草数据集", ""),
    ("410", "小冬瓜", "Benincasa hispida var. chieh-qua", [], "重新整理杂草数据集", ""),
    ("411", "葫芦", "Lagenaria siceraria", [], "重新整理杂草数据集", ""),
    ("412", "南瓜", "Cucurbita moschata", [], "重新整理杂草数据集", ""),
    ("413", "西葫芦", "Cucurbita pepo", [], "重新整理杂草数据集", ""),
    ("415", "刺角瓜", "Cucumis metuliferus", [], "重新整理杂草数据集", ""),
    ("416", "红瓜", "Coccinia grandis", [], "重新整理杂草数据集", ""),
    ("418", "拇指西瓜", "Melothria scabra", [], "重新整理杂草数据集", ""),

    # ---- 其他上报物种 (3xx) ----
    ("316", "曼陀罗", "Datura stramonium", [], "杂草实验照片", "只存在于 杂草实验照片"),
    ("317", "洋金花", "Datura metel", [], "杂草实验照片", "只存在于 杂草实验照片"),

    # ---- 表格外新物种 (5xx) ----
    ("501", "豚草", "Ambrosia artemisiifolia", [], "杂草实验照片", "导师表格外新增"),
    ("502", "黄蒿", "Artemisia annua", [], "杂草实验照片", "拉丁名需确认（可能为黄花蒿）"),
    ("503", "艾", "Artemisia argyi", [], "杂草实验照片", "导师表格外新增"),
    ("504", "野艾蒿", "Artemisia lavandulifolia", [], "杂草实验照片", "导师表格外新增"),
    ("505", "龙葵", "Solanum nigrum", [], "杂草实验照片", "导师表格外新增"),
    ("506", "刺萼龙葵", "Solanum rostratum", [], "杂草实验照片", "导师表格外新增"),
]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["species_code", "chinese_name", "latin_name",
                         "aliases", "source_dir", "notes"])
        for code, cn, latin, aliases, src, note in SPECIES_MASTER:
            writer.writerow([code, cn, latin, ";".join(aliases), src, note])
    print(f"物种主表已保存: {OUTPUT_CSV}")
    print(f"共 {len(SPECIES_MASTER)} 个物种。\n")

    # 打印预览
    print("=" * 100)
    print(f"{'编码':<6} | {'中文名':<10} | {'拉丁名':<35} | {'来源目录':<20} | {'备注'}")
    print("-" * 100)
    for code, cn, latin, aliases, src, note in SPECIES_MASTER:
        alias_str = f"（别名:{','.join(aliases)}）" if aliases else ""
        print(f"{code:<6} | {cn:<10} | {latin:<35} | {src:<20} | {note}{alias_str}")
    print("=" * 100)


if __name__ == "__main__":
    main()