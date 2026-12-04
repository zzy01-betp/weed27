import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CURATED_RAW, SCAN  # noqa: E402

import csv
from collections import defaultdict

# ============ 配置区 ============
SRC_ROOT = CURATED_RAW
OUTPUT_CSV = os.path.join(SCAN, "step1_inventory.csv")
OUTPUT_SUMMARY = os.path.join(SCAN, "step1_summary.txt")

# 物种编码表
SPECIES_MAP = {
    "长芒苋": "301", "反枝苋": "302", "苋": "303", "绿穗苋": "304",
    "老鸦谷": "306", "凹头苋": "307", "皱果苋": "308", "假刺苋": "311",
    "鲍氏苋": "313", "合被苋": "315",
    "曼陀罗": "316", "洋金花": "317", "马儿藤": "318",
    "刺果瓜": "401", "刺囊瓜": "402", "番马瓟": "403", "马瓟儿": "404",
    "苦瓜": "406", "甜瓜": "407", "黄瓜": "408", "丝瓜": "409",
    "小冬瓜": "410", "葫芦": "411", "南瓜": "412", "西葫芦": "413",
    "刺角瓜": "415", "红瓜": "416", "拇指西瓜": "418", "超羊脆甜": "419"
}
# 按名称长度降序，避免"苋"误匹配"反枝苋"
SPECIES_SORTED = sorted(SPECIES_MAP.items(), key=lambda x: -len(x[0]))

STAGE_MAP = {
    "萌芽期": "01", "第一阶段": "01",
    "第二阶段": "02", "第三阶段": "03",
    "第四阶段": "04", "第五阶段": "05",
}


def find_species(parts):
    for part in parts:
        for name, code in SPECIES_SORTED:
            if part == name or part.startswith(name + "（") or part.startswith(name + "("):
                return code, name
    return None, None


def find_stage(parts):
    for part in parts:
        for key, val in STAGE_MAP.items():
            if part.startswith(key):
                return val
    return None


def find_individual(parts):
    for part in parts:
        p = part.strip()
        if p.endswith("#") and p[:-1].isdigit():
            return p[:-1].zfill(3)
    return None


def main():
    print("开始扫描...")
    records = []
    unknown = []

    for dirpath, _, filenames in os.walk(SRC_ROOT):
        parts = dirpath.split(os.sep)
        for fn in filenames:
            if not fn.lower().endswith((".jpg", ".jpeg")):
                continue
            species_code, species_name = find_species(parts)
            stage_code = find_stage(parts)
            ind_code = find_individual(parts)
            fpath = os.path.join(dirpath, fn)
            try:
                size = os.path.getsize(fpath)
            except OSError:
                continue
            rec = {
                "path": fpath,
                "filename": fn,
                "species_code": species_code or "",
                "species_name": species_name or "",
                "stage_code": stage_code or "",
                "ind_code": ind_code or "",
                "size": size,
            }
            if not species_code:
                unknown.append(rec)
            else:
                records.append(rec)

    print(f"扫描完成。有效图片 {len(records)} 张，未能识别物种 {len(unknown)} 张。")

    # 写清单 CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "path", "filename", "species_code", "species_name",
            "stage_code", "ind_code", "size"
        ])
        writer.writeheader()
        writer.writerows(records)
    print(f"清单已保存: {OUTPUT_CSV}")

    # 生成汇总
    stats = defaultdict(lambda: {"count": 0, "individuals": set(), "stages": set()})
    for r in records:
        s = stats[r["species_code"]]
        s["count"] += 1
        s["individuals"].add((r["stage_code"], r["ind_code"]))
        s["stages"].add(r["stage_code"])

    lines = []
    lines.append("=" * 80)
    lines.append(f"{'物种编码':<10} | {'物种名':<12} | {'照片数':<8} | {'个体数':<8} | {'分期数':<8}")
    lines.append("-" * 80)
    total_files = 0
    total_inds = 0
    code_to_name = {v: k for k, v in SPECIES_MAP.items()}
    for code in sorted(stats.keys()):
        s = stats[code]
        lines.append(f"{code:<10} | {code_to_name.get(code, '?'):<12} | {s['count']:<8} | {len(s['individuals']):<8} | {len(s['stages']):<8}")
        total_files += s["count"]
        total_inds += len(s["individuals"])
    lines.append("-" * 80)
    lines.append(f"{'总计':<10} | {'':<12} | {total_files:<8} | {total_inds:<8} |")
    lines.append("=" * 80)

    if unknown:
        lines.append(f"\n未能识别物种的图片：{len(unknown)} 张")
        lines.append("示例（前10条路径）：")
        for r in unknown[:10]:
            lines.append(f"  {r['path']}")

    summary_text = "\n".join(lines)
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\n汇总已保存: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()