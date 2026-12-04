import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CURATED_EXTRA, SCAN  # noqa: E402

from collections import defaultdict

# ============ 配置区 ============
SRC_ROOT = CURATED_EXTRA
OUTPUT_SUMMARY = os.path.join(SCAN, "step2_summary.txt")

# 已知的 21 种（在重命名里已经找到的）
KNOWN_SPECIES = {
    "长芒苋", "反枝苋", "苋", "绿穗苋", "老鸦谷", "假刺苋",
    "鲍氏苋", "合被苋", "刺果瓜", "番马瓟", "马瓟儿",
    "甜瓜", "黄瓜", "丝瓜", "小冬瓜", "葫芦", "南瓜",
    "西葫芦", "刺角瓜", "红瓜", "拇指西瓜"
}

# 之前扫描中缺失的物种
MISSING_SPECIES = [
    "凹头苋", "皱果苋", "曼陀罗", "洋金花", "马儿藤",
    "苦瓜", "超羊脆甜", "刺囊瓜"
]


def main():
    print(f"开始扫描：{SRC_ROOT}\n")

    # 统计：每个物种出现多少次（照片数）、多少个文件夹
    species_hits = defaultdict(lambda: {"files": 0, "dirs": set()})
    # 未知文件夹名统计
    unknown_dirs = defaultdict(int)

    for dirpath, _, filenames in os.walk(SRC_ROOT):
        parts = dirpath.split(os.sep)

        # 判断当前路径属于哪个物种
        matched = None
        for part in parts:
            # 精确匹配已知物种
            if part in KNOWN_SPECIES or part in MISSING_SPECIES:
                matched = part
                break
            # 处理带括号的，例如 南瓜（xx）、鲍氏苋（河南三门峡）
            for sp in list(KNOWN_SPECIES) + MISSING_SPECIES:
                if part.startswith(sp + "（") or part.startswith(sp + "("):
                    matched = sp
                    break
            if matched:
                break

        if matched:
            for fn in filenames:
                if fn.lower().endswith((".jpg", ".jpeg")):
                    species_hits[matched]["files"] += 1
                    species_hits[matched]["dirs"].add(dirpath)
        else:
            # 记录未被识别的目录（仅保留末尾一级）
            for fn in filenames:
                if fn.lower().endswith((".jpg", ".jpeg")):
                    key = " / ".join(parts[-3:]) if len(parts) >= 3 else dirpath
                    unknown_dirs[key] += 1

    # 输出
    lines = []
    lines.append("=" * 80)
    lines.append(f"扫描目录：{SRC_ROOT}")
    lines.append("=" * 80)

    lines.append("\n【A. 之前缺失的物种，是否在 杂草实验照片 里存在？】")
    lines.append("-" * 80)
    lines.append(f"{'物种名':<12} | {'照片数':<8} | {'涉及文件夹数':<12} | {'状态'}")
    lines.append("-" * 80)
    for sp in MISSING_SPECIES:
        if sp in species_hits:
            s = species_hits[sp]
            lines.append(f"{sp:<12} | {s['files']:<8} | {len(s['dirs']):<12} | ✅ 找到了")
        else:
            lines.append(f"{sp:<12} | {'-':<8} | {'-':<12} | ❌ 不存在")

    lines.append("\n【B. 已知 21 种物种，在 杂草实验照片 里的分布】")
    lines.append("-" * 80)
    lines.append(f"{'物种名':<12} | {'照片数':<8} | {'涉及文件夹数':<12}")
    lines.append("-" * 80)
    for sp in sorted(KNOWN_SPECIES):
        if sp in species_hits:
            s = species_hits[sp]
            lines.append(f"{sp:<12} | {s['files']:<8} | {len(s['dirs']):<12}")
        else:
            lines.append(f"{sp:<12} | {'-':<8} | {'-':<12}")

    lines.append("\n【C. 未能识别物种的文件夹（按图片数量降序，前 30 个）】")
    lines.append("-" * 80)
    for key, cnt in sorted(unknown_dirs.items(), key=lambda x: -x[1])[:30]:
        lines.append(f"{cnt:>6} 张 | {key}")
    lines.append(f"\n未识别文件夹总数：{len(unknown_dirs)}")

    summary_text = "\n".join(lines)
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)
    print(f"\n汇总已保存：{OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()