import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CURATED_RAW, CURATED_EXTRA, SCAN  # noqa: E402

import csv
import hashlib
from collections import defaultdict

# ============ 配置区 ============
SOURCES = [
    CURATED_RAW,
    CURATED_EXTRA,
]
SPECIES_CSV = os.path.join(SCAN, "species_master.csv")
OUTPUT_DIR = SCAN
OUTPUT_UNIQUE = os.path.join(OUTPUT_DIR, "step4_unique_inventory.csv")
OUTPUT_DUP = os.path.join(OUTPUT_DIR, "step4_duplicates.csv")
OUTPUT_SUMMARY = os.path.join(OUTPUT_DIR, "step4_summary.txt")

# 阶段映射（包括可能被截断的目录名）
STAGE_MAP = {
    "萌芽期": "01", "第一阶段": "01",
    "第二阶段": "02", "第三阶段": "03",
    "第四阶段": "04", "第五阶段": "05",
}


def file_hash(path, chunk=1 << 20):
    """按 1MB 分块读取文件，计算 MD5"""
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def load_species(path):
    """加载物种主表，返回物种列表和 别名→编码 映射"""
    species = []
    alias_map = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["species_code"]
            cn = row["chinese_name"]
            aliases = row["aliases"].split(";") if row["aliases"] else []
            species.append({
                "code": code, "cn": cn,
                "latin": row["latin_name"], "source": row["source_dir"]
            })
            alias_map[cn] = code
            for a in aliases:
                if a:
                    alias_map[a] = code
    return species, alias_map


def find_species(parts, alias_map):
    """按名称长度降序匹配物种名，支持 '南瓜（北京延庆）' 这类变体"""
    sorted_names = sorted(alias_map.keys(), key=lambda x: -len(x))
    for part in parts:
        for name in sorted_names:
            if part == name or part.startswith(name + "（") or part.startswith(name + "("):
                return alias_map[name], name
    return None, None


def find_stage(parts):
    """解析分期码，目录名可能被截断如 '第四阶段（新' """
    for part in parts:
        for key, val in STAGE_MAP.items():
            if part.startswith(key):
                return val
    return None


def find_individual(parts):
    """解析个体编号，如 '14#' → '014'"""
    for part in parts:
        p = part.strip()
        if p.endswith("#") and p[:-1].isdigit():
            return p[:-1].zfill(3)
    return None


def main():
    # 加载物种主表
    print("加载物种主表...")
    species_list, alias_map = load_species(SPECIES_CSV)
    print(f"  {len(species_list)} 个物种，{len(alias_map)} 个名称/别名。\n")

    # 阶段一：遍历两个源目录
    print("阶段一：遍历源目录...")
    all_records = []
    for src in SOURCES:
        src_name = os.path.basename(src)
        print(f"  扫描: {src_name}")
        count = 0
        for dirpath, _, filenames in os.walk(src):
            parts = dirpath.split(os.sep)
            species_code, species_name = find_species(parts, alias_map)
            if not species_code:
                continue
            stage_code = find_stage(parts) or "01"
            ind_code = find_individual(parts) or "001"

            for fn in filenames:
                if not fn.lower().endswith((".jpg", ".jpeg")):
                    continue
                fpath = os.path.join(dirpath, fn)
                try:
                    size = os.path.getsize(fpath)
                except OSError:
                    continue
                # 优先级：重新整理=0（首选），杂草实验=1
                priority = 0 if "重新整理" in src else 1
                all_records.append({
                    "path": fpath,
                    "filename": fn,
                    "species_code": species_code,
                    "species_name": species_name,
                    "stage_code": stage_code,
                    "ind_code": ind_code,
                    "size": size,
                    "source": src_name,
                    "priority": priority,
                })
                count += 1
        print(f"    发现 {count} 张 JPG")
    print(f"  总计：{len(all_records)} 张\n")

    # 阶段二：按大小分组
    print("阶段二：按文件大小分组...")
    size_groups = defaultdict(list)
    for r in all_records:
        size_groups[r["size"]].append(r)
    multi_size_groups = {s: v for s, v in size_groups.items() if len(v) > 1}
    total_to_hash = sum(len(v) for v in multi_size_groups.values())
    print(f"  {len(size_groups)} 个不同大小")
    print(f"  需要计算 MD5 的文件数：{total_to_hash}")
    print(f"  唯一大小直接保留的文件数：{sum(len(v) for v in size_groups.values() if len(v) == 1)}\n")

    # 阶段三：计算 MD5 去重
    print("阶段三：计算 MD5 去重（只对同大小文件）...")
    hash_to_record = {}
    duplicates = []
    processed = 0

    # 唯一大小直接保留
    for size, records in size_groups.items():
        if len(records) == 1:
            r = records[0]
            h = file_hash(r["path"])
            if h:
                r["hash"] = h
                hash_to_record[h] = r

    # 同大小计算 MD5
    for size, records in multi_size_groups.items():
        # 按优先级排序（重新整理优先）
        records_sorted = sorted(records, key=lambda x: x["priority"])
        for r in records_sorted:
            h = file_hash(r["path"])
            processed += 1
            if processed % 500 == 0:
                print(f"    已处理 {processed}/{total_to_hash}...", flush=True)
            if h is None:
                continue
            if h in hash_to_record:
                r["hash"] = h
                r["dup_of"] = hash_to_record[h]["path"]
                duplicates.append(r)
            else:
                r["hash"] = h
                hash_to_record[h] = r

    print(f"\n  去重完成：")
    print(f"    唯一图片：{len(hash_to_record)}")
    print(f"    重复图片：{len(duplicates)}\n")

    # 阶段四：写输出
    print("阶段四：写输出文件...")

    # 唯一图片清单
    with open(OUTPUT_UNIQUE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "path", "filename", "species_code", "species_name",
            "stage_code", "ind_code", "size", "hash", "source"
        ])
        writer.writeheader()
        for r in sorted(hash_to_record.values(),
                        key=lambda x: (x["species_code"], x["stage_code"], x["ind_code"], x["filename"])):
            writer.writerow({
                "path": r["path"], "filename": r["filename"],
                "species_code": r["species_code"], "species_name": r["species_name"],
                "stage_code": r["stage_code"], "ind_code": r["ind_code"],
                "size": r["size"], "hash": r["hash"], "source": r["source"],
            })
    print(f"  唯一图片清单: {OUTPUT_UNIQUE}")

    # 重复图片清单
    with open(OUTPUT_DUP, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "path", "filename", "species_code", "stage_code",
            "ind_code", "size", "hash", "dup_of"
        ])
        writer.writeheader()
        for r in duplicates:
            writer.writerow({
                "path": r["path"], "filename": r["filename"],
                "species_code": r["species_code"], "stage_code": r["stage_code"],
                "ind_code": r["ind_code"], "size": r["size"],
                "hash": r["hash"], "dup_of": r.get("dup_of", ""),
            })
    print(f"  重复图片清单: {OUTPUT_DUP}")

    # 汇总
    stats = defaultdict(lambda: {"unique": 0, "dup": 0, "individuals": set(), "stages": set()})
    for r in hash_to_record.values():
        s = stats[r["species_code"]]
        s["unique"] += 1
        s["individuals"].add((r["stage_code"], r["ind_code"]))
        s["stages"].add(r["stage_code"])
    for r in duplicates:
        stats[r["species_code"]]["dup"] += 1

    code_to_name = {sp["code"]: sp["cn"] for sp in species_list}

    lines = []
    lines.append("=" * 90)
    lines.append("第四步：提取与去重汇总")
    lines.append("=" * 90)
    lines.append(f"{'编码':<6} | {'物种名':<12} | {'唯一个体数':<10} | {'唯一照片':<8} | {'重复照片':<8} | {'分期数':<6}")
    lines.append("-" * 90)
    total_unique = 0
    total_dup = 0
    total_inds = 0
    for code in sorted(stats.keys()):
        s = stats[code]
        lines.append(f"{code:<6} | {code_to_name.get(code, '?'):<12} | {len(s['individuals']):<10} | {s['unique']:<8} | {s['dup']:<8} | {len(s['stages']):<6}")
        total_unique += s["unique"]
        total_dup += s["dup"]
        total_inds += len(s["individuals"])
    lines.append("-" * 90)
    lines.append(f"{'总计':<6} | {'':<12} | {total_inds:<10} | {total_unique:<8} | {total_dup:<8} |")
    lines.append("=" * 90)

    summary_text = "\n".join(lines)
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print("\n" + summary_text)
    print(f"\n汇总: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()