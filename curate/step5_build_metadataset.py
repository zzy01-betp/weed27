import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CURATED_RAW, CURATED_EXTRA, CURATED, SCAN  # noqa: E402

import csv
import shutil
import hashlib
from collections import defaultdict

# ============ 配置区 ============
MAIN_DIR = CURATED_RAW
SUPPLEMENT_DIR = CURATED_EXTRA
META_DIR = CURATED

SPECIES_CSV = os.path.join(SCAN, "species_master.csv")
OUTPUT_DIR = SCAN
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "step5_metadataset_index.csv")
OUTPUT_SUMMARY = os.path.join(OUTPUT_DIR, "step5_metadataset_summary.txt")

# 只从补充目录里取的物种（曼陀罗、洋金花、6个表格外新物种）
SUPPLEMENT_ONLY = {"316", "317", "501", "502", "503", "504", "505", "506"}

STAGE_MAP = {
    "萌芽期": "01", "第一阶段": "01",
    "第二阶段": "02", "第三阶段": "03",
    "第四阶段": "04", "第五阶段": "05",
}
MODALITY = "11"  # 相机-个体形态照片


def file_hash(path, chunk=1 << 20):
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
    species = []
    alias_map = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["species_code"]
            cn = row["chinese_name"]
            aliases = row["aliases"].split(";") if row["aliases"] else []
            species.append({"code": code, "cn": cn, "latin": row["latin_name"]})
            alias_map[cn] = code
            for a in aliases:
                if a:
                    alias_map[a] = code
    return species, alias_map


def find_species(parts, alias_map):
    sorted_names = sorted(alias_map.keys(), key=lambda x: -len(x))
    for part in parts:
        for name in sorted_names:
            if part == name or part.startswith(name + "（") or part.startswith(name + "("):
                return alias_map[name], name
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


def scan_dir(root, alias_map, species_filter=None, source_tag="main"):
    records = []
    for dirpath, _, filenames in os.walk(root):
        parts = dirpath.split(os.sep)
        code, name = find_species(parts, alias_map)
        if not code:
            continue
        if species_filter is not None and code not in species_filter:
            continue
        stage = find_stage(parts) or "01"
        ind = find_individual(parts) or "001"
        for fn in filenames:
            if not fn.lower().endswith((".jpg", ".jpeg")):
                continue
            fp = os.path.join(dirpath, fn)
            try:
                size = os.path.getsize(fp)
            except OSError:
                continue
            records.append({
                "path": fp, "filename": fn,
                "species_code": code, "species_name": name,
                "stage_code": stage, "ind_code": ind,
                "size": size, "source": source_tag,
            })
    return records


def dedup(records):
    """按 MD5 去重，保留第一个遇到的"""
    size_groups = defaultdict(list)
    for r in records:
        size_groups[r["size"]].append(r)
    unique = {}
    for size, group in size_groups.items():
        for r in group:
            h = file_hash(r["path"])
            if h is None:
                continue
            if h not in unique:
                r["hash"] = h
                unique[h] = r
    return list(unique.values())


def main():
    print("加载物种主表...")
    species, alias_map = load_species(SPECIES_CSV)
    code_to_name = {sp["code"]: sp["cn"] for sp in species}
    print(f"  {len(species)} 个物种\n")

    # ---------- 扫描主目录 ----------
    print(f"阶段一：扫描主目录 {os.path.basename(MAIN_DIR)}")
    main_filter = set(sp["code"] for sp in species) - SUPPLEMENT_ONLY
    main_records = scan_dir(MAIN_DIR, alias_map, species_filter=main_filter, source_tag="main")
    print(f"  找到 {len(main_records)} 张\n")

    # ---------- 扫描补充目录 ----------
    print(f"阶段二：扫描补充目录 {os.path.basename(SUPPLEMENT_DIR)}")
    print(f"  只取 {len(SUPPLEMENT_ONLY)} 个补充物种")
    supp_records = scan_dir(SUPPLEMENT_DIR, alias_map,
                            species_filter=SUPPLEMENT_ONLY, source_tag="supplement")
    print(f"  找到 {len(supp_records)} 张\n")

    # ---------- 去重 ----------
    print("阶段三：主目录 MD5 去重...")
    main_unique = dedup(main_records)
    print(f"  唯一 {len(main_unique)}，重复 {len(main_records) - len(main_unique)}\n")

    print("阶段四：补充目录 MD5 去重...")
    supp_unique = dedup(supp_records)
    print(f"  唯一 {len(supp_unique)}，重复 {len(supp_records) - len(supp_unique)}\n")

    # ---------- 生成元数据集文件夹 ----------
    print(f"阶段五：生成元数据集到 {META_DIR}")
    os.makedirs(META_DIR, exist_ok=True)

    # 按 (物种, 分期, 个体) 分组
    groups = defaultdict(list)
    for r in main_unique + supp_unique:
        key = (r["species_code"], r["stage_code"], r["ind_code"])
        groups[key].append(r)

    index_rows = []
    total_written = 0
    stats = defaultdict(lambda: {"main": 0, "supp": 0, "individuals": set(), "stages": set()})
    seq_overflow = 0

    for (code, stage, ind), records in sorted(groups.items()):
        cn = code_to_name.get(code, "unknown")
        species_dir = os.path.join(META_DIR, f"{code}_{cn}")
        stage_dir = os.path.join(species_dir, stage)
        ind_dir = os.path.join(stage_dir, ind)
        os.makedirs(ind_dir, exist_ok=True)

        # 排序保证可复现
        records.sort(key=lambda x: (x["source"], x["filename"]))
        for seq, r in enumerate(records, start=1):
            if seq > 99:
                seq_overflow += 1
                continue
            new_name = f"022{code}{stage}{ind}{MODALITY}{seq:02d}.JPG"
            dst_path = os.path.join(ind_dir, new_name)

            if not os.path.exists(dst_path):
                try:
                    os.link(r["path"], dst_path)  # 硬链接，不占额外空间
                except OSError:
                    shutil.copy2(r["path"], dst_path)

            index_rows.append({
                "new_path": dst_path,
                "new_name": new_name,
                "original_path": r["path"],
                "species_code": code,
                "species_name": cn,
                "stage_code": stage,
                "ind_code": ind,
                "source": r["source"],
                "size": r["size"],
            })

            s = stats[code]
            if r["source"] == "main":
                s["main"] += 1
            else:
                s["supp"] += 1
            s["individuals"].add((stage, ind))
            s["stages"].add(stage)
            total_written += 1

    print(f"  写入完成：{total_written} 张")
    if seq_overflow > 0:
        print(f"  [警告] {seq_overflow} 张图片因序号超过 99 被跳过")

    # ---------- 写索引 CSV ----------
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "new_path", "new_name", "original_path",
            "species_code", "species_name", "stage_code", "ind_code",
            "source", "size"
        ])
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"\n索引 CSV: {OUTPUT_CSV}")

    # ---------- 汇总 ----------
    lines = []
    lines.append("=" * 100)
    lines.append("元数据集汇总")
    lines.append(f"位置：{META_DIR}")
    lines.append("=" * 100)
    lines.append(f"{'编码':<6} | {'物种名':<12} | {'主目录':<8} | {'补充':<8} | {'合计':<8} | {'个体数':<8} | {'分期数':<6}")
    lines.append("-" * 100)
    total_main = total_supp = total_inds = 0
    for code in sorted(stats.keys()):
        s = stats[code]
        total_main += s["main"]
        total_supp += s["supp"]
        total_inds += len(s["individuals"])
        lines.append(
            f"{code:<6} | {code_to_name.get(code, '?'):<12} | {s['main']:<8} | {s['supp']:<8} | "
            f"{s['main']+s['supp']:<8} | {len(s['individuals']):<8} | {len(s['stages']):<6}"
        )
    lines.append("-" * 100)
    lines.append(
        f"{'总计':<6} | {'':<12} | {total_main:<8} | {total_supp:<8} | "
        f"{total_main+total_supp:<8} | {total_inds:<8} |"
    )
    lines.append("=" * 100)
    summary = "\n".join(lines)
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary)
    print(f"\n汇总: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()