#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_manifest.py —— 按 PestMoth11 论文规范生成图片清单与 8:1:1 划分

论文规范（Wang et al., 2026, PestMoth11）:
  · 生态照片命名: Eco_<SpeciesName>_<iNaturalistPhotoID>.jpg
  · 清单文件:     Dataset_split_manifest.csv
    列: 图片文件名, 物种名, 图像域, iNaturalist 照片ID, 观测时间,
        纬度, 经度, 地点, 贡献者, 划分归属
  · 划分策略:    按 0.5°×0.5° 地理网格分组后 8:1:1 分层划分（防地理泄漏）

用法:
  python3 build_manifest.py --root <图片根目录> --stats        # 只体检，不写文件
  python3 build_manifest.py --root <图片根目录>                # 生成清单（不改名）
  python3 build_manifest.py --root <图片根目录> --rename       # 先改名再生成清单
  python3 build_manifest.py --root <图片根目录> --rename --delete-orphans

⚠ --rename 会改动文件名；--delete-orphans 会删除对不上观测记录的图片（默认只报告）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import INAT_RAW  # noqa: E402

import argparse
import csv
import glob
import math
import os
import random
import re
import sys
from collections import defaultdict, Counter

MANIFEST_COLS = [
    # ---- 论文 Dataset_split_manifest.csv 的十列，顺序一致 ----
    "image_filename", "species_name", "image_domain", "inat_photo_id",
    "observation_date", "latitude", "longitude", "locality",
    "contributor", "split",
    # ---- 扩展列（分布/物候/溯源分析用） ----
    "chinese_name", "inat_observation_id", "species_common_name",
    "taxon_id", "taxon_rank", "taxon_name_observed",
    "observed_year", "observed_month", "observed_day",
    "time_observed_at", "coordinate_uncertainty", "obscured", "mappable",
    "captive_cultivated", "country", "state_province", "county", "place_ids",
    "grid_cell", "license", "quality_grade", "contributor_name",
    "photo_url", "observation_url", "image_path",
]

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def slug(text):
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", text).strip("_")


def photo_id_of(fname):
    """从文件名取照片 ID：扩展名前最后一个连续数字段。
    兼容 411006631_756002776.jpg 与 Eco_Amaranthus_palmeri_756002776.jpg"""
    base = os.path.splitext(os.path.basename(fname))[0]
    nums = re.findall(r"\d+", base)
    return nums[-1] if nums else None


def load_targets(data_file):
    """data.txt -> {中文名: 目标学名}"""
    m = {}
    if not data_file or not os.path.exists(data_file):
        return m
    with open(data_file, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            t = line.split()
            idx = None
            for i, x in enumerate(t):
                if x[:1].isupper() and x[1:2].islower():
                    idx = i
                    break
            if idx:
                m[" ".join(t[:idx])] = " ".join(t[idx:])
    return m


def load_csvs(meta_dir):
    """读全部物种 CSV，建立 photo_id -> (CSV名, 行) 索引。"""
    index = {}
    seen = {}
    files = sorted(glob.glob(os.path.join(meta_dir, "*.csv")))
    for f in files:
        stem = os.path.basename(f)[:-4]
        rows = []
        with open(f, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                rows.append(r)
                for p in (r.get("photo_ids") or "").split("|"):
                    p = p.strip()
                    if p:
                        index[p] = (stem, r)
                if not (r.get("photo_ids") or "").strip():
                    for fn in (r.get("image_files") or "").split("|"):
                        p = photo_id_of(fn)
                        if p:
                            index[p] = (stem, r)
        seen[stem] = rows
    return index, seen, files


def majority_species(rows):
    """CSV 内出现最多的 species 级学名，用作该物种目录的目标名。"""
    c = Counter((r.get("scientific_name") or "").strip()
                for r in rows if (r.get("taxon_rank") or "") == "species")
    c.pop("", None)
    return c.most_common(1)[0][0] if c else ""


def grid_cell(lat, lon, size=0.5):
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return "NA"
    if la != la or lo != lo:
        return "NA"
    return "%.1f_%.1f" % (math.floor(la / size) * size, math.floor(lo / size) * size)


def assign_split(rows, ratio=(0.8, 0.1, 0.1), seed=42):
    """按 (物种, 0.5°网格) 分组做 8:1:1 分层划分，同组不跨子集，防地理泄漏。"""
    rnd = random.Random(seed)
    by_species = defaultdict(list)
    for r in rows:
        by_species[r["species_name"]].append(r)

    for sp, rs in by_species.items():
        total = len(rs)
        # 样本过少的物种无法做 8:1:1，整体归 train，避免出现空的训练集
        if total < 10:
            for r in rs:
                r["split"] = "train"
            continue
        groups = defaultdict(list)
        for r in rs:
            groups[r["grid_cell"]].append(r)
        keys = list(groups.keys())
        rnd.shuffle(keys)
        keys.sort(key=lambda k: -len(groups[k]))   # 大组优先

        target = {"train": total * ratio[0], "val": total * ratio[1], "test": total * ratio[2]}
        got = {"train": 0, "val": 0, "test": 0}
        for k in keys:
            cand = max(got, key=lambda s: target[s] - got[s])
            # train 已够 90% 就不再往里塞（前提是 train 不是空的）
            if cand == "train" and got["train"] > 0 and got["train"] + len(groups[k]) > total * 0.9:
                cand = max(("val", "test"), key=lambda s: target[s] - got[s])
            for r in groups[k]:
                r["split"] = cand
            got[cand] += len(groups[k])
        # 兜底：val/test 为空时从 train 挪一个最小的组（保证 train 仍 ≥60%）
        for s in ("val", "test"):
            if got[s] == 0:
                donors = [k for k in keys
                          if groups[k] and groups[k][0]["split"] == "train"
                          and got["train"] - len(groups[k]) >= total * 0.6]
                if donors:
                    k = min(donors, key=lambda x: len(groups[x]))
                    for r in groups[k]:
                        r["split"] = s
                    got[s] += len(groups[k])
                    got["train"] -= len(groups[k])
    return rows


def name_match(observed, target):
    """观测学名是否属于目标物种（含其变种/亚种）。"""
    o = (observed or "").strip().lower()
    t = (target or "").strip().lower()
    if not o or not t:
        return True
    return o == t or o.startswith(t + " ") or t.startswith(o + " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=INAT_RAW,
                    help="图片根目录（下含各物种子目录与 _meta）")
    ap.add_argument("--meta-dir", default=None, help="CSV 目录，默认 <root>/_meta/metadata")
    ap.add_argument("--data", default="./data.txt", help="物种清单，用于确定目标学名")
    ap.add_argument("--out", default=None,
                    help="输出清单路径，默认 <root>/_meta/Dataset_split_manifest.csv")
    ap.add_argument("--rename", action="store_true",
                    help="把图片改名成 Eco_<物种>_<照片ID>.jpg（按论文规范）")
    ap.add_argument("--delete-orphans", action="store_true",
                    help="删除对不上任何观测记录的图片（默认只在报告里列出）")
    ap.add_argument("--keep-foreign", action="store_true",
                    help="保留学名与目标物种不符的观测（默认剔除并计数）")
    ap.add_argument("--ratio", default="0.8,0.1,0.1", help="train,val,test 比例")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stats", action="store_true", help="只体检，不写清单")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    meta_dir = args.meta_dir or os.path.join(root, "_meta", "metadata")
    out_path = args.out or os.path.join(root, "_meta", "Dataset_split_manifest.csv")
    ratio = tuple(float(x) for x in args.ratio.split(","))

    if not os.path.isdir(meta_dir):
        sys.exit("找不到 CSV 目录: %s" % meta_dir)

    targets = load_targets(args.data)
    if targets:
        print("[0/5] 物种清单 %d 条: %s" % (len(targets), args.data))

    print("[1/5] 读取物种 CSV: %s" % meta_dir)
    index, csv_rows, csv_files = load_csvs(meta_dir)
    print("      %d 个物种 CSV，%d 条观测，%d 个照片 ID"
          % (len(csv_files), sum(len(v) for v in csv_rows.values()), len(index)))

    print("[2/5] 扫描磁盘图片 + 确定目标物种")
    dirs = [d for d in sorted(glob.glob(os.path.join(root, "*")))
            if os.path.isdir(d) and os.path.basename(d) != "_meta"]
    # 目录 -> (中文名, 目标学名)
    dir_meta = {}
    for d in dirs:
        base = os.path.basename(d)
        cn = base.split("_")[0] if "_" in base else base
        tgt = targets.get(cn)
        if not tgt:
            # 退路：用该目录对应 CSV 中出现最多的物种级学名
            stem = next((s for s in csv_rows if s.startswith(cn + "_")), None)
            tgt = majority_species(csv_rows.get(stem, [])) if stem else ""
        dir_meta[d] = (cn, tgt or base.split("_", 1)[-1].replace("_", " "))

    files = []
    for d in dirs:
        for fn in os.listdir(d):
            if os.path.splitext(fn)[1].lower() in IMG_EXT:
                files.append((d, fn))
    print("      %d 个物种目录，%d 张图片" % (len(dirs), len(files)))

    print("[3/5] 图片与观测记录配对")
    manifest, orphans, foreign = [], [], []
    for d, fn in files:
        pid = photo_id_of(fn)
        hit = index.get(pid) if pid else None
        if not hit:
            orphans.append((d, fn))
            continue
        stem, r = hit
        cn, tgt = dir_meta[d]
        if not args.keep_foreign and not name_match(r.get("scientific_name"), tgt):
            foreign.append((d, fn, r.get("scientific_name"), tgt))
            continue
        manifest.append({"__dir": d, "__file": fn, "__cn": cn, "__sp": tgt, "__row": r})
    print("      配对成功 %d 张，孤儿 %d 张，学名不符 %d 张"
          % (len(manifest), len(orphans), len(foreign)))
    if orphans:
        print("      孤儿样例:", [o[1] for o in orphans[:4]])
    if foreign:
        print("      学名不符样例:", ["%s!=%s" % (f[2], f[3]) for f in foreign[:4]])

    if args.rename:
        print("[4/5] 按论文规范改名 -> Eco_<物种>_<照片ID>.jpg")
        renamed = 0
        for m in manifest:
            ext = os.path.splitext(m["__file"])[1].lower()
            new = "Eco_%s_%s%s" % (slug(m["__sp"]), photo_id_of(m["__file"]), ext)
            src = os.path.join(m["__dir"], m["__file"])
            dst = os.path.join(m["__dir"], new)
            if m["__file"] != new and not os.path.exists(dst):
                try:
                    os.rename(src, dst)
                    renamed += 1
                    m["__file"] = new
                except OSError as e:
                    print("      改名失败 %s: %s" % (m["__file"], e))
            elif m["__file"] != new:
                m["__file"] = new
        print("      已改名 %d 张" % renamed)
    else:
        print("[4/5] 跳过改名（加 --rename 启用）")

    if args.delete_orphans and orphans:
        n = 0
        for d, fn in orphans:
            try:
                os.remove(os.path.join(d, fn))
                n += 1
            except OSError:
                pass
        print("      已删除孤儿图片 %d 张" % n)
        orphans = []

    print("[5/5] 生成清单与 8:1:1 地理分组划分")
    rows = []
    for m in manifest:
        r = m["__row"]
        pid = photo_id_of(m["__file"])
        # 精确取该照片自己的 URL
        url = ""
        fs = (r.get("image_files") or "").split("|")
        us = (r.get("image_urls") or "").split("|")
        for i, f in enumerate(fs):
            if photo_id_of(f) == pid and i < len(us):
                url = us[i]
                break
        rows.append({
            "image_filename": m["__file"],
            "species_name": m["__sp"],
            "image_domain": "ecological",
            "inat_photo_id": pid,
            "observation_date": r.get("observed_on") or "",
            "latitude": r.get("latitude") or "",
            "longitude": r.get("longitude") or "",
            "locality": (r.get("place_guess") or "").replace("\n", " ").strip(),
            "contributor": r.get("user_login") or "",
            "split": "",
            "chinese_name": m["__cn"],
            "inat_observation_id": r.get("id") or "",
            "species_common_name": r.get("common_name") or "",
            "taxon_id": r.get("taxon_id") or "",
            "taxon_rank": r.get("taxon_rank") or "",
            "taxon_name_observed": r.get("scientific_name") or "",
            "observed_year": r.get("observed_year") or "",
            "observed_month": r.get("observed_month") or "",
            "observed_day": r.get("observed_day") or "",
            "time_observed_at": r.get("time_observed_at") or "",
            "coordinate_uncertainty": r.get("positional_accuracy") or "",
            "obscured": r.get("obscured") or "",
            "mappable": r.get("mappable") or "",
            "captive_cultivated": r.get("captive_cultivated") or "",
            "country": r.get("country") or "",
            "state_province": r.get("state_province") or "",
            "county": r.get("county") or "",
            "place_ids": r.get("place_ids") or "",
            "grid_cell": grid_cell(r.get("latitude"), r.get("longitude")),
            "license": r.get("license_code") or "",
            "quality_grade": r.get("quality_grade") or "",
            "contributor_name": r.get("user_name") or "",
            "photo_url": url,
            "observation_url": r.get("url") or "",
            "image_path": os.path.join(os.path.basename(m["__dir"]), m["__file"]),
        })

    rows = assign_split(rows, ratio=ratio, seed=args.seed)

    # ---- 统计 ----
    per_sp = defaultdict(lambda: {"total": 0, "train": 0, "val": 0, "test": 0,
                                  "obs": set(), "grids": set(), "cn": ""})
    for r in rows:
        s = per_sp[r["species_name"]]
        s["total"] += 1
        s[r["split"]] += 1
        s["obs"].add(r["inat_observation_id"])
        s["grids"].add(r["grid_cell"])
        s["cn"] = r["chinese_name"]

    print()
    print("%-8s %-32s %7s %7s %5s %5s %6s %7s"
          % ("中文名", "物种", "图片", "train", "val", "test", "网格", "观测"))
    print("-" * 92)
    for sp in sorted(per_sp, key=lambda x: -per_sp[x]["total"]):
        s = per_sp[sp]
        print("%-8s %-32s %7d %7d %5d %5d %6d %7d"
              % (s["cn"][:8], sp[:32], s["total"], s["train"], s["val"], s["test"],
                 len(s["grids"]), len(s["obs"])))
    print("-" * 92)
    tot = len(rows)
    print("%-8s %-32s %7d %7d %5d %5d"
          % ("合计", "%d 物种" % len(per_sp), tot,
             sum(1 for r in rows if r["split"] == "train"),
             sum(1 for r in rows if r["split"] == "val"),
             sum(1 for r in rows if r["split"] == "test")))

    if args.stats:
        print("\n(体检模式，未写文件)")
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("\n清单已写出: %s (%d 行)" % (out_path, len(rows)))

    sum_path = os.path.join(os.path.dirname(out_path), "manifest_summary.csv")
    with open(sum_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["chinese_name", "species_name", "images", "train", "val", "test",
                    "observations", "grid_cells", "countries"])
        for sp in sorted(per_sp, key=lambda x: -per_sp[x]["total"]):
            s = per_sp[sp]
            ctry = sorted({r["country"] for r in rows
                           if r["species_name"] == sp and r["country"]})
            w.writerow([s["cn"], sp, s["total"], s["train"], s["val"], s["test"],
                        len(s["obs"]), len(s["grids"]), ";".join(ctry)])
    print("汇总已写出: %s" % sum_path)

    if orphans:
        orp = os.path.join(os.path.dirname(out_path), "orphan_images.txt")
        with open(orp, "w", encoding="utf-8") as fh:
            for d, fn in orphans:
                fh.write(os.path.join(d, fn) + "\n")
        print("孤儿清单: %s (%d 个，加 --delete-orphans 清理)" % (orp, len(orphans)))
    if foreign:
        fp = os.path.join(os.path.dirname(out_path), "foreign_taxon_images.txt")
        with open(fp, "w", encoding="utf-8") as fh:
            for d, fn, obs, tgt in foreign:
                fh.write("%s\t观测=%s\t目标=%s\n" % (os.path.join(d, fn), obs, tgt))
        print("学名不符清单: %s (%d 个)" % (fp, len(foreign)))


if __name__ == "__main__":
    main()
