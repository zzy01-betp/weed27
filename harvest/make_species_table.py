import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import INAT_RAW  # noqa: E402

# -*- coding: utf-8 -*-
import csv, os, sys, collections

ROOT = INAT_RAW
MAN  = os.path.join(ROOT, "_meta", "Dataset_split_manifest.csv")
SPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.txt")
OUT  = os.path.join(ROOT, "_meta", "species_image_table.csv")
LIMIT = 2000

# 目标物种(保持 data.txt 顺序)
targets = []
for line in open(SPEC, encoding="utf-8"):
    line = line.strip()
    if not line: continue
    parts = line.split(None, 1)
    targets.append((parts[0], parts[1].strip()))

# 目录 -> 中文名
dirs = {}
for d in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, d)
    if not os.path.isdir(p) or d == "_meta": continue
    dirs[d] = d.split("_")[0]
cn2dir = collections.defaultdict(list)
for d, cn in dirs.items():
    cn2dir[cn].append(d)

# 每物种统计
agg = collections.defaultdict(lambda: {
    "n": 0, "split": collections.Counter(), "obs": set(), "grid": set(),
    "countries": set(), "lat": [], "lon": [], "dates": [], "obscured": 0,
    "noc": 0, "sci": "", "ext": collections.Counter()
})
rows = csv.DictReader(open(MAN, newline="", encoding="utf-8-sig"))
for r in rows:
    cn = r["chinese_name"].strip() or r["species_name"].strip()
    a = agg[cn]
    a["n"] += 1
    a["sci"] = r["species_name"].strip() or a["sci"]
    a["split"][r["split"]] += 1
    if r["inat_observation_id"].strip(): a["obs"].add(r["inat_observation_id"].strip())
    if r["grid_cell"].strip() and r["grid_cell"] != "NA": a["grid"].add(r["grid_cell"])
    if r["country"].strip(): a["countries"].add(r["country"].strip())
    if r["obscured"].strip() == "True": a["obscured"] += 1
    if r["latitude"].strip() and r["longitude"].strip():
        a["lat"].append(float(r["latitude"])); a["lon"].append(float(r["longitude"]))
    else:
        a["noc"] += 1
    if r["observation_date"].strip(): a["dates"].append(r["observation_date"].strip()[:10])
    a["ext"][os.path.splitext(r["image_filename"])[1].lower()] += 1

# 目录体积
def dirsize(p):
    s = 0
    for dp, _, fs in os.walk(p):
        for f in fs:
            try: s += os.path.getsize(os.path.join(dp, f))
            except OSError: pass
    return s

header = ["序号","中文名","学名","图片数","占比%","达成上限","磁盘文件数","磁盘体积MB",
          "观测记录数","平均每观测照片数","train","val","test","0.5°网格数","国家数",
          "经度最小","经度最大","纬度最小","纬度最大","最早观察","最晚观察",
          "坐标模糊张数","无坐标张数","jpg","jpeg","png","状态备注"]

out = []
tot = {"n":0,"sz":0,"ds":0,"obs":0,"tr":0,"va":0,"te":0,"grid":set(),"c":set(),"ob":0,"noc":0,"f":0}
for i, (cn, sci) in enumerate(targets, 1):
    a = agg.get(cn)
    dl = cn2dir.get(cn, [])
    sz = sum(dirsize(os.path.join(ROOT, d)) for d in dl)
    fcnt = sum(len([x for x in os.listdir(os.path.join(ROOT, d)) if x.lower().endswith((".jpg",".jpeg",".png"))]) for d in dl)
    if a and a["n"] > 0:
        note = []
        if a["n"] >= LIMIT: note.append("已达2000张上限")
        elif a["n"] < 300: note.append("该物种研究级照片本就很少")
        else: note.append("不足2000")
        if a["obscured"]: note.append("部分坐标被模糊")
        if a["noc"]: note.append("含无坐标记录")
        row = [i, cn, a["sci"] or sci, a["n"], "%.2f" % (a["n"]*100.0/43435),
               "是" if a["n"] >= LIMIT else "否", fcnt, round(sz/1048576, 1),
               len(a["obs"]), "%.2f" % (a["n"]*1.0/len(a["obs"])) if a["obs"] else "",
               a["split"].get("train",0), a["split"].get("val",0), a["split"].get("test",0),
               len(a["grid"]), len(a["countries"]),
               round(min(a["lon"]),2) if a["lon"] else "", round(max(a["lon"]),2) if a["lon"] else "",
               round(min(a["lat"]),2) if a["lat"] else "", round(max(a["lat"]),2) if a["lat"] else "",
               min(a["dates"]) if a["dates"] else "", max(a["dates"]) if a["dates"] else "",
               a["obscured"], a["noc"],
               a["ext"].get(".jpg",0), a["ext"].get(".jpeg",0), a["ext"].get(".png",0),
               "; ".join(note)]
        tot["n"] += a["n"]; tot["sz"] += sz; tot["f"] += fcnt; tot["obs"] += len(a["obs"])
        tot["tr"] += a["split"].get("train",0); tot["va"] += a["split"].get("val",0); tot["te"] += a["split"].get("test",0)
        tot["grid"] |= a["grid"]; tot["c"] |= a["countries"]; tot["ob"] += a["obscured"]; tot["noc"] += a["noc"]
    else:
        row = [i, cn, sci, 0, 0, "否", 0, 0, 0, "", 0, 0, 0, 0, 0,
               "", "", "", "", "", "", 0, 0, 0, 0, 0, "iNaturalist 上研究级记录为 0，无数据"]
        tot["ds"] += 1
    out.append(row)

out.append(["", "合计", "%d 个物种有数据" % (len(targets)-tot["ds"]), tot["n"], "100.00", "",
            tot["f"], round(tot["sz"]/1048576, 1), tot["obs"],
            "%.2f" % (tot["n"]*1.0/tot["obs"]) if tot["obs"] else "",
            tot["tr"], tot["va"], tot["te"], len(tot["grid"]), len(tot["c"]),
            "", "", "", "", "", "", tot["ob"], tot["noc"], "", "", "", ""])

with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(out)
print("写入:", OUT)
print("物种行:", len(out)-1, "有数据:", len(targets)-tot["ds"], "图片合计:", tot["n"])
