#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
enrich_places.py —— 把 iNaturalist 的 place_ids 解析成国家 / 省 / 县，回填进分物种 CSV。

背景
----
iNaturalist 的观测只给出一串数字 place_ids（例如 1|40|1861|9853...）。实测其
顺序稳定按行政层级从大到小排列：

    place_ids[0] -> 国家   (admin_level = 0)
    place_ids[1] -> 省/州  (admin_level = 10)
    place_ids[2] -> 县/区  (admin_level = 20)

places 接口不支持批量查询，只能 /v1/places/{id} 一个个查，受 60 请求/分钟限流，
所以本脚本会：
  1) 统计每个 place_id 被多少条观测引用
  2) 按引用量从高到低解析（覆盖率优先，先保证大多数观测有值）
  3) 把结果写入 places_cache.json，之后重跑直接复用，不用再查

用法
----
    python3 enrich_places.py --stats                          # 先看要解析多少个
    python3 enrich_places.py --meta-dir ./_meta/metadata      # 解析国家 + 省（推荐）
    python3 enrich_places.py --meta-dir ./_meta/metadata --level county   # 再加县（慢）
    python3 enrich_places.py --meta-dir ./_meta/metadata --max 2000       # 限制请求数

解析完成后会直接改写原 CSV（原地回填 country / state_province / county 三列）。
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

API = "https://api.inaturalist.org/v1"
UA = "inat-enrich/1.0 (research use)"

# 不同 --level 需要解析 place_ids 的前几个
DEPTH = {"country": 1, "state": 2, "county": 4}


def log(msg):
    sys.stdout.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stdout.flush()


def http_json(url, retries=5):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                return None
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or 60)
                log("被限流(429)，等待 %ds" % wait)
                time.sleep(wait)
                continue
            time.sleep(2 ** attempt)
        except Exception as e:
            last = e
            time.sleep(2 ** attempt)
    log("[警告] 请求失败: %s (%s)" % (url, last))
    return None


def load_cache(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cache(path, cache):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=0)
    os.replace(tmp, path)


def classify(ids, cache):
    """按 admin_level 归类；level 缺失时按位置兜底。"""
    country = state = county = ""
    fallback = []
    for pid in ids:
        info = cache.get(str(pid))
        if not info:
            continue
        lv, nm = info.get("level"), (info.get("name") or "")
        fallback.append((lv, nm))
        if lv == 0 and not country:
            country = nm
        elif lv == 10 and not state:
            state = nm
        elif lv == 20 and not county:
            county = nm
    # 兜底：按 place_ids 的层级顺序补位（level 常为 None 的地区）
    if not country and len(fallback) >= 1:
        country = fallback[0][1]
    if not state and len(fallback) >= 2:
        state = fallback[1][1]
    if not county and len(fallback) >= 3:
        county = fallback[2][1]
    return country, state, county


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", default="./_meta/metadata", help="分物种 CSV 所在目录")
    ap.add_argument("--cache", default="", help="place 缓存文件，默认 <meta-dir>/places_cache.json")
    ap.add_argument("--level", choices=["country", "state", "county"], default="state",
                    help="解析到哪一级：country 最快，state 推荐，county 最慢")
    ap.add_argument("--max", type=int, default=0, help="本次最多解析多少个 place，0=不限制")
    ap.add_argument("--interval", type=float, default=1.1, help="请求间隔秒数（限流 60/分钟）")
    ap.add_argument("--stats", action="store_true", help="只统计，不请求")
    args = ap.parse_args()

    csv_files = sorted(glob.glob(os.path.join(args.meta_dir, "*.csv")))
    if not csv_files:
        log("没找到 CSV：%s" % args.meta_dir)
        return 1

    depth = DEPTH[args.level]

    # ---------- 1. 统计每个 place_id 的引用量 ----------
    log("扫描 %d 个 CSV ..." % len(csv_files))
    need = Counter()
    total_rows = 0
    for f in csv_files:
        with open(f, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                total_rows += 1
                ids = [x for x in (r.get("place_ids") or "").split("|") if x][:depth]
                for pid in ids:
                    need[pid] += 1

    cache_path = args.cache or os.path.join(args.meta_dir, "places_cache.json")
    cache = load_cache(cache_path)
    todo = [p for p in need if p not in cache]
    todo.sort(key=lambda p: -need[p])

    log("观测 %d 条，涉及 %d 个 place_id（前 %d 位），已缓存 %d，待解析 %d"
        % (total_rows, len(need), depth, len(cache), len(todo)))

    if args.stats:
        cum = 0
        marks = [0.5, 0.8, 0.9, 0.95, 0.99, 1.0]
        idx = 0
        print("\n  解析进度 -> 覆盖率")
        for i, pid in enumerate(todo, 1):
            cum += need[pid]
            while idx < len(marks) and cum / total_rows >= marks[idx]:
                print("    前 %6d 个 place  ->  覆盖 %.0f%% 观测" % (i, marks[idx] * 100))
                idx += 1
        print("\n  按 %.1fs/请求估算：解析全部约 %.0f 分钟"
              % (args.interval, len(todo) * args.interval / 60))
        return 0

    if not todo:
        log("全部已缓存，直接回填")
    if args.max:
        todo = todo[:args.max]

    # ---------- 2. 逐个解析 ----------
    t0 = time.time()
    ok = fail = 0
    for i, pid in enumerate(todo, 1):
        d = http_json("%s/places/%s" % (API, pid))
        time.sleep(args.interval)
        if d and d.get("results"):
            p = d["results"][0]
            cache[str(pid)] = {"level": p.get("admin_level"), "name": p.get("name")}
            ok += 1
        else:
            cache[str(pid)] = {"level": None, "name": ""}
            fail += 1
        if i % 100 == 0:
            save_cache(cache_path, cache)
            rate = i / max(time.time() - t0, 1) * 60
            eta = (len(todo) - i) / max(i / max(time.time() - t0, 1), 0.01) / 60
            log("  已解析 %d/%d  (%.0f 个/分钟，剩余约 %.0f 分钟)"
                % (i, len(todo), rate, eta))
    save_cache(cache_path, cache)
    log("解析完成：成功 %d，失败 %d，缓存共 %d 条" % (ok, fail, len(cache)))

    # ---------- 3. 回填 CSV ----------
    log("回填 CSV ...")
    filled = Counter()
    for f in csv_files:
        with open(f, encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames
            rows = list(reader)
        for r in rows:
            ids = [x for x in (r.get("place_ids") or "").split("|") if x][:depth]
            c, s, cty = classify(ids, cache)
            r["country"], r["state_province"], r["county"] = c, s, cty
            if c:
                filled["country"] += 1
            if s:
                filled["state"] += 1
            if cty:
                filled["county"] += 1
        tmp = f + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, f)

    n = sum(len(list(csv.DictReader(open(f, encoding="utf-8-sig")))) for f in csv_files)
    log("回填完成：国家 %.1f%%，省 %.1f%%，县 %.1f%%"
        % (filled["country"] * 100.0 / max(n, 1),
           filled["state"] * 100.0 / max(n, 1),
           filled["county"] * 100.0 / max(n, 1)))
    log("用 pandas 可直接做分布统计：pd.read_csv(...).groupby('country').size()")
    return 0


if __name__ == "__main__":
    sys.exit(main())
