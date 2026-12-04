#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
iNaturalist 研究级（research grade）观测数据 + 图片 批量爬取工具
=================================================================

特点
----
* 只依赖 Python 3.7+ 标准库，无需 pip install，适合 CAU 智算平台等无外网 pip 的环境
* 走 iNaturalist 官方公开 API（api.inaturalist.org/v1），**不需要 Cookie / Token / 登录**
* 严格按 quality_grade=research 过滤，只要研究级别
* 按 taxon_id 精确命中分类单元（自动解析学名，支持变种 var. chieh-qua）
* id_above 游标翻页，突破单页 20,000 条上限，可翻完 8 万+ 条的大物种
* 断点续传：已下载图片自动跳过，中断后用同样命令重跑即可
* 限流：默认每分钟约 55 次 API 请求（iNat 官方上限 60/min）
* 元数据写 CSV，图片按 物种/观测号_照片号.jpg 落盘

用法
----
  # 1) 先估算规模，不下载任何东西
  python3 scrape_inat.py --stats

  # 2) 全量运行
  python3 scrape_inat.py

  # 3) 只跑某几个物种 / 限制前 N 条观测（试跑）
  python3 scrape_inat.py --species 假刺苋 苋 --limit 20

  # 4) 调整画质与并发
  python3 scrape_inat.py --size original --workers 16

常用参数
--------
  --data       名称清单，默认 ./data.txt          （每行：中文名 学名）
  --outdir     输出根目录，默认 ./output
  --size       图片尺寸 square/small/medium/large/original，默认 large(最长边1024)
  --workers    图片下载并发线程数，默认 8
  --rate       API 请求最小间隔秒数，默认 1.1
  --limit      每个物种最多取多少条观测，0=不限
  --max-photos 每条观测最多下载几张照片，0=不限
  --no-images  只要元数据 CSV，不下载图片

输出结构
--------
  output/
    metadata/<中文名>_<学名>.csv     每个物种一个 CSV
    images/<中文名>_<学名>/<观测ID>_<照片ID>.jpg
    summary.csv                      各物种统计汇总
    failed_images.jsonl              下载失败的图片，可重跑补齐
    state.json                       断点续传进度
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.inaturalist.org/v1"
UA = "iNaturalist-research-dataset/1.0 (academic use)"

# 元数据列（对齐 iNat 官方导出字段，便于后续整理）
FIELDS = [
    "id", "url", "observed_on", "time_observed_at", "created_at", "updated_at",
    "user_login", "user_name", "quality_grade", "license_code", "description", "tags",
    "species_guess", "scientific_name", "common_name", "taxon_id", "taxon_rank",
    "iconic_taxon_name", "place_guess", "latitude", "longitude", "positional_accuracy",
    "geoprivacy", "captive_cultivated", "num_identification_agreements",
    "num_identification_disagreements", "identifications_count",
    "photos_count", "image_urls", "image_files",
    # ---- 分布与地理（研究分布格局必备） ----
    "latitude_raw", "longitude_raw", "location_raw",
    "obscured", "taxon_geoprivacy", "public_positional_accuracy", "mappable",
    "place_ids", "country", "state_province", "county",
    # ---- 时间（物候分析必备） ----
    "observed_year", "observed_month", "observed_day",
    "observed_on_string", "observed_time_zone",
    # ---- 分类与生态 ----
    "community_taxon_id", "annotations", "ofvs",
    # ---- 媒体 ----
    "photo_ids", "original_width", "original_height", "uuid",
]

_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        sys.stdout.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
        sys.stdout.flush()


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def http_get(url, timeout=60, retries=6, throttle=None):
    """带退避重试的 GET，返回 bytes。429/5xx/网络异常都会重试。"""
    last = None
    for attempt in range(retries):
        if throttle:
            throttle()
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                raise
            if e.code == 429:
                wait = int(e.headers.get("Retry-After") or 60)
                log("被限流(429)，等待 %ds" % wait)
                time.sleep(wait)
                continue
            if 500 <= e.code < 600:
                time.sleep(min(60, 2 ** attempt) + random.random())
                continue
            raise
        except Exception as e:  # 超时 / 连接重置
            last = e
            time.sleep(min(60, 2 ** attempt) + random.random())
    raise last if last else RuntimeError("GET failed: %s" % url)


class RateLimiter:
    def __init__(self, interval):
        self.interval = interval
        self._t = 0.0
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            now = time.time()
            wait = self.interval - (now - self._t)
            if wait > 0:
                time.sleep(wait)
            self._t = time.time()


# --------------------------------------------------------------------------
# 名称清单解析
# --------------------------------------------------------------------------
def parse_data_file(path):
    """每行 '中文名 学名'；学名可能带 var./subsp. 等种下等级。

    中文名 = 首个以大写拉丁字母开头的 token 之前的全部内容。
    """
    items = []
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            idx = None
            for i, t in enumerate(tokens):
                if re.match(r"^[A-Z][a-z]", t):
                    idx = i
                    break
            if idx is None or idx == 0:
                log("跳过无法解析的行: %r" % line)
                continue
            cn = " ".join(tokens[:idx])
            sci = " ".join(tokens[idx:])
            items.append({"cn": cn, "sci": sci})
    return items


def slug(text):
    return re.sub(r"[\\/:*?\"<>|\s]+", "_", text).strip("_")


# --------------------------------------------------------------------------
# 分类单元解析
# --------------------------------------------------------------------------
_taxon_cache = {}


# rank 优先级：同名时优先取真正的物种/种下单元，绝不能落到 complex（复合群）
# —— iNat 里 "Amaranthus hybridus" 这类名字同时挂在 complex 和 species 上，
#    complex 的观测数远大于 species，按相关性排序会排在前面，一旦选中就会
#    把反枝苋、鲍氏苋等近缘种全部混进来。
_RANK_PRIORITY = {
    "species": 0, "subspecies": 1, "variety": 1, "form": 1, "hybrid": 1,
    "complex": 5, "section": 6, "subsection": 6, "genus": 7, "family": 8,
}


def resolve_taxon(sci_name):
    """按学名查 taxon_id。同名候选按 rank 优先级取，species 永远优先于 complex。"""
    key = re.sub(r"\s+", " ", sci_name.lower().strip())
    if key in _taxon_cache:
        return _taxon_cache[key]
    url = "%s/taxa?q=%s&per_page=30" % (API, urllib.parse.quote(sci_name))
    data = json.loads(http_get(url).decode("utf-8"))
    results = data.get("results", [])

    cands = [t for t in results
             if re.sub(r"\s+", " ", t.get("name", "").lower().strip()) == key]
    if cands:
        cands.sort(key=lambda t: (_RANK_PRIORITY.get(t.get("rank"), 9),
                                  -(t.get("observations_count") or 0)))
        best = cands[0]
    else:
        # 没有同名结果：仅在去掉空格后完全一致时才接受（如 author 写法差异）
        best = None
        for t in results:
            if t.get("name", "").lower().replace(" ", "") == key.replace(" ", ""):
                best = t
                break

    info = None
    if best:
        info = {
            "id": best["id"],
            "name": best["name"],
            "rank": best.get("rank"),
            "common_name": best.get("preferred_common_name"),
            "rg_count": best.get("observations_count"),
            "ancestry": best.get("ancestry"),
        }
        if info["rank"] in ("complex", "genus", "section"):
            log("[警告] %s 只解析到 %s(%s)，该层级会包含多个物种，请核对名称"
                % (sci_name, info["rank"], info["id"]))
    _taxon_cache[key] = info
    return info


def taxon_belongs(obs, target_id):
    """观测的现行分类单元是否为目标物种本身或其下级（变种/亚种）。"""
    t = obs.get("taxon") or {}
    if str(t.get("id")) == str(target_id):
        return True
    anc = str(t.get("ancestry") or "")
    return ("/%s/" % target_id) in ("/%s/" % anc.strip("/"))


# --------------------------------------------------------------------------
# 观测列表抓取
# --------------------------------------------------------------------------
def iter_observations(taxon_id, limiter, limit=0, d1=None, d2=None, per_page=200, state=None, grade="research", order="asc"):
    """游标翻页（asc 用 id_above / desc 用 id_below），逐页 yield 观测字典列表。"""
    last_id = int(state.get("last_id", 0)) if state else 0
    got = 0
    while True:
        params = {
            "taxon_id": taxon_id,
            "quality_grade": grade,
            "order_by": "id",
            "order": order,
            "per_page": per_page,
        }
        if last_id:
            params["id_above" if order == "asc" else "id_below"] = last_id
        if d1:
            params["d1"] = d1
        if d2:
            params["d2"] = d2
        url = "%s/observations?%s" % (API, urllib.parse.urlencode(params))
        data = json.loads(http_get(url, throttle=limiter).decode("utf-8"))
        results = data.get("results") or []
        if not results:
            return
        yield results
        last_id = results[-1]["id"]
        got += len(results)
        if limit and got >= limit:
            return
        if len(results) < per_page:
            return


def pick_location(obs):
    """latitude/longitude 可能因隐藏而缺失，回落到 location 字符串。"""
    lat, lon = obs.get("latitude"), obs.get("longitude")
    if lat is not None and lon is not None:
        return lat, lon
    loc = obs.get("location")
    if loc and "," in str(loc):
        a, b = str(loc).split(",", 1)
        return a.strip(), b.strip()
    return "", ""


def photo_urls(obs, size):
    """把 square 缩略图地址换成目标尺寸。"""
    out = []
    for p in obs.get("photos") or []:
        u = p.get("url")
        if not u:
            continue
        out.append((p.get("id"), re.sub(r"/square\.(\w+)$", "/%s.\\1" % size, u)))
    return out


def _fmt_annotations(obs):
    """物候等标注：Plant Phenology=Flowering; ..."""
    out = []
    for a in obs.get("annotations") or []:
        ca = (a.get("controlled_attribute") or {}).get("label") or a.get("controlled_attribute_id")
        cv = (a.get("controlled_value") or {}).get("label") or a.get("controlled_value_id")
        if ca or cv:
            out.append("%s=%s" % (ca, cv))
    return "; ".join(out)


def _fmt_ofvs(obs):
    """观察字段（海拔、生境等用户自定义项）：名称=值; ..."""
    out = []
    for f in obs.get("ofvs") or []:
        n = f.get("name") or f.get("field_id")
        v = f.get("value")
        if n is not None and v not in (None, ""):
            out.append("%s=%s" % (n, v))
    return "; ".join(out)


def obs_row(obs, urls, files):
    lat, lon = pick_location(obs)
    taxon = obs.get("taxon") or {}
    user = obs.get("user") or {}
    od = obs.get("observed_on_details") or {}
    photos = obs.get("photos") or []
    dim0 = (photos[0].get("original_dimensions") or {}) if photos else {}
    return {
        "id": obs.get("id"),
        "url": obs.get("uri"),
        "observed_on": obs.get("observed_on") or "",
        "time_observed_at": obs.get("time_observed_at") or "",
        "created_at": obs.get("created_at") or "",
        "updated_at": obs.get("updated_at") or "",
        "user_login": user.get("login") or "",
        "user_name": user.get("name") or "",
        "quality_grade": obs.get("quality_grade") or "",
        "license_code": obs.get("license_code") or "",
        "description": (obs.get("description") or "").replace("\n", " ").strip(),
        "tags": "|".join(obs.get("tags") or []),
        "species_guess": obs.get("species_guess") or "",
        "scientific_name": taxon.get("name") or "",
        "common_name": taxon.get("preferred_common_name") or "",
        "taxon_id": taxon.get("id") or "",
        "taxon_rank": taxon.get("rank") or "",
        "iconic_taxon_name": taxon.get("iconic_taxon_name") or "",
        "place_guess": (obs.get("place_guess") or "").replace("\n", " ").strip(),
        "latitude": lat,
        "longitude": lon,
        "positional_accuracy": obs.get("positional_accuracy") if obs.get("positional_accuracy") is not None else "",
        "geoprivacy": obs.get("geoprivacy") or "",
        "captive_cultivated": obs.get("captive"),
        "num_identification_agreements": obs.get("num_identification_agreements") or 0,
        "num_identification_disagreements": obs.get("num_identification_disagreements") or 0,
        "identifications_count": obs.get("identifications_count") or 0,
        "photos_count": len(urls),
        "image_urls": "|".join(u for _, u in urls),
        "image_files": "|".join(files),
        # ---- 分布与地理 ----
        "latitude_raw": obs.get("latitude") if obs.get("latitude") is not None else "",
        "longitude_raw": obs.get("longitude") if obs.get("longitude") is not None else "",
        "location_raw": (obs.get("location") or "").strip(),
        "obscured": obs.get("obscured"),
        "taxon_geoprivacy": obs.get("taxon_geoprivacy") or "",
        "public_positional_accuracy": obs.get("public_positional_accuracy") if obs.get("public_positional_accuracy") is not None else "",
        "mappable": obs.get("mappable"),
        "place_ids": "|".join(str(x) for x in (obs.get("place_ids") or [])),
        "country": "",          # 由 enrich_places.py 回填
        "state_province": "",
        "county": "",
        # ---- 时间 ----
        "observed_year": od.get("year") or "",
        "observed_month": od.get("month") or "",
        "observed_day": od.get("day") or "",
        "observed_on_string": obs.get("observed_on_string") or "",
        "observed_time_zone": obs.get("observed_time_zone") or "",
        # ---- 分类与生态 ----
        "community_taxon_id": obs.get("community_taxon_id") or "",
        "annotations": _fmt_annotations(obs),
        "ofvs": _fmt_ofvs(obs),
        # ---- 媒体 ----
        "photo_ids": "|".join(str(p.get("id")) for p in photos),
        "original_width": dim0.get("width") or "",
        "original_height": dim0.get("height") or "",
        "uuid": obs.get("uuid") or "",
    }


# --------------------------------------------------------------------------
# 图片下载
# --------------------------------------------------------------------------
def download_one(url, path, retries=4):
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return "skip"
    tmp = path + ".part"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) < 1024:
                raise IOError("文件过小")
            os.replace(tmp, path)
            return "ok"
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt < retries - 1:
                time.sleep(2 ** attempt + random.random())
    return "fail"


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def load_state(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def flush_images(pending, args):
    """并发下载一批图片，返回 (成功, 失败)。"""
    if args.no_images or not pending:
        return 0, 0
    ok = fail = 0
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, u, p): (u, p) for u, p in pending}
        for fut in as_completed(futs):
            u, p = futs[fut]
            try:
                r = fut.result()
            except Exception:
                r = "fail"
            if r == "fail":
                fail += 1
                failures.append({"url": u, "path": p})
            elif r == "ok":
                ok += 1
    if failures:
        with open(os.path.join(args.outdir, "failed_images.jsonl"), "a", encoding="utf-8") as f:
            for it in failures:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return ok, fail


def run_species(item, args, limiter, state):
    cn, sci = item["cn"], item["sci"]
    label = "%s %s" % (cn, sci)
    taxon = resolve_taxon(sci)
    if not taxon:
        log("[跳过] 找不到分类单元: %s" % label)
        return {"中文名": cn, "学名": sci, "taxon_id": "", "状态": "未找到分类单元",
                "观测数": 0, "照片数": 0, "下载成功": 0, "备注": ""}

    name = slug("%s_%s" % (cn, taxon["name"]))
    shard_tag = ""
    if args.shard:
        k, n = args.shard
        shard_tag = ".s%dof%d" % (k, n)
    meta_dir = os.path.join(args.outdir, "metadata")
    img_root = args.imgdir or os.path.join(args.outdir, "images")
    img_dir = os.path.join(img_root, name)
    os.makedirs(meta_dir, exist_ok=True)
    if not args.no_images:
        os.makedirs(img_dir, exist_ok=True)
    csv_path = os.path.join(meta_dir, name + shard_tag + ".csv")

    # 已完成的物种直接跳过，保证整批任务可反复重跑
    skey = str(taxon["id"]) + shard_tag
    done_flag = os.path.join(meta_dir, name + shard_tag + ".done")
    if args.resume and os.path.exists(done_flag):
        prev = state.get(skey, {})
        log("[跳过] %s 已完成（%s 条），如需重跑请删除该 .done 文件"
            % (label, prev.get("obs", "?")))
        return {"中文名": cn, "学名": taxon["name"], "taxon_id": taxon["id"],
                "状态": "已完成(跳过)", "观测数": prev.get("obs", 0),
                "照片数": prev.get("photos", 0), "下载成功": prev.get("ok", 0), "备注": ""}

    prev = state.get(skey, {})
    n_obs = prev.get("obs", 0) if args.resume else 0
    n_photo = prev.get("photos", 0) if args.resume else 0
    ok_img = prev.get("ok", 0) if args.resume else 0
    fail_img = 0
    dropped = 0
    mode = "a" if (args.resume and n_obs > 0) else "w"
    sp_state = {"last_id": prev.get("last_id", 0)} if mode == "a" else {}

    pending = []
    t0 = time.time()

    with open(csv_path, mode, newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if mode == "w":
            writer.writeheader()

        try:
            for page in iter_observations(taxon["id"], limiter, limit=args.limit,
                                          d1=args.d1, d2=args.d2, state=sp_state,
                                          grade=args.grade, order=args.order):
                stop = False
                for obs in page:
                    if args.shard:
                        k, n = args.shard
                        if int(obs["id"]) % n != (k - 1):
                            continue
                    if args.exact:
                        if (obs.get("taxon") or {}).get("id") != taxon["id"]:
                            dropped += 1
                            continue   # 只要该分类单元本身，排除其下变种/亚种
                    elif not taxon_belongs(obs, taxon["id"]):
                        dropped += 1
                        continue       # 排除混入的近缘种（iNat taxon_id 查询会带回同属其它种）
                    urls = photo_urls(obs, args.size)
                    if args.max_photos:
                        urls = urls[:args.max_photos]
                    if args.species_max:
                        remain = args.species_max - n_photo
                        if remain <= 0:
                            stop = True
                            break
                        urls = urls[:remain]
                    files = []
                    for pid, u in urls:
                        ext = os.path.splitext(urllib.parse.urlparse(u).path)[1] or ".jpg"
                        fn = "%s_%s%s" % (obs["id"], pid, ext)
                        files.append(fn)
                        if not args.no_images:
                            pending.append((u, os.path.join(img_dir, fn)))
                    writer.writerow(obs_row(obs, urls, files))
                    n_obs += 1
                    n_photo += len(urls)
                    if args.limit and n_obs >= args.limit:
                        stop = True
                        break
                    if args.species_max and n_photo >= args.species_max:
                        stop = True
                        break

                fh.flush()
                sp_state = {"last_id": page[-1]["id"]}
                state[skey] = {"last_id": page[-1]["id"], "obs": n_obs,
                                           "photos": n_photo, "ok": ok_img}
                save_state(os.path.join(args.outdir, "state.json"), state)

                if len(pending) >= args.batch:
                    o, f = flush_images(pending, args)
                    ok_img += o
                    fail_img += f
                    pending = []
                log("  %-30s 观测 %6d | 照片 %6d | 已下载 %6d | %.0fs"
                    % (label, n_obs, n_photo, ok_img, time.time() - t0))
                if stop:
                    break
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log("[错误] %s 抓取中断: %s" % (label, e))

    o, f = flush_images(pending, args)
    ok_img += o
    fail_img += f

    state[skey] = {"last_id": sp_state.get("last_id", 0), "obs": n_obs,
                               "photos": n_photo, "ok": ok_img, "done": not args.limit}
    save_state(os.path.join(args.outdir, "state.json"), state)
    if not args.limit:
        with open(done_flag, "w", encoding="utf-8") as f:
            f.write("%s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))

    log("[完成] %s 观测 %d 张照片 %d 下载 %d 失败 %d 过滤非目标 %d"
        % (label, n_obs, n_photo, ok_img, fail_img, dropped))
    return {"中文名": cn, "学名": taxon["name"], "taxon_id": taxon["id"],
            "状态": "完成", "观测数": n_obs, "照片数": n_photo,
            "下载成功": ok_img, "备注": ("失败 %d" % fail_img if fail_img else "")
                                         + (" 过滤 %d" % dropped if dropped else "")}


def main():
    ap = argparse.ArgumentParser(description="iNaturalist 研究级观测数据与图片爬取")
    ap.add_argument("--data", default="./data.txt")
    ap.add_argument("--outdir", default="./output")
    ap.add_argument("--size", default="large",
                    choices=["square", "small", "medium", "large", "original"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rate", type=float, default=1.1, help="API 请求最小间隔（秒）")
    ap.add_argument("--limit", type=int, default=0, help="每物种最多观测条数，0=不限")
    ap.add_argument("--max-photos", type=int, default=0, help="每条观测最多几张照片，0=不限")
    ap.add_argument("--species-max", type=int, default=0,
                    help="每个物种最多下载多少张照片，0=不限（达到后该物种停止抓取）")
    ap.add_argument("--order", default="recent", choices=["recent", "old"],
                    help="抽样方向：recent=从最新观测往后（默认，图片质量更好），old=从最早往后")
    ap.add_argument("--imgdir", default=None,
                    help="图片根目录，默认 <outdir>/images；可指定为任意路径")
    ap.add_argument("--d1", default=None, help="起始日期 yyyy-mm-dd")
    ap.add_argument("--d2", default=None, help="终止日期 yyyy-mm-dd")
    ap.add_argument("--species", nargs="*", default=None, help="只跑指定中文名或学名")
    ap.add_argument("--no-images", action="store_true", help="只抓元数据，不下载图片")
    ap.add_argument("--stats", action="store_true", help="只统计规模，不下载")
    ap.add_argument("--fresh", action="store_true", help="忽略已有进度，全部重跑")
    ap.add_argument("--grade", default="research", choices=["research", "any"],
                    help="质量等级：research=仅研究级（默认），any=全部（个别物种无研究级记录时用）")
    ap.add_argument("--batch", type=int, default=2000, help="每下载多少张图片落盘一批")
    ap.add_argument("--exact", action="store_true",
                    help="只保留鉴定到该分类单元本身的观测，排除其下的变种/亚种")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="分片：只下载 id%%N==K-1 的观测，用于把大物种拆成多个作业并行")
    args = ap.parse_args()
    args.resume = not args.fresh
    args.order = "desc" if args.order == "recent" else "asc"

    if args.shard:
        try:
            k, n = [int(x) for x in args.shard.split("/")]
            assert 1 <= k <= n
        except Exception:
            ap.error("--shard 格式应为 K/N，且 1<=K<=N，例如 3/8")
        args.shard = (k, n)

    items = parse_data_file(args.data)
    if args.species:
        keys = [s.lower() for s in args.species]
        items = [it for it in items
                 if it["cn"].lower() in keys or it["sci"].lower() in keys
                 or any(k in it["cn"].lower() or k in it["sci"].lower() for k in keys)]
    if not items:
        log("清单为空，检查 --data / --species")
        return

    os.makedirs(args.outdir, exist_ok=True)
    state = load_state(os.path.join(args.outdir, "state.json"))
    limiter = RateLimiter(args.rate)

    log("物种数 %d | 输出 %s | 尺寸 %s | 并发 %d"
        % (len(items), os.path.abspath(args.outdir), args.size, args.workers))

    # ---------------- 统计模式 ----------------
    if args.stats:
        rows, tot_obs = [], 0
        for it in items:
            t = resolve_taxon(it["sci"])
            if not t:
                log("  %-30s 未找到" % it["sci"])
                rows.append([it["cn"], it["sci"], "-", "-"])
                continue
            q = {"taxon_id": t["id"], "quality_grade": args.grade, "per_page": 1}
            d = json.loads(http_get("%s/observations?%s" % (API, urllib.parse.urlencode(q)),
                                    throttle=limiter).decode("utf-8"))
            n = d.get("total_results", 0)
            tot_obs += n
            rows.append([it["cn"], t["name"], n, "-"])
            log("  %-30s RG 观测 %6d" % (t["name"], n))
        log("合计研究级观测 %d 条" % tot_obs)
        with open(os.path.join(args.outdir, "stats.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["中文名", "学名", "研究级观测数", "预估照片数"])
            w.writerows(rows)
        return

    # ---------------- 正式抓取 ----------------
    summary = []
    for it in items:
        try:
            summary.append(run_species(it, args, limiter, state))
        except KeyboardInterrupt:
            log("用户中断，进度已保存，重跑同样命令即可续传")
            break
        except Exception as e:
            log("[失败] %s %s: %s" % (it["cn"], it["sci"], e))
            summary.append({"中文名": it["cn"], "学名": it["sci"], "taxon_id": "",
                            "状态": "失败: %s" % e, "观测数": 0, "照片数": 0,
                            "下载成功": 0, "备注": ""})

    sp = os.path.join(args.outdir, "summary.csv")
    with open(sp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["中文名", "学名", "taxon_id", "状态",
                                          "观测数", "照片数", "下载成功", "备注"])
        w.writeheader()
        w.writerows(summary)
    log("汇总写入 %s" % sp)


if __name__ == "__main__":
    main()
