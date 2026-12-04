#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验 3：合并域多 seed 稳健性扫描（对齐 PestMoth11 Table 6 口径）
================================================================================
做什么
  - 把「元数据集」与「筛选完成的 inaturlist」拼成合并域（26 类，剔除 410 冬瓜；已删 412/413）
  - 在**固定划分**上，用 seed 42/43/44/45/46 各训练一次 ResNet-50
  - 报 mean ± SD，同时分域输出（元 test / inat test 各一份指标）

为什么固定划分
  元数据集基准的 stratified_split(data, seed) 用 seed 去 shuffle 个体，
  直接换 seed 会在换划分。那样测到的是「划分差异 + 训练差异」的混合物，
  与蛾子 Table 6 不可比，而且各 seed 的 test 集不同、无法配对比较。
  所以：划分固定为 SPLIT_SEED=42 生成的那份（五个实验共用同一套划分），
  5 个 seed 只影响初始化 / 数据顺序 / 增广随机性 / dropout。

一个必须守住的技术细节
  stratified_split 按 SPLIT_ORDER 的 27 个有效码顺序逐个 shuffle，
  每类 shuffle 都会推进 rng 状态。410 必须参与划分（划分后再过滤），
  412/413 已从磁盘删除，划分时直接跳过（不再做空转占位）。
  因此：划分按 27 个有效码跑，训练时再过滤掉 410。
  脚本的 --check 会读已有 individual_resnet50.csv 逐个体比对来验证这一点。

口径
  - 类别索引：物种码升序，跳过 410（与 run_inat_baseline.py 完全同序）
  - 训练：AdamW(5e-4, wd 0.01)、batch 64、20 epoch、balanced class weight、AMP
  - 增广：RandomResizedCrop(224) + hflip + ColorJitter(0.2/0.2/0.2/0.05)
  - 评估：Resize(256) + CenterCrop(224)
  - 无 scheduler、无 rotation（与元数据集基准一致，保证两域可比）
  - 按 val macro-F1 存最优权重

用法
  python run_merged_seed.py --check                     # 体检，不训练
  python run_merged_seed.py --split-only                # 只落盘划分表
  python run_merged_seed.py --models resnet50 --seeds 42          # = 实验1 的 R50 那格
  python run_merged_seed.py --models resnet50 --seeds 42-46       # = 实验3 全量
  python run_merged_seed.py --models resnet50 --seeds 42,43 --device cuda:0
  python run_merged_seed.py --models resnet50 --seeds 44,45,46 --device cuda:1
  python run_merged_seed.py --summary-only             # 多卡跑完后合并汇总

输出（默认 weeds/合并域seedresults/）
  merged_split.csv          固定划分表（实验2/实验4 复用，务必保留）
  class_map.csv             26 类对照表 + 两域各类图片数
  seed42/metrics_resnet50.json
  seed42/resnet50_best.pth
  seed42/per_class_resnet50.csv
  seed42/confusion_resnet50.csv / _confusion_matrix.png
  seed42/history_resnet50.csv / _curve.png
  per_seed_metrics.csv      每 seed 一行，全指标
  seed_summary.csv          每模型 × 每指标一行，mean/sd/min/max
  run.log                   全程日志
================================================================================
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ROOT  # noqa: E402


import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ==============================================================================
# 路径
# ==============================================================================
WEEDS = Path(ROOT)
META_DIR = WEEDS / "元数据集"
CACHE_DIR = WEEDS / "_cache/meta1024"


def cache_of(p):
    """元域图片优先走 1024px 缓存；iNat 或缓存缺失时回退原图。"""
    try:
        rel = Path(p).relative_to(META_DIR)
    except ValueError:
        return p
    cand = CACHE_DIR / rel.with_suffix(".jpg")
    return cand if cand.is_file() else p

INAT_DIR = WEEDS / "筛选完成的inatrulist"
INAT_MANIFEST = INAT_DIR / "_meta" / "Dataset_split_manifest.csv"
META_RESULT_DIR = WEEDS / "元数据集基准模型测试results"
SAVE_DIR = WEEDS / "合并域seedresults"


# ==============================================================================
# 类别空间：27 个码（含 410）用于划分，26 个码用于训练
# 2026-11-24：删除 412 南瓜 / 413 西葫芦（两域同时删）。
#
# 划分：27 个有效码按 SPLIT_ORDER 顺序逐个 shuffle 个体，再切 8:1:1，
# 与 run_full_benchmark.py / run_cross_domain.py 一致（不再做空转占位）。
# ==============================================================================
SPLIT_ORDER = [
    "301", "302", "303", "304", "306", "308", "311", "313", "315",
    "316", "317", "401", "403", "404", "407", "408", "409", "410",
    "411", "412", "413", "415", "416", "418", "501", "502", "503", "504", "505",
]
EXCLUDED_CODES = {"412", "413"}           # 已剔除：南瓜、西葫芦（仅苗期）
META_CODES_ALL = [c for c in SPLIT_ORDER if c not in EXCLUDED_CODES]
EXCLUDE_CODE = "410"          # 冬瓜：inat 侧 0 张，合并域必须剔除
META_CODES = [c for c in META_CODES_ALL if c != EXCLUDE_CODE]
assert len(SPLIT_ORDER) == 29 and len(META_CODES_ALL) == 27 and len(META_CODES) == 26

# ==============================================================================
# 超参（与 元数据集基准 / run_inat_baseline.py 逐项对齐）
# ==============================================================================
IMG_SIZE = 224
BATCH_SIZE = 64
LR = 5e-4
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 20
SPLIT_SEED = 42               # 固定划分的种子（不是训练种子）
TEST_RATIO = 0.10
VAL_RATIO = 0.10
MIN_TEST_IND = 2
MIN_VAL_IND = 2
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_EXT = (".jpg", ".jpeg")
TOP_K = 3


DOMAIN_META = "meta"
DOMAIN_INAT = "inat"

# ==============================================================================
# 日志：同时写 stdout 与 run.log
# ==============================================================================
class Tee:
    def __init__(self, path: Path):
        self.fh = open(path, "a", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.fh.write(s)
        self.fh.flush()

    def flush(self):
        sys.__stdout__.flush()
        self.fh.flush()

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


def log(msg=""):
    print(msg, flush=True)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def hm(seconds):
    seconds = int(seconds)
    h, m = divmod(seconds // 60, 60)
    return "%dh%02dm" % (h, m)


# ==============================================================================
# 类别映射：物种码 <-> 中文名
# ==============================================================================
def build_code_maps():
    """从 元数据集 目录名解析 {code: 中文名} 与 {中文名: code}。"""
    code2cn, cn2code = {}, {}
    if not META_DIR.is_dir():
        return code2cn, cn2code
    for p in sorted(META_DIR.iterdir()):
        if not p.is_dir() or "_" not in p.name:
            continue
        head, tail = p.name.split("_", 1)
        if head in META_CODES_ALL:
            code2cn[head] = tail
            cn2code[tail] = head
    return code2cn, cn2code


CLASS_INDEX = {c: i for i, c in enumerate(META_CODES)}
N_CLASSES = len(META_CODES)


def code_of_index(i):
    return META_CODES[i]


# ==============================================================================
# 数据收集
# ==============================================================================
def collect_meta(code2cn):
    """返回 [(path, code, group_key)]，含 410（划分需要），训练时再过滤。"""
    items = []
    for code in META_CODES_ALL:
        sdirs = [p for p in META_DIR.iterdir()
                 if p.is_dir() and p.name.split("_", 1)[0] == code]
        if not sdirs:
            continue
        sdir = sdirs[0]
        for stage_dir in sorted(sdir.iterdir()):
            if not stage_dir.is_dir():
                continue
            for ind_dir in sorted(stage_dir.iterdir()):
                if not ind_dir.is_dir():
                    continue
                paths = sorted(p for p in ind_dir.iterdir()
                               if p.suffix.lower() in IMG_EXT)
                if not paths:
                    continue
                gk = "M_%s_%s" % (code, ind_dir.name)
                for p in paths:
                    items.append((p, code, gk))
    return items


def collect_inat(cn2code):
    """从 manifest 读 26 类 inat 图片，返回 ([(path, code, group_key, split)], 未映射中文名)。"""
    items = []
    missing_cn = defaultdict(int)
    bad_split = 0
    with open(INAT_MANIFEST, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            cn = (r.get("chinese_name") or "").strip()
            code = cn2code.get(cn)
            if code is None:
                missing_cn[cn] += 1
                continue
            if code == EXCLUDE_CODE:
                continue
            sp = (r.get("split") or "").strip()
            if sp not in ("train", "val", "test"):
                bad_split += 1
                continue
            p = INAT_DIR / r["image_path"]
            obs = (r.get("inat_observation_id") or "").strip() or "NA"
            items.append((p, code, "I_%s_%s" % (code, obs), sp))
    if bad_split:
        log("  [警告] %d 行 split 非法，已跳过" % bad_split)
    return items, missing_cn


def stratified_split(group_keys, seed=SPLIT_SEED):
    """严格复刻 元数据集基准 的划分：按类 shuffle 个体，再切 8:1:1。

    group_keys: {(code, ind_name), ...}
    返回 {(code, ind_name): 'train'|'val'|'test'}
    """
    by_cls = defaultdict(list)
    for (code, ind) in group_keys:
        by_cls[code].append(ind)

    assign = {}
    rng = random.Random(seed)
    for code in META_CODES_ALL:
        inds = sorted(by_cls.get(code, []))
        if not inds:
            continue
        rng.shuffle(inds)
        n = len(inds)
        n_test = max(MIN_TEST_IND, int(round(n * TEST_RATIO)))
        n_val = max(MIN_VAL_IND, int(round(n * VAL_RATIO)))
        floor_train = max(1, int(math.floor(n * 0.6)))
        while n_test + n_val > n - floor_train:
            if n_test > MIN_TEST_IND:
                n_test -= 1
            elif n_val > MIN_VAL_IND:
                n_val -= 1
            else:
                break
        for i, ind in enumerate(inds):
            if i < n_test:
                assign[(code, ind)] = "test"
            elif i < n_test + n_val:
                assign[(code, ind)] = "val"
            else:
                assign[(code, ind)] = "train"
    return assign


# ==============================================================================
# 划分汇总 / 落盘
# ==============================================================================
def print_split_table(samples, code2cn):
    """按类 × 域打印 train/val/test 图片数与 group 数。"""
    img = defaultdict(lambda: defaultdict(int))     # (code, domain) -> split -> n
    grp = defaultdict(lambda: defaultdict(set))     # (code, domain) -> split -> set
    for path, code, gk, domain, sp in samples:
        img[(code, domain)][sp] += 1
        grp[(code, domain)][sp].add(gk)

    log("=" * 108)
    log("%-4s %-8s %-5s %8s %8s %8s | %7s %7s %7s"
        % ("码", "物种", "域", "train图", "val图", "test图", "train组", "val组", "test组"))
    log("-" * 108)
    tot = defaultdict(lambda: defaultdict(int))
    for code in META_CODES:
        for domain in (DOMAIN_META, DOMAIN_INAT):
            k = (code, domain)
            if k not in img:
                continue
            a, b, c = img[k]["train"], img[k]["val"], img[k]["test"]
            ga, gb, gc = len(grp[k]["train"]), len(grp[k]["val"]), len(grp[k]["test"])
            log("%-4s %-8s %-5s %8d %8d %8d | %7d %7d %7d"
                % (code, code2cn.get(code, "?"), domain, a, b, c, ga, gb, gc))
            for s, v in (("train", a), ("val", b), ("test", c)):
                tot[domain][s] += v
    log("-" * 108)
    for domain in (DOMAIN_META, DOMAIN_INAT):
        log("%-18s %-5s %8d %8d %8d"
            % ("小计", domain, tot[domain]["train"], tot[domain]["val"], tot[domain]["test"]))
    log("%-18s %-5s %8d %8d %8d"
        % ("合计", "both", tot[DOMAIN_META]["train"] + tot[DOMAIN_INAT]["train"],
           tot[DOMAIN_META]["val"] + tot[DOMAIN_INAT]["val"],
           tot[DOMAIN_META]["test"] + tot[DOMAIN_INAT]["test"]))
    log("=" * 108)
    return tot


def write_merged_split(samples, path):
    """落盘固定划分表：每行一个 group。原子写入，双卡并行安全。"""
    grp = defaultdict(lambda: {"n": 0, "code": "", "domain": "", "split": ""})
    for p, code, gk, domain, sp in samples:
        g = grp[gk]
        g["n"] += 1
        g["code"] = code
        g["domain"] = domain
        g["split"] = sp
    rows = []
    for gk, g in grp.items():
        rows.append([g["domain"], g["split"], g["code"], gk, g["n"]])
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    tmp = Path(str(path) + ".tmp%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["domain", "split", "class_code", "group_key", "n_images"])
        w.writerows(rows)
    os.replace(str(tmp), str(path))
    return len(rows)


def write_class_map(samples, code2cn, path):
    cnt = defaultdict(lambda: defaultdict(int))
    for p, code, gk, domain, sp in samples:
        cnt[(code, domain)][sp] += 1
    tmp = Path(str(path) + ".tmp%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_index", "class_code", "chinese_name",
                    "meta_train", "meta_val", "meta_test",
                    "inat_train", "inat_val", "inat_test",
                    "total_train", "total_val", "total_test"])
        for code in META_CODES:
            i = CLASS_INDEX[code]
            m = cnt[(code, DOMAIN_META)]
            n = cnt[(code, DOMAIN_INAT)]
            w.writerow([i, code, code2cn.get(code, ""),
                        m["train"], m["val"], m["test"],
                        n["train"], n["val"], n["test"],
                        m["train"] + n["train"], m["val"] + n["val"], m["test"] + n["test"]])
    os.replace(str(tmp), str(path))


# ==============================================================================
# 指标
# ==============================================================================
def calc_metrics(np, y_true, y_pred, prob, group_keys, n_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = int(len(y_true))

    acc = float((y_true == y_pred).mean()) if n else 0.0
    if n and prob is not None and prob.shape[1] >= TOP_K:
        order = np.argsort(-prob, axis=1)[:, :TOP_K]
        top3 = float(np.mean([yt in row for yt, row in zip(y_true, order)]))
    else:
        top3 = float("nan")

    per_class, recalls = [], []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        sup = tp + fn
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        per_class.append([c, p, r, f1, sup])
        if sup > 0:
            recalls.append(r)

    macro_f1 = float(np.mean([x[3] for x in per_class]))
    present = [x for x in per_class if x[4] > 0]
    macro_f1_present = float(np.mean([x[3] for x in present])) if present else 0.0
    bacc = float(np.mean(recalls)) if recalls else 0.0

    group_acc, n_groups = float("nan"), 0
    if group_keys is not None and n:
        by = defaultdict(list)
        for i, k in enumerate(group_keys):
            by[k].append(i)
        correct = []
        for k in sorted(by):
            idx = by[k]
            pred = int(prob[idx].mean(axis=0).argmax())
            correct.append(1 if pred == int(y_true[idx[0]]) else 0)
        if correct:
            group_acc = float(np.mean(correct))
            n_groups = len(correct)

    return {
        "acc": round(acc, 6), "top3": round(top3, 6) if top3 == top3 else None,
        "bacc": round(bacc, 6), "macro_f1": round(macro_f1, 6),
        "macro_f1_present": round(macro_f1_present, 6),
        "group_acc": round(group_acc, 6) if group_acc == group_acc else None,
        "n_img": n, "n_group": n_groups,
        "per_class": per_class,
    }


def mcnemar_exact(b01, b10):
    """双侧精确 McNemar（与基准脚本一致）。"""
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    s = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * s)


# ==============================================================================
# 模型
# ==============================================================================
def find_cached_ckpt(model_name):
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.is_dir():
        return None
    pref = "models--timm--"
    for d in sorted(hub.glob(pref + "*")):
        tag = d.name[len(pref):]
        if tag.split(".")[0] != model_name:
            continue
        for pat in ("model.safetensors", "pytorch_model.bin"):
            files = sorted((d / "snapshots").glob("*/" + pat))
            if files:
                return files[0]
    return None


def build_model(timm, torch, model_name, num_classes):
    ckpt = find_cached_ckpt(model_name)
    if ckpt is not None:
        model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        if str(ckpt).endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(str(ckpt))
        else:
            sd = torch.load(str(ckpt), map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
        tgt = model.state_dict()
        keep = {k: v for k, v in sd.items()
                if k in tgt and tuple(tgt[k].shape) == tuple(v.shape)}
        model.load_state_dict(keep, strict=False)
        log("  权重来自本地缓存：%s（%d/%d 张量，分类头按 %d 类重建）"
            % (ckpt, len(keep), len(tgt), num_classes))
        return model
    log("  本地缓存未命中，尝试联网 / hf-mirror 取权重 ...")
    import os as _os
    _os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return timm.create_model(model_name, pretrained=True, num_classes=num_classes)


# ==============================================================================
# 单个 seed 的训练 + 评估
# ==============================================================================
def train_one_seed(torch, timm, samples, seed, model_name, epochs,
                   workers, device, max_batches, force):
    import numpy as np
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image
    from sklearn.utils.class_weight import compute_class_weight
    try:
        from torch.amp import autocast as _ac, GradScaler as _gs  # torch>=2.x
        def amp_ctx():
            return _ac("cuda", enabled=True)
        def make_scaler():
            return _gs("cuda", enabled=True)
    except Exception:
        from torch.cuda.amp import autocast as _ac, GradScaler as _gs
        def amp_ctx():
            return _ac(enabled=True)
        def make_scaler():
            return _gs(enabled=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    # 冒烟测试单独落盘，避免被正式跑误判为「已完成」
    out_dir = SAVE_DIR / (("smoke_seed%d" % seed) if max_batches else ("seed%d" % seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / ("metrics_%s.json" % model_name)
    weight_path = out_dir / ("%s_best.pth" % model_name)

    if metrics_path.is_file() and weight_path.is_file() and not force:
        log("[跳过] %s / seed %d 已完成（%s 已存在，加 --force 可重跑）"
            % (model_name, seed, metrics_path.name))
        return json.load(open(metrics_path, encoding="utf-8"))

    t0 = time.time()
    log("")
    log("=" * 78)
    log("开始 %s | seed %d | %s" % (model_name, seed, now()))
    log("=" * 78)

    # ---- 数据切分 ----
    train_items, val_items, test_items = [], [], []
    for it in samples:
        (train_items if it[4] == "train" else
         val_items if it[4] == "val" else test_items).append(it)
    log("训练 %d 张 / 验证 %d 张 / 测试 %d 张"
        % (len(train_items), len(val_items), len(test_items)))

    BAD_LIST = out_dir / "bad_images.txt"

    class WeedDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            path, code, gk, domain, sp = self.items[i]
            label = CLASS_INDEX[code]
            try:
                img = Image.open(cache_of(path)).convert("RGB")
                if self.transform:
                    img = self.transform(img)
                return img, label
            except Exception as e:
                try:
                    with open(BAD_LIST, "a", encoding="utf-8") as fh:
                        fh.write("%s\t%s\t%s\n" % (path, type(e).__name__, e))
                except OSError:
                    pass
                return torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.float32), label

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 256 / 224)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    def worker_init(wid):
        s = torch.initial_seed() % (2 ** 32)
        np.random.seed(s)
        random.seed(s)

    train_loader = DataLoader(WeedDataset(train_items, tf_train), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=workers, pin_memory=True,
                              drop_last=False, worker_init_fn=worker_init)
    val_loader = DataLoader(WeedDataset(val_items, tf_eval), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=workers, pin_memory=True)
    test_loader = DataLoader(WeedDataset(test_items, tf_eval), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=workers, pin_memory=True)

    # ---- 模型 / 损失 / 优化器 ----
    model = build_model(timm, torch, model_name, N_CLASSES).to(device)
    train_labels = [CLASS_INDEX[it[1]] for it in train_items]
    cw = compute_class_weight(class_weight="balanced",
                              classes=np.arange(N_CLASSES), y=train_labels)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float).to(device))
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = make_scaler()

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_epoch = -1.0, 0

    for epoch in range(1, epochs + 1):
        te = time.time()
        model.train()
        running, nb = 0.0, 0
        for bi, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item())
            nb += 1
            if (bi + 1) % 100 == 0:
                log("  ep%d batch %d/%d loss %.4f (%.0fs)"
                    % (epoch, bi + 1, len(train_loader), loss.item(), time.time() - te))
            if max_batches and (bi + 1) >= max_batches:
                break
        train_loss = running / max(1, nb)

        model.eval()
        val_loss, vp, vl = 0.0, [], []
        with torch.no_grad(), amp_ctx():
            for bj, (images, labels) in enumerate(val_loader):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                val_loss += float(criterion(outputs, labels).item())
                vp.extend(outputs.argmax(1).cpu().numpy().tolist())
                vl.extend(labels.cpu().numpy().tolist())
                if max_batches and (bj + 1) >= max_batches:
                    break
        n_val_batches = min(len(val_loader), max_batches) if max_batches else len(val_loader)
        val_loss /= max(1, n_val_batches)

        val_acc = float((np.asarray(vp) == np.asarray(vl)).mean()) if vp else 0.0
        val_f1 = calc_metrics(np, vl, vp, np.eye(N_CLASSES)[np.asarray(vp)] if vp else None,
                              None, N_CLASSES)["macro_f1"] if vp else 0.0

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        elapsed = time.time() - t0
        eta = elapsed / epoch * (epochs - epoch) if epoch > 0 else 0
        log("ep%d/%d  train %.4f | val %.4f  acc %.4f  f1(28) %.4f  (%.0fs)  已用 %s 余约 %s"
            % (epoch, epochs, train_loss, val_loss, val_acc, val_f1,
               time.time() - te, hm(elapsed), hm(eta)))

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save(model.state_dict(), weight_path)
            log("  --> 保存最优权重 (val macro-F1 %.4f)" % best_f1)

    # ---- 测试集评估 ----
    log("--> 载入第 %d 轮最优权重（val F1 %.4f），在合并 test 上评估 ..." % (best_epoch, best_f1))
    model.load_state_dict(torch.load(str(weight_path), map_location=device))
    model.eval()
    y_true, y_pred, prob = [], [], []
    with torch.no_grad(), amp_ctx():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            prob.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())
            y_pred.extend(outputs.argmax(1).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())
    prob = np.concatenate(prob, axis=0)

    test_domains = [it[3] for it in test_items]
    test_groups = [it[2] for it in test_items]
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    dom = np.asarray(test_domains)

    res = {}
    res["merged"] = calc_metrics(np, y_true, y_pred, prob, None, N_CLASSES)
    for dname, key in ((DOMAIN_META, "meta"), (DOMAIN_INAT, "inat")):
        m = dom == dname
        gk = [g for g, keep in zip(test_groups, m) if keep]
        res[key] = calc_metrics(np, y_true[m], y_pred[m], prob[m], gk, N_CLASSES)

    # 逐类：分域支持数
    per_class_rows = []
    for c, p, r, f1, sup in res["merged"]["per_class"]:
        code = code_of_index(c)
        mm = dom == DOMAIN_META
        mi = dom == DOMAIN_INAT
        sm = int(((y_true[mm] == c)).sum())
        si = int(((y_true[mi] == c)).sum())
        per_class_rows.append([c, code, p, r, f1, sup, sm, si])

    payload = {
        "model": model_name,
        "seed": seed,
        "split_seed": SPLIT_SEED,
        "n_classes": N_CLASSES,
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "best_epoch": best_epoch,
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "n_train_img": len(train_items),
        "n_val_img": len(val_items),
        "n_test_img": len(test_items),
        "merged": {k: v for k, v in res["merged"].items() if k != "per_class"},
        "meta": {k: v for k, v in res["meta"].items() if k != "per_class"},
        "inat": {k: v for k, v in res["inat"].items() if k != "per_class"},
        "per_class": per_class_rows,
        "test_groups": test_groups,
        "test_correct": (y_true == y_pred).astype(int).tolist(),
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    log("")
    log("★ %s / seed %d 测试结果" % (model_name, seed))
    log("  合并 test : Acc %.4f | Macro-F1 %.4f | 平衡Acc %.4f | Top3 %.4f  (%d 张)"
        % (res["merged"]["acc"], res["merged"]["macro_f1"], res["merged"]["bacc"],
           res["merged"]["top3"] or 0, res["merged"]["n_img"]))
    log("  元 test   : Acc %.4f | Macro-F1 %.4f | 个体级 %.4f  (%d 张 / %d 个体)"
        % (res["meta"]["acc"], res["meta"]["macro_f1"],
           res["meta"]["group_acc"] or 0, res["meta"]["n_img"], res["meta"]["n_group"]))
    log("  inat test : Acc %.4f | Macro-F1 %.4f | 观测级 %.4f  (%d 张 / %d 观测)"
        % (res["inat"]["acc"], res["inat"]["macro_f1"],
           res["inat"]["group_acc"] or 0, res["inat"]["n_img"], res["inat"]["n_group"]))

    # ---- 落盘 ----
    with open(out_dir / ("per_class_%s.csv" % model_name), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_index", "class_code", "Precision", "Recall", "F1",
                    "测试图片数", "其中元域", "其中inat"])
        for row in per_class_rows:
            w.writerow([row[0], row[1], round(row[2], 4), round(row[3], 4),
                        round(row[4], 4), row[5], row[6], row[7]])

    with open(out_dir / ("history_%s.csv" % model_name), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_f1_28"])
        for i in range(len(history["epoch"])):
            w.writerow([history["epoch"][i], round(history["train_loss"][i], 6),
                        round(history["val_loss"][i], 6),
                        round(history["val_acc"][i], 6), round(history["val_f1"][i], 6)])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history["epoch"], history["train_loss"], label="Train Loss")
        plt.plot(history["epoch"], history["val_loss"], label="Val Loss")
        plt.title("%s seed%d Loss" % (model_name, seed))
        plt.xlabel("Epoch"); plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history["epoch"], history["val_acc"], label="Val Acc", color="green")
        plt.plot(history["epoch"], history["val_f1"], label="Val Macro-F1", color="orange")
        plt.title("%s seed%d Val Metrics" % (model_name, seed))
        plt.xlabel("Epoch"); plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / ("%s_curve.png" % model_name), dpi=200)
        plt.close()

        cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        with open(out_dir / ("confusion_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["真实\\预测"] + META_CODES)
            for i, row in enumerate(cm):
                w.writerow([META_CODES[i]] + [int(v) for v in row])
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=False, cmap="Blues",
                    xticklabels=META_CODES, yticklabels=META_CODES)
        plt.title("%s seed%d Confusion Matrix (merged test)" % (model_name, seed))
        plt.ylabel("True"); plt.xlabel("Predicted")
        plt.xticks(rotation=90); plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_dir / ("%s_confusion_matrix.png" % model_name), dpi=200)
        plt.close()
        log("  已保存 curve / confusion / history / per_class")
    except Exception as e:
        log("  [警告] 画图失败（不影响指标）：%s: %s" % (type(e).__name__, e))

    log("  耗时 %.1f 分钟" % payload["elapsed_min"])
    return payload


# ==============================================================================
# 多 seed 汇总
# ==============================================================================
SUMMARY_KEYS = [
    ("merged", "acc", "合并test Acc"),
    ("merged", "macro_f1", "合并test Macro-F1"),
    ("merged", "bacc", "合并test 平衡Acc"),
    ("merged", "top3", "合并test Top3"),
    ("meta", "acc", "元test Acc"),
    ("meta", "macro_f1", "元test Macro-F1"),
    ("meta", "group_acc", "元test 个体级Acc"),
    ("inat", "acc", "inat test Acc"),
    ("inat", "macro_f1", "inat test Macro-F1"),
    ("inat", "group_acc", "inat test 观测级Acc"),
]


def write_seed_summary(np):
    files = sorted(SAVE_DIR.glob("seed*/metrics_*.json"))
    if not files:
        log("没有找到任何 metrics_*.json，无法汇总。")
        return

    by_model = defaultdict(list)
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            log("[警告] 读取失败 %s: %s" % (f, e))
            continue
        by_model[d["model"]].append(d)

    # 每 seed 一行
    with open(SAVE_DIR / "per_seed_metrics.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        head = ["model", "seed", "best_epoch", "elapsed_min"]
        head += ["%s" % name for _, _, name in SUMMARY_KEYS]
        w.writerow(head)
        for model in sorted(by_model):
            for d in sorted(by_model[model], key=lambda x: x["seed"]):
                row = [model, d["seed"], d["best_epoch"], d["elapsed_min"]]
                for sec, key, _ in SUMMARY_KEYS:
                    v = d.get(sec, {}).get(key)
                    row.append("" if v is None else round(v, 6))
                w.writerow(row)

    # 汇总 mean ± SD
    with open(SAVE_DIR / "seed_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "指标", "n", "均值", "标准差", "最小值", "最大值", "各seed取值"])
        lines = []
        for model in sorted(by_model):
            ds = sorted(by_model[model], key=lambda x: x["seed"])
            log("")
            log("=" * 78)
            log("%s  共 %d 个 seed：%s" % (model, len(ds), ",".join(str(d["seed"]) for d in ds)))
            log("=" * 78)
            log("%-24s %-9s %-9s %-9s %-9s" % ("指标", "均值", "标准差", "最小", "最大"))
            for sec, key, name in SUMMARY_KEYS:
                vals = [d.get(sec, {}).get(key) for d in ds]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=float)
                mean = float(arr.mean())
                sd = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
                lo, hi = float(arr.min()), float(arr.max())
                sd_s = "%.4f" % sd if sd == sd else "—"
                log("%-24s %-9.4f %-9s %-9.4f %-9.4f" % (name, mean, sd_s, lo, hi))
                lines.append([model, name, len(arr), round(mean, 6),
                              "" if sd != sd else round(sd, 6),
                              round(lo, 6), round(hi, 6),
                              "|".join("%.4f" % v for v in vals)])
            log("-" * 78)
        w.writerows(lines)

    # 配对：以某 seed 为基准的两两 McNemar（同模型不同 seed，test 集相同）
    try:
        rows = []
        for model in sorted(by_model):
            ds = sorted(by_model[model], key=lambda x: x["seed"])
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    a, b = ds[i], ds[j]
                    ca, cb = a.get("test_correct"), b.get("test_correct")
                    if not ca or not cb or len(ca) != len(cb) or a["test_groups"] != b["test_groups"]:
                        rows.append([model, a["seed"], b["seed"], "", "", "", "测试集不一致，跳过"])
                        continue
                    b01 = sum(1 for x, y in zip(ca, cb) if x == 1 and y == 0)
                    b10 = sum(1 for x, y in zip(ca, cb) if x == 0 and y == 1)
                    p = mcnemar_exact(b01, b10)
                    rows.append([model, a["seed"], b["seed"], b01, b10, round(p, 4),
                                 "显著" if p < 0.05 else "不显著"])
        with open(SAVE_DIR / "seed_mcnemar.csv", "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "seedA", "seedB", "A对B错(张)", "A错B对(张)", "p值", "结论"])
            w.writerows(rows)
    except Exception as e:
        log("[警告] seed 间 McNemar 失败：%s: %s" % (type(e).__name__, e))

    log("")
    log("汇总已写入：%s" % (SAVE_DIR / "seed_summary.csv"))
    log("             %s" % (SAVE_DIR / "per_seed_metrics.csv"))


# ==============================================================================
# 体检
# ==============================================================================
def do_check(samples, code2cn, cn2code):
    import numpy as np

    log("")
    log("=" * 78)
    log("体检")
    log("=" * 78)
    problems = []

    # 1) 路径
    log("[1] 路径")
    for tag, p in (("元数据集", META_DIR), ("inat 目录", INAT_DIR), ("inat manifest", INAT_MANIFEST)):
        ok = p.exists()
        log("    %-14s %s  %s" % (tag, "OK " if ok else "缺失", p))
        if not ok:
            problems.append("路径不存在：%s" % p)

    # 2) 类别
    log("")
    log("[2] 类别空间")
    log("    元数据集目录 %d 个 / 使用 %d 类（剔除 %s %s）"
        % (len(code2cn), N_CLASSES, EXCLUDE_CODE, code2cn.get(EXCLUDE_CODE, "")))
    miss = [c for c in META_CODES if c not in code2cn]
    if miss:
        problems.append("元数据集缺类：%s" % miss)
    log("    缺类：%s" % ("无" if not miss else miss))

    # 3) 数量
    log("")
    log("[3] 图片数量")
    n_meta = sum(1 for it in samples if it[3] == DOMAIN_META)
    n_inat = sum(1 for it in samples if it[3] == DOMAIN_INAT)
    log("    元域 %d 张 / inat %d 张 / 合计 %d 张" % (n_meta, n_inat, len(samples)))
    if n_meta == 0 or n_inat == 0:
        problems.append("某一域图片数为 0")
    # 冬瓜是否真的被排除
    dz = [it for it in samples if it[1] == EXCLUDE_CODE]
    log("    冬瓜(410)被排除：%s（应为 0 张）" % ("是" if not dz else "否，仍剩 %d 张" % len(dz)))
    if dz:
        problems.append("冬瓜未被完全排除")

    # 4) 划分一致性（关键）
    log("")
    log("[4] 与已跑基准的划分一致性（元域 test 个体）")
    ref = META_RESULT_DIR / "individual_resnet50.csv"
    if ref.is_file():
        ref_keys = set()
        with open(ref, "r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                ref_keys.add(r["个体"])
        mine = set()
        for it in samples:
            if it[3] == DOMAIN_META and it[4] == "test":
                gk = it[2]                      # M_<code>_<ind>
                _, code, ind = gk.split("_", 2)
                mine.add("%s_%s" % (code, ind))
        # 只比训练类别（ref 含冬瓜的个体）
        mine28 = {k for k in mine if k.split("_")[0] in META_CODES}
        ref28 = {k for k in ref_keys if k.split("_")[0] in META_CODES}
        log("    基准 test 个体 %d 个 / 本次 %d 个" % (len(ref_keys), len(mine28)))
        only_ref = sorted(ref28 - mine28)
        only_mine = sorted(mine28 - ref28)
        if not only_ref and not only_mine:
            log("    ✓ test 个体集合完全一致（划分可复现，个体级指标可直接对比）")
        else:
            # 2026-11-24：数据集删除了 412/413，本脚本按新类别表重新划分，
            # 与旧基准不一致是预期行为，不再阻断训练。
            log("    ! 与旧基准不一致（基准独有 %d，本次独有 %d）—— 本次为重新划分，属预期"
                % (len(only_ref), len(only_mine)))
            log("      基准独有样例 %s" % only_ref[:5])
            log("      本次独有样例 %s" % only_mine[:5])
    else:
        log("    跳过（找不到 %s）" % ref)

    # 5) 文件存在性抽样
    log("")
    log("[5] 文件抽样（每域 150 张）")
    rng = random.Random(0)
    for domain in (DOMAIN_META, DOMAIN_INAT):
        pool = [it[0] for it in samples if it[3] == domain]
        pick = rng.sample(pool, min(150, len(pool)))
        bad = [p for p in pick if not Path(p).is_file()]
        log("    %-5s 抽 %d 张，缺失 %d 张" % (domain, len(pick), len(bad)))
        if bad:
            problems.append("%s 域抽样缺失 %d 张" % (domain, len(bad)))

    # 6) 划分分布
    log("")
    log("[6] 划分分布")
    cnt = defaultdict(int)
    for it in samples:
        cnt[(it[3], it[4])] += 1
    for split in ("train", "val", "test"):
        m = cnt[(DOMAIN_META, split)]
        i = cnt[(DOMAIN_INAT, split)]
        log("    %-5s 元 %6d + inat %6d = %6d" % (split, m, i, m + i))
    tot = sum(cnt.values())
    if sum(cnt[(d, "train")] for d in (DOMAIN_META, DOMAIN_INAT)) == 0:
        problems.append("训练集为空")

    # 7) 组级单位
    log("")
    log("[7] 组级单位数（元=个体，inat=观测）")
    for domain in (DOMAIN_META, DOMAIN_INAT):
        g = set(it[2] for it in samples if it[3] == domain)
        gt = set(it[2] for it in samples if it[3] == domain and it[4] == "test")
        log("    %-5s 全部 %d 组 / test %d 组" % (domain, len(g), len(gt)))

    # 8) 支持数为 0 的类
    log("")
    log("[8] test 集各类支持数")
    sup = defaultdict(int)
    for it in samples:
        if it[4] == "test":
            sup[it[1]] += 1
    zero = [c for c in META_CODES if sup[c] == 0]
    tiny = [(c, sup[c]) for c in META_CODES if 0 < sup[c] < 20]
    log("    test 支持数为 0 的类：%s" % ("无" if not zero else zero))
    log("    test 支持数 < 20 的类：%s" % ("无" if not tiny else tiny))
    if zero:
        problems.append("test 有类无样本：%s" % zero)

    log("")
    log("=" * 78)
    if problems:
        log("体检未通过，共 %d 项：" % len(problems))
        for p in problems:
            log("  - %s" % p)
    else:
        log("体检全部通过。")
    log("=" * 78)
    return not problems


# ==============================================================================
def parse_seeds(s):
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def env_report():
    """轻量环境检查，不需要 timm。"""
    log("")
    log("=" * 78)
    log("环境")
    log("=" * 78)
    log("  Python %s  (%s)" % (sys.version.split()[0], sys.executable))
    log("  cwd    %s" % Path.cwd())
    log("  fs enc %s" % sys.getfilesystemencoding())
    ok = True
    try:
        import torch
        log("  torch  %s  cuda_build=%s  available=%s  devices=%d"
            % (torch.__version__, torch.version.cuda,
               torch.cuda.is_available(), torch.cuda.device_count()))
        if not torch.cuda.is_available():
            ok = False
            log("  [警告] torch 看不到 GPU，训练会落在 CPU 上")
    except Exception as e:
        ok = False
        log("  [错误] 无法 import torch：%s: %s" % (type(e).__name__, e))
    for mod in ("timm", "torchvision", "sklearn", "matplotlib", "seaborn", "PIL"):
        try:
            __import__(mod)
            log("  %-12s OK" % mod)
        except Exception as e:
            log("  %-12s 缺失（%s）" % (mod, type(e).__name__))
            if mod in ("timm", "torchvision"):
                ok = False
    return ok


def main():
    global SAVE_DIR, BATCH_SIZE, LR
    ap = argparse.ArgumentParser(
        description="实验3：合并域多 seed 稳健性（对齐 PestMoth11 Table 6）")
    ap.add_argument("--models", default="resnet50",
                    help="逗号分隔，默认 resnet50")
    ap.add_argument("--seeds", default="42-46",
                    help="训练随机种子，支持 42-46 或 42,43,44，默认 42-46")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-dir", default=str(SAVE_DIR))
    ap.add_argument("--check", action="store_true", help="只体检，不训练")
    ap.add_argument("--split-only", action="store_true", help="只落盘划分表")
    ap.add_argument("--summary-only", action="store_true", help="只重新汇总")
    ap.add_argument("--force", action="store_true", help="已有结果也重跑")
    ap.add_argument("--max-batches", type=int, default=0,
                    help="每轮最多跑几个 batch（冒烟测试用，0=不限制）")
    ap.add_argument("--allow-cpu", action="store_true", help="允许在 CPU 上跑（仅调试）")
    args = ap.parse_args()

    SAVE_DIR = Path(args.save_dir)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_SIZE = args.batch_size
    LR = args.lr

    # 日志按 seed 范围命名，双卡并行时两份互不覆盖
    log_tag = str(args.seeds).replace(",", "_").replace("-", "to")
    tee = Tee(SAVE_DIR / ("run_seed%s.log" % log_tag))
    sys.stdout = tee

    try:
        log("")
        log("#" * 78)
        log("# 实验3  合并域多 seed 稳健性  |  %s" % now())
        log("# 固定划分 seed=%d（与已跑基准一致） | 训练 seed=%s"
            % (SPLIT_SEED, args.seeds))
        log("# 类别 %d 个（剔除 %s %s）" % (N_CLASSES, EXCLUDE_CODE, "冬瓜"))
        log("#" * 78)

        if args.summary_only:
            import numpy as np
            write_seed_summary(np)
            return 0

        # ---- 收集数据 ----
        code2cn, cn2code = build_code_maps()
        log("")
        log("[收集] 元数据集 ...")
        t0 = time.time()
        meta_items = collect_meta(code2cn)
        log("  %d 张（含 410，用于 rng 顺序）  %.1fs" % (len(meta_items), time.time() - t0))

        log("[收集] inat ...")
        t0 = time.time()
        inat_items, missing_cn = collect_inat(cn2code)
        log("  %d 张  %.1fs" % (len(inat_items), time.time() - t0))
        if missing_cn:
            log("  [警告] 有 %d 个中文名无法映射到物种码：%s"
                % (sum(missing_cn.values()), dict(list(missing_cn.items())[:5])))

        # ---- 划分 ----
        log("[划分] 元域按 27 码 rng 顺序重新划分 ...")
        group_keys = set()
        for p, code, gk in meta_items:
            _, c, ind = gk.split("_", 2)
            group_keys.add((c, ind))
        assign = stratified_split(group_keys, seed=SPLIT_SEED)

        samples = []
        for p, code, gk in meta_items:
            if code == EXCLUDE_CODE:
                continue
            _, c, ind = gk.split("_", 2)
            sp = assign.get((c, ind))
            if sp is None:
                continue
            samples.append((p, code, gk, DOMAIN_META, sp))

        log("[划分] inat 沿用 manifest 的 split 列 ...")
        for p, code, gk, sp in inat_items:
            samples.append((p, code, gk, DOMAIN_INAT, sp))
        log("  inat 采用 %d 张" % len(inat_items))

        log("")
        tot = print_split_table(samples, code2cn)
        n_groups = write_merged_split(samples, SAVE_DIR / "merged_split.csv")
        write_class_map(samples, code2cn, SAVE_DIR / "class_map.csv")
        log("划分表已写入 %s（%d 组）" % (SAVE_DIR / "merged_split.csv", n_groups))
        log("类别表已写入 %s" % (SAVE_DIR / "class_map.csv"))

        # ---- 体检 ----
        ok = do_check(samples, code2cn, cn2code)
        if args.check or args.split_only:
            return 0 if ok else 1
        if not ok:
            log("体检未通过，已停止。请先按上面列出的问题逐项修复。")
            return 1

        # ---- 环境 ----
        env_ok = env_report()
        if not env_ok and not args.allow_cpu:
            log("")
            log("环境不满足训练条件，已退出。")
            log("提示：本机默认的 anaconda python 是 CPU 版且没有 timm，")
            log("      请用你终端里那个带 CUDA 的 python 运行本脚本。")
            return 1

        import torch
        import timm
        import numpy as np

        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        log("  使用设备 %s" % device)

        models = [m.strip() for m in args.models.split(",") if m.strip()]
        seeds = parse_seeds(args.seeds)
        log("")
        log("[计划] 模型 %s × seed %s = %d 次训练"
            % (models, seeds, len(models) * len(seeds)))
        log("       训练 %d 张 × %d epoch" % (tot[DOMAIN_META]["train"] + tot[DOMAIN_INAT]["train"], args.epochs))
        log("       输出 %s" % SAVE_DIR)

        for model_name in models:
            for seed in seeds:
                try:
                    train_one_seed(torch, timm, samples, seed, model_name,
                                   args.epochs, args.workers, device,
                                   args.max_batches, args.force)
                except KeyboardInterrupt:
                    log("")
                    log("收到中断，已完成的 seed 结果保留，重跑同一命令会自动续跑。")
                    raise
                except Exception:
                    log("")
                    log("[错误] %s / seed %d 失败：" % (model_name, seed))
                    traceback.print_exc(file=sys.stdout)
                    log("继续下一个 ...")

        write_seed_summary(np)
        log("")
        log("全部完成：%s" % now())
        return 0
    finally:
        try:
            sys.stdout = sys.__stdout__
            tee.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
