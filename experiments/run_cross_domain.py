#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验 3 / 4 / 5：跨域推理评估（不训练，直接复用已训练权重）
================================================================================
实验 3：元数据集 → inat（本脚本的核心用途，对应 PestMoth11 的 0.2332 位置）
实验 4：inat → 元数据集（反向迁移，需 experiments 2 的权重）
实验 5：合并域 → 两域分别测（需 合并域seedresults/seed42/ 的权重）

为什么不用训练
  跨域要测的是「源域训练好的模型换到目标域还能不能用」，
  源域权重已经有了（resnet50_best.pth），只需要在目标域 test 上前向推理。
  396 个 batch、几分钟的事。

27 类 vs 26 类的处理（关键）
  元数据集权重是 27 类（含 410 冬瓜，class index 17）。
  inat 是 26 类（无冬瓜）。
  默认做法：把 logits 的第 17 列屏蔽掉，再取 argmax → 得到 26 类预测，
  与 26 类真值比较，两域 macro-F1 才可比。
  同时单独统计「屏蔽前有多少张被预测成冬瓜」——这是背景捷径的直接证据，
  不要丢掉，它是很有说服力的一张诊断图。

自检（强烈建议先跑）
  --self-check 用同一份权重在**源域 test** 上重算一遍，
  元→元应当精确复现实验一该模型在测试集上的 Acc（自动读 metrics_<model>.json）。对不上就说明预处理或类别顺序有问题，
  此时任何跨域数字都不可信。

用法
  python run_cross_domain.py --check                      # 体检（不推理）
  python run_cross_domain.py --self-check                 # 元→元 复现实验一 Acc
  python run_cross_domain.py                              # 实验3：元 → inat
  python run_cross_domain.py --eval-source                # 同时给源域成绩，算断崖
  python run_cross_domain.py --train-domain inat --test-domain meta   # 实验4
  python run_cross_domain.py --train-domain merged --test-domain inat # 实验5 一半

输出（weeds/跨域results/）
  metrics_<tag>.json        全部指标 + 诊断
  per_class_<tag>.csv       26 类 P/R/F1 + 分域支持数
  confusion_<tag>.csv/.png  26 类混淆矩阵
  predictions_<tag>.csv     逐张（路径/真值/预测/置信度/是否被判冬瓜）
  cross_domain_summary.csv  历次运行累积的对比表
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
from collections import Counter, defaultdict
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
META_RESULT = WEEDS / "元数据集基准模型测试results"
INAT_RESULT = WEEDS / "inat基准模型测试results"
MERGED_RESULT = WEEDS / "合并域seedresults"
SAVE_DIR = WEEDS / "跨域results"

# ==============================================================================
# 类别空间
# ==============================================================================
# 元数据集基准的类别顺序（TARGET_SPECIES，来自 run_full_benchmark.py）
# 2026-11-24：删除 412 南瓜 / 413 西葫芦，元域 29 → 27 类，inat 28 → 26 类。
# 变量名保留 _29/_28 后缀以免牵动全文，实际数值以 N_META / N_INAT 为准。
TARGET_SPECIES_29 = [
    "301", "302", "303", "304", "306", "308", "311", "313", "315",
    "316", "317", "401", "403", "404", "407", "408", "409", "410",
    "411", "415", "416", "418", "501", "502", "503", "504", "505",
]
N_META = len(TARGET_SPECIES_29)                              # 27
EXCLUDE_CODE = "410"
EXCLUDE_IDX = TARGET_SPECIES_29.index(EXCLUDE_CODE)          # 17
IDX28_TO_IDX29 = [i for i in range(N_META) if i != EXCLUDE_IDX]  # 26 个
IDX29_TO_IDX28 = {v: k for k, v in enumerate(IDX28_TO_IDX29)}
META_CODES_28 = [TARGET_SPECIES_29[i] for i in IDX28_TO_IDX29]
N28 = len(META_CODES_28)                                     # 26

# 划分参数：与元数据集基准完全一致
SPLIT_SEED = 42
TEST_RATIO = 0.10
VAL_RATIO = 0.10
MIN_TEST_IND = 2
MIN_VAL_IND = 2
IMG_EXT = (".jpg", ".jpeg")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TOP_K = 3


def log(msg=""):
    print(msg, flush=True)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==============================================================================
# 权重解析
# ==============================================================================
def resolve_ckpt(train_domain, model):
    if train_domain == "meta":
        return META_RESULT / ("%s_best.pth" % model)
    if train_domain == "inat":
        return INAT_RESULT / ("%s_best.pth" % model)
    if train_domain == "merged":
        return MERGED_RESULT / "seed42" / ("%s_best.pth" % model)
    raise ValueError("未知 train-domain: %s" % train_domain)


def infer_num_classes(torch, ckpt_path):
    sd = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    # timm resnet 用 fc，vit/swin 用 head
    cands = []
    for k in sd:
        if k.endswith("weight") and sd[k].dim() == 2 and sd[k].shape[0] < 200:
            cands.append((k, tuple(sd[k].shape)))
    if not cands:
        raise RuntimeError("无法从权重推断类别数：%s" % ckpt_path)
    # 取最后一层
    order = sorted(cands, key=lambda kv: 1 if kv[0].startswith("fc") or "head" in kv[0] else 0)
    key, shape = order[-1]
    return int(shape[0]), key, sd


def build_model(timm, torch, model_name, num_classes, sd):
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    tgt = model.state_dict()
    keep = {k: v for k, v in sd.items()
            if k in tgt and tuple(tgt[k].shape) == tuple(v.shape)}
    missing = [k for k in tgt if k not in keep]
    model.load_state_dict(keep, strict=False)
    if missing:
        log("  [警告] %d 个张量未加载（前几个：%s）" % (len(missing), missing[:3]))
    return model


# ==============================================================================
# 测试集构建
# ==============================================================================
def stratified_split(group_keys, seed=SPLIT_SEED):
    """复刻元数据集基准的划分。

    注意：必须让 27 个码全都走一遍 rng，否则 411 之后所有类的划分都会漂移。
    """
    by_cls = defaultdict(list)
    for (code, ind) in group_keys:
        by_cls[code].append(ind)
    assign = {}
    rng = random.Random(seed)
    for code in TARGET_SPECIES_29:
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


def build_meta_test(split="test"):
    """返回 [(path, label29, group_key)]，label29 是 27 类索引。"""
    groups = defaultdict(list)
    for code in TARGET_SPECIES_29:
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
                paths = sorted(p for p in ind_dir.iterdir() if p.suffix.lower() in IMG_EXT)
                if paths:
                    groups[(code, ind_dir.name)].extend(paths)

    assign = stratified_split(set(groups.keys()))
    out = []
    for (code, ind), paths in groups.items():
        if assign.get((code, ind)) != split:
            continue
        lab = TARGET_SPECIES_29.index(code)
        gk = "M_%s_%s" % (code, ind)
        for p in paths:
            out.append((p, lab, gk))
    return out


def build_inat_test(split="test"):
    """返回 [(path, label29, group_key)]，label29 由 26 类索引映射到 27 类位置。"""
    cn2code = {}
    for p in sorted(META_DIR.iterdir()):
        if p.is_dir() and "_" in p.name:
            head, tail = p.name.split("_", 1)
            if head in TARGET_SPECIES_29:
                cn2code[tail] = head
    out = []
    skipped = 0
    with open(INAT_MANIFEST, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get("split") or "").strip() != split:
                continue
            code = cn2code.get((r.get("chinese_name") or "").strip())
            if code is None or code == EXCLUDE_CODE:
                skipped += 1
                continue
            k28 = META_CODES_28.index(code)
            lab29 = IDX28_TO_IDX29[k28]
            obs = (r.get("inat_observation_id") or "").strip() or "NA"
            out.append((INAT_DIR / r["image_path"], lab29, "I_%s_%s" % (code, obs)))
    if skipped:
        log("  [提示] 跳过 %d 行（未映射或冬瓜）" % skipped)
    return out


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
    bacc = float(np.mean(recalls)) if recalls else 0.0

    group_acc, n_groups = float("nan"), 0
    if group_keys is not None and n:
        by = defaultdict(list)
        for i, k in enumerate(group_keys):
            by[k].append(i)
        ok = []
        for k in sorted(by):
            idx = by[k]
            pred = int(prob[idx].mean(axis=0).argmax())
            ok.append(1 if pred == int(y_true[idx[0]]) else 0)
        if ok:
            group_acc = float(np.mean(ok))
            n_groups = len(ok)

    return {"acc": acc, "top3": top3, "bacc": bacc, "macro_f1": macro_f1,
            "group_acc": group_acc, "n_img": n, "n_group": n_groups,
            "per_class": per_class}


# ==============================================================================
# 推理
# ==============================================================================
def run_infer(torch, np, timm, model_name, ckpt_path, n_ckpt_classes, items,
              batch_size, workers, device):
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image

    model = build_model(timm, torch, model_name, n_ckpt_classes,
                        infer_num_classes(torch, ckpt_path)[2]).to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 256 / 224)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    bad = []

    class DS(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            p, lab, gk = self.items[i]
            try:
                img = Image.open(cache_of(p)).convert("RGB")
                return tf(img), lab
            except Exception as e:
                bad.append((str(p), type(e).__name__))
                return torch.zeros((3, IMG_SIZE, IMG_SIZE)), lab

    loader = DataLoader(DS(items), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)

    logits_all = []
    t0 = time.time()
    with torch.no_grad():
        for bi, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            try:
                from torch.amp import autocast as _ac
                with _ac("cuda", enabled=True):
                    out = model(images)
            except Exception:
                out = model(images)
            logits_all.append(out.float().cpu().numpy())
            if (bi + 1) % 20 == 0:
                log("  batch %d/%d (%.0fs)" % (bi + 1, len(loader), time.time() - t0))
    logits = np.concatenate(logits_all, axis=0)
    if bad:
        log("  [警告] %d 张读取失败（已用黑图替代）：%s" % (len(bad), bad[:3]))
    return logits, bad


def softmax(np, x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# ==============================================================================
# 主流程
# ==============================================================================
def do_one(torch, np, timm, args, train_domain, test_domain, model_name):
    tag = "%s2%s_%s" % (train_domain, test_domain, model_name)
    ckpt = resolve_ckpt(train_domain, model_name)
    if not ckpt.is_file():
        log("[跳过] 权重不存在：%s" % ckpt)
        return None

    log("")
    log("=" * 84)
    log("  %s  →  %s   [%s]   %s" % (train_domain, test_domain, model_name, now()))
    log("=" * 84)

    n_ckpt, head_key, _ = infer_num_classes(torch, ckpt)
    log("  权重 %s" % ckpt)
    log("  分类头 %s = %d 类" % (head_key, n_ckpt))
    if n_ckpt not in (N28, N_META):
        log("  [错误] 分类头既不是 26 也不是 27，无法与标签空间对齐。")
        return None

    # 测试集
    if test_domain == "meta":
        items = build_meta_test("test")
        log("  元数据集 test：%d 张 / %d 个体" % (len(items), len(set(i[2] for i in items))))
    elif test_domain == "inat":
        items = build_inat_test("test")
        log("  inat test：%d 张 / %d 观测" % (len(items), len(set(i[2] for i in items))))
    else:
        log("  [错误] 未知 test-domain")
        return None

    if not items:
        log("  [错误] 测试集为空")
        return None
    miss = [str(p) for p, _, _ in items[:200] if not Path(p).is_file()]
    if miss:
        log("  [警告] 前 200 张里有 %d 张不存在，例如 %s" % (len(miss), miss[:3]))

    logits, bad = run_infer(torch, np, timm, model_name, ckpt, n_ckpt, items,
                            args.batch_size, args.workers, args.device_obj)
    y_true29 = np.asarray([it[1] for it in items], dtype=np.int64)
    groups = [it[2] for it in items]

    # ---- 原始（不屏蔽）口径：只有 ckpt 类别数与标签空间一致时才有意义 ----
    diag = {}
    if n_ckpt == N_META:
        pred29 = logits.argmax(axis=1)
        diag["acc_29_raw"] = float((pred29 == y_true29).mean())
        diag["n_pred_douzhao"] = int((pred29 == EXCLUDE_IDX).sum())
        diag["rate_pred_douzhao"] = float(diag["n_pred_douzhao"] / len(pred29))
        log("  [诊断] 不屏蔽时的 Acc(27类) = %.4f" % diag["acc_29_raw"])
        log("  [诊断] 被判为冬瓜(410)的比例 = %.2f%%（%d 张）"
            % (diag["rate_pred_douzhao"] * 100, diag["n_pred_douzhao"]))
    else:
        diag["acc_29_raw"] = None
        diag["n_pred_douzhao"] = None
        diag["rate_pred_douzhao"] = None

    # ---- 决定参与评估的样本与类别空间 ----
    # 统一用 keep_idx，避免「过滤冬瓜后 predictions 表索引错位」
    if n_ckpt == N_META and not args.no_mask:
        keep_idx = np.where(y_true29 != EXCLUDE_IDX)[0]
        logits_use = logits[keep_idx][:, IDX28_TO_IDX29]
        y_use = np.asarray([IDX29_TO_IDX28[int(y_true29[i])] for i in keep_idx], dtype=np.int64)
        labels = META_CODES_28
        log("  [口径] 屏蔽冬瓜列；剔除真值为冬瓜的 %d 张，剩 %d 张参与 26 类评估"
            % (len(y_true29) - len(keep_idx), len(keep_idx)))
    elif n_ckpt == N_META and args.no_mask:
        keep_idx = np.arange(len(y_true29))
        logits_use = logits
        y_use = y_true29
        labels = TARGET_SPECIES_29
        log("  [口径] --no-mask：保留 27 类，与 27 类真值直接比较")
    else:  # 权重已是 26 类；实验4（inat→元）仍会遇到冬瓜真值，必须剔除
        keep_idx = np.where(y_true29 != EXCLUDE_IDX)[0]
        logits_use = logits[keep_idx]
        y_use = np.asarray([IDX29_TO_IDX28[int(y_true29[i])] for i in keep_idx], dtype=np.int64)
        labels = META_CODES_28
        if len(keep_idx) != len(y_true29):
            log("  [口径] 权重为 26 类，剔除真值为冬瓜的 %d 张" % (len(y_true29) - len(keep_idx)))

    groups_use = [groups[i] for i in keep_idx]
    prob_use = softmax(np, logits_use)
    pred_use = logits_use.argmax(axis=1)
    n_cls = logits_use.shape[1]
    m = calc_metrics(np, y_use, pred_use, prob_use, groups_use, n_cls)

    log("")
    log("  ★ %d 类口径：Acc %.4f | Macro-F1 %.4f | 平衡Acc %.4f | Top3 %.4f"
        % (n_cls, m["acc"], m["macro_f1"], m["bacc"], m["top3"]))
    if m["n_group"]:
        unit = "个体" if test_domain == "meta" else "观测"
        log("    组级（%s）Acc %.4f（%d 个）" % (unit, m["group_acc"], m["n_group"]))
    log("    测试 %d 张" % m["n_img"])

    # 预测分布（看 mode collapse）
    cnt = Counter(pred_use.tolist())
    log("  [诊断] 预测分布 Top8：")
    for c, v in cnt.most_common(8):
        log("      %-4s %5d 张  %5.1f%%" % (labels[c], v, v / len(pred_use) * 100))
    diag["pred_dist_top8"] = [[labels[c], int(v)] for c, v in cnt.most_common(8)]
    diag["n_pred_classes"] = len(cnt)
    log("  [诊断] 实际用到的预测类数：%d / %d" % (len(cnt), n_cls))

    # 最差 5 类（按 Recall）
    worst = sorted([x for x in m["per_class"] if x[4] > 0], key=lambda x: x[2])[:5]
    log("  [诊断] 召回最差 5 类：")
    for c, p, r, f1, sup in worst:
        log("      %-4s Recall %.3f  F1 %.3f  (n=%d)" % (labels[c], r, f1, sup))

    # ---- 落盘 ----
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": tag, "train_domain": train_domain, "test_domain": test_domain,
        "model": model_name, "ckpt": str(ckpt), "ckpt_num_classes": n_ckpt,
        "n_classes_eval": n_cls, "mask_excluded": (not args.no_mask),
        "n_test_img": m["n_img"],
        "acc": m["acc"], "macro_f1": m["macro_f1"], "bacc": m["bacc"], "top3": m["top3"],
        "group_acc": m["group_acc"], "n_group": m["n_group"],
        "diagnostics": diag,
        "per_class": m["per_class"],
        "run_at": now(),
    }
    with open(SAVE_DIR / ("metrics_%s.json" % tag), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    with open(SAVE_DIR / ("per_class_%s.csv" % tag), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class_index", "class_code", "Precision", "Recall", "F1", "支持数"])
        for c, p, r, f1, sup in m["per_class"]:
            w.writerow([c, labels[c], round(p, 4), round(r, 4), round(f1, 4), sup])

    # 逐张预测（用 keep_idx 回指原 items，避免过滤后错位）
    with open(SAVE_DIR / ("predictions_%s.csv" % tag), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true_code", "pred_code", "confidence", "correct", "group"])
        for k, src in enumerate(keep_idx):
            p, _, gk = items[int(src)]
            w.writerow([str(p), labels[int(y_use[k])], labels[int(pred_use[k])],
                        round(float(prob_use[k, pred_use[k]]), 4),
                        int(pred_use[k] == y_use[k]), gk])

    # 混淆矩阵
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_use, pred_use):
        cm[int(t), int(p)] += 1
    with open(SAVE_DIR / ("confusion_%s.csv" % tag), "w",
              encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["真实\\预测"] + labels)
        for i, row in enumerate(cm):
            w.writerow([labels[i]] + [int(v) for v in row])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=False, cmap="Blues",
                    xticklabels=labels, yticklabels=labels)
        plt.title("%s  ->  %s   (%s)   Acc %.4f" % (train_domain, test_domain, model_name, m["acc"]))
        plt.ylabel("True"); plt.xlabel("Predicted")
        plt.xticks(rotation=90); plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(SAVE_DIR / ("confusion_%s.png" % tag), dpi=200)
        plt.close()
        log("  已保存 confusion_%s.png" % tag)
    except Exception as e:
        log("  [警告] 画图失败：%s: %s" % (type(e).__name__, e))

    return payload


def append_summary(payloads):
    if not payloads:
        return
    p = SAVE_DIR / "cross_domain_summary.csv"
    old = []
    if p.is_file():
        with open(p, "r", encoding="utf-8-sig", newline="") as fh:
            old = list(csv.DictReader(fh))
    keys = ["tag", "train_domain", "test_domain", "model", "n_test_img",
            "acc", "macro_f1", "bacc", "top3", "group_acc", "n_group"]
    rows = {r["tag"]: r for r in old}
    for d in payloads:
        rows[d["tag"]] = {k: d.get(k) for k in keys}
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows.values():
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    log("")
    log("汇总已更新：%s" % p)


def do_check(args):
    log("")
    log("=" * 78)
    log("体检")
    log("=" * 78)
    problems = []

    log("[1] 目录")
    for name, p in (("元数据集", META_DIR), ("inat", INAT_DIR),
                    ("inat manifest", INAT_MANIFEST), ("元数据集结果", META_RESULT)):
        ok = p.exists()
        log("    %-14s %s  %s" % (name, "OK " if ok else "缺失", p))
        if not ok:
            problems.append("缺失 %s" % p)

    log("")
    log("[2] 权重")
    for dom in ("meta", "inat", "merged"):
        for model in ("resnet50", "convnext_base"):
            ck = resolve_ckpt(dom, model)
            log("    %-7s %-14s %s" % (dom, model, "存在" if ck.is_file() else "—"))
    ck = resolve_ckpt("meta", args.model)
    if not ck.is_file():
        problems.append("元数据集权重不存在：%s" % ck)
    else:
        try:
            import torch
            n, key, _ = infer_num_classes(torch, ck)
            log("    元数据集 %s：分类头 %s = %d 类" % (args.model, key, n))
            if n != N_META:
                problems.append("元数据集权重应为 27 类，实际 %d" % n)
        except Exception as e:
            log("    [警告] 无法读取权重：%s: %s" % (type(e).__name__, e))

    log("")
    log("[3] 测试集")
    try:
        mt = build_meta_test("test")
        log("    元 test：%d 张 / %d 个体" % (len(mt), len(set(i[2] for i in mt))))
    except Exception as e:
        log("    元 test 构建失败：%s: %s" % (type(e).__name__, e))
        problems.append("元 test 构建失败")
        mt = []
    try:
        it = build_inat_test("test")
        log("    inat test：%d 张 / %d 观测" % (len(it), len(set(i[2] for i in it))))
    except Exception as e:
        log("    inat test 构建失败：%s: %s" % (type(e).__name__, e))
        problems.append("inat test 构建失败")
        it = []

    log("")
    log("[4] 文件抽样")
    import random as _r
    rg = _r.Random(0)
    for name, items in (("元", mt), ("inat", it)):
        if not items:
            continue
        pick = rg.sample(items, min(120, len(items)))
        bad = [str(p) for p, _, _ in pick if not Path(p).is_file()]
        log("    %-5s 抽 %d 张，缺失 %d" % (name, len(pick), len(bad)))
        if bad:
            problems.append("%s 抽样缺失 %d 张" % (name, len(bad)))

    log("")
    log("[5] 类别映射")
    log("    27 类顺序：%s" % ",".join(TARGET_SPECIES_29))
    log("    冬瓜在 27 类中的索引：%d（屏蔽后 26 类）" % EXCLUDE_IDX)
    log("    26 类顺序：%s" % ",".join(META_CODES_28))

    log("")
    log("=" * 78)
    if problems:
        log("体检未通过：")
        for p in problems:
            log("  - %s" % p)
    else:
        log("体检通过。")
        log("下一步建议先跑 --self-check，确认元->元能复现实验一的 Acc。")
    log("=" * 78)
    return not problems


def main():
    global SAVE_DIR
    ap = argparse.ArgumentParser(description="跨域推理：实验3/4/5（不训练）")
    ap.add_argument("--train-domain", default="meta", choices=["meta", "inat", "merged"])
    ap.add_argument("--test-domain", default="inat", choices=["meta", "inat"])
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-dir", default=str(SAVE_DIR))
    ap.add_argument("--check", action="store_true", help="只体检")
    ap.add_argument("--self-check", action="store_true",
                    help="用同一权重在源域 test 上复现，验证流程正确")
    ap.add_argument("--eval-source", action="store_true",
                    help="额外评估源域 test，直接给出断崖幅度")
    ap.add_argument("--no-mask", action="store_true",
                    help="不屏蔽冬瓜列，保持 27 类（只用于 self-check）")
    args = ap.parse_args()

    SAVE_DIR = Path(args.save_dir)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    if args.check:
        ok = do_check(args)
        return 0 if ok else 1

    try:
        import torch
        import numpy as np
        import timm
    except Exception as e:
        log("[错误] 无法导入训练依赖：%s: %s" % (type(e).__name__, e))
        log("提示：请用你终端里带 CUDA 的 python 运行。")
        return 1

    if torch.cuda.is_available():
        args.device_obj = torch.device(args.device)
    else:
        log("[警告] 看不到 GPU，改用 CPU（会很慢）")
        args.device_obj = torch.device("cpu")
    log("设备 %s | torch %s | timm %s" % (args.device_obj, torch.__version__, timm.__version__))

    payloads = []

    if args.self_check:
        log("")
        log("#" * 78)
        log("# 自检：元 -> 元，应精确复现实验一该模型在测试集上的 Acc")
        log("#" * 78)
        saved = args.no_mask
        args.no_mask = True          # 自检必须 27 类对 27 类
        try:
            d = do_one(torch, np, timm, args, "meta", "meta", args.model)
        finally:
            args.no_mask = saved
        if d:
            ref = 0.9708321418358593
            _mf = META_RESULT / ("metrics_%s.json" % args.model)
            if _mf.exists():
                try:
                    ref = float(json.loads(_mf.read_text(encoding="utf-8"))["acc"])
                except Exception:
                    pass
            delta = abs(d["acc"] - ref)
            log("")
            log("  自检结果：本次 %.6f / 基准 %.6f / 差值 %.6f" % (d["acc"], ref, delta))
            if delta < 1e-6:
                log("  ✓ 完全一致，流程正确，跨域结果可信。")
            elif delta < 0.002:
                log("  ~ 差值 %.4f，属于 cudnn/AMP 数值噪声，可接受。" % delta)
            else:
                log("  ✗ 差值过大，先查预处理与类别顺序，再跑跨域。")
            payloads.append(d)

    else:
        d = do_one(torch, np, timm, args, args.train_domain, args.test_domain, args.model)
        if d:
            payloads.append(d)
        if args.eval_source and args.train_domain == args.test_domain:
            pass
        elif args.eval_source:
            d2 = do_one(torch, np, timm, args, args.train_domain, args.train_domain, args.model)
            if d2:
                payloads.append(d2)
                gap = (d2["acc"] - d["acc"]) * 100
                log("")
                log("=" * 78)
                log("  跨域断崖：源域 Acc %.4f → 目标域 Acc %.4f，掉 %.1f 个百分点"
                    % (d2["acc"], d["acc"], gap))
                log("=" * 78)

    append_summary(payloads)
    log("")
    log("完成：%s" % now())
    return 0


if __name__ == "__main__":
    sys.exit(main())
