# -*- coding: utf-8 -*-
"""四模型基准测试：单进程顺序训练（基于最初版代码，只改划分与指标口径）

与最初版 run_full_benchmark.py 的差异只有 3 处，训练逻辑完全不动：
  1) split_by_individual()  ->  stratified_split()
     按物种分层：每类单独 shuffle，保证测试集 >= 2 个个体、验证集 >= 2 个个体
  2) Macro-F1 显式按 27 类计算（缺席类记 0），同时输出「实际出现类」口径
  3) 补充逐类指标、个体级准确率 + bootstrap 95% CI、四模型个体级配对检验（McNemar）

训练部分与最初版逐行一致：AdamW(5e-4)、20 轮、batch 64、类别平衡权重、
AMP 混合精度、按验证集 macro-F1 保存最优权重、RandomResizedCrop(224) 等。

用法：
    python run_full_benchmark.py                    # 四个模型依次跑（单卡约 30 小时）
    python run_full_benchmark.py --models resnet50  # 只跑一个
    python run_full_benchmark.py --epochs 1 --models resnet50   # 冒烟测试
    python run_full_benchmark.py --split-only       # 只打印划分，不训练（不需要 GPU）
    python run_full_benchmark.py --summary-only     # 只重新汇总已有结果
已经跑完（存在 metrics_*.json）的模型会自动跳过，中断后直接重跑即可续上。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CURATED, CACHE, RESULTS_CURATED  # noqa: E402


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

# ============================== 配置区（与最初版一致） ==============================
META_DIR = Path(CURATED)
CACHE_DIR = Path(CACHE) / "meta1024"


def cache_of(p):
    """元域图片优先走 1024px 缓存；缓存缺失时自动回退原图。"""
    try:
        rel = Path(p).relative_to(META_DIR)
    except ValueError:
        return p
    cand = CACHE_DIR / rel.with_suffix(".jpg")
    return cand if cand.is_file() else p

SAVE_DIR = Path(RESULTS_CURATED)

# 2026-11-24：删除 412 南瓜 / 413 西葫芦（两域同时删），元域由 29 类降为 27 类。
# 410 冬瓜保留（元域独有，跨域评估时屏蔽）。
#
# 划分：27 个有效码按 SPLIT_ORDER 顺序逐个 shuffle 个体，再切 8:1:1。
# 不再为已删两类做随机数占位，划分与 run_cross_domain.py / run_merged_seed.py 完全一致。
SPLIT_ORDER = [
    "301", "302", "303", "304", "306", "308", "311", "313", "315",
    "316", "317", "401", "403", "404", "407", "408", "409", "410",
    "411", "412", "413", "415", "416", "418", "501", "502", "503", "504", "505",
]
EXCLUDED_CODES = {"412", "413"}           # 已剔除：南瓜、西葫芦（仅苗期）
TARGET_SPECIES = [c for c in SPLIT_ORDER if c not in EXCLUDED_CODES]
MODELS = ["resnet50", "convnext_base", "vit_small_patch16_224", "swin_tiny_patch4_window7_224"]

NUM_EPOCHS = 20
BATCH_SIZE = 64
LR = 5e-4
SEED = 42

# 分层划分参数
TEST_RATIO = 0.10
VAL_RATIO = 0.10
MIN_TEST_IND = 2      # 每类测试集最少个体数
MIN_VAL_IND = 2       # 每类验证集最少个体数

IMG_EXT = (".jpg", ".jpeg")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BOOT = 1000           # 个体级 bootstrap 次数

# ==============================================================================

BAD_SEEN = set()


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 数据收集
# --------------------------------------------------------------------------- #
def collect_files(species_list):
    """{(物种码, 个体目录名): [图片路径...]}，另返回 {物种码: 中文名}。"""
    data = defaultdict(list)
    names = {}
    for code in species_list:
        sdirs = [p for p in META_DIR.iterdir() if p.is_dir() and p.name.startswith(code)]
        if not sdirs:
            continue
        sdir = sdirs[0]
        names[code] = sdir.name.split("_", 1)[1] if "_" in sdir.name else sdir.name
        for stage_dir in sdir.iterdir():
            if not stage_dir.is_dir():
                continue
            for ind_dir in stage_dir.iterdir():
                if not ind_dir.is_dir():
                    continue
                paths = [p for p in ind_dir.iterdir() if p.suffix.lower() in IMG_EXT]
                if paths:
                    data[(code, ind_dir.name)].extend(sorted(paths))
    return data, names


# --------------------------------------------------------------------------- #
# 划分：按物种分层（唯一改动点 1）
# --------------------------------------------------------------------------- #
def stratified_split(data, seed=SEED):
    by_cls = defaultdict(list)
    for (code, ind) in data.keys():
        by_cls[code].append(ind)

    assign = {}
    rng = random.Random(seed)
    for code in TARGET_SPECIES:
        inds = sorted(by_cls.get(code, []))      # 先排序，保证与文件系统顺序无关
        if not inds:
            continue
        rng.shuffle(inds)
        n = len(inds)
        n_test = max(MIN_TEST_IND, int(round(n * TEST_RATIO)))
        n_val = max(MIN_VAL_IND, int(round(n * VAL_RATIO)))
        floor_train = max(1, int(math.floor(n * 0.6)))   # 训练集至少保留 60%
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


def split_table(data, names, assign):
    stat = {}
    for code in TARGET_SPECIES:
        stat[code] = {"ind": [0, 0, 0], "img": [0, 0, 0]}   # train / val / test
    for (code, ind), paths in data.items():
        sp = assign[(code, ind)]
        k = {"train": 0, "val": 1, "test": 2}[sp]
        stat[code]["ind"][k] += 1
        stat[code]["img"][k] += len(paths)

    rows = []
    for code in TARGET_SPECIES:
        if code not in names:
            continue
        ind, img = stat[code]["ind"], stat[code]["img"]
        note = ""
        if ind[2] == 0:
            note = "测试集无个体！"
        elif ind[1] == 0:
            note = "验证集无个体！"
        elif min(img[2], img[1]) < 30:
            note = "小类，单样本波动大"
        rows.append([code, names[code], ind[0], ind[1], ind[2],
                     img[0], img[1], img[2], note])
    return rows


def print_split(rows):
    log("=" * 78)
    log("%-6s %-10s %8s %8s %8s %10s %10s %10s" %
        ("类别", "物种", "训练个体", "验证个体", "测试个体", "训练图片", "验证图片", "测试图片"))
    tot = [0] * 6
    for r in rows:
        log("%-6s %-10s %8d %8d %8d %10d %10d %10d %s" %
            (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], ("  <-- " + r[8]) if r[8] else ""))
        for i in range(6):
            tot[i] += r[2 + i]
    log("-" * 78)
    log("%-17s %8d %8d %8d %10d %10d %10d" %
        ("合计 %d 类" % len(rows), tot[0], tot[1], tot[2], tot[3], tot[4], tot[5]))
    empty = [r[0] for r in rows if r[4] == 0]
    log("测试集为空的类：%s" % ("无" if not empty else ",".join(empty)))
    log("=" * 78)


def write_split_csv(rows, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["类别码", "物种", "训练个体", "验证个体", "测试个体",
                    "训练图片", "验证图片", "测试图片", "备注"])
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# 指标：纯 numpy 实现，避免 sklearn 版本差异（与 v1 的 labels=range(29) 等价）
# --------------------------------------------------------------------------- #
def calc_metrics(np, y_true, y_pred, prob, ind_keys, n_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc = float((y_true == y_pred).mean())
    top3 = float(np.mean([yt in row for yt, row in zip(y_true, np.argsort(-prob, axis=1)[:, :3])]))

    per_class = []
    recalls = []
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
    macro_f1_29 = float(np.mean([x[3] for x in per_class]))
    bacc = float(np.mean(recalls)) if recalls else 0.0
    present = [x for x in per_class if x[4] > 0]
    macro_f1_present = float(np.mean([x[3] for x in present])) if present else 0.0

    # 个体级：同一托盘所有图概率取平均后 argmax
    by_ind = defaultdict(list)
    for i, k in enumerate(ind_keys):
        by_ind[k].append(i)
    ind_correct, ind_keys_sorted = [], []
    for k in sorted(by_ind):
        idx = by_ind[k]
        pred = int(prob[idx].mean(axis=0).argmax())
        true = int(y_true[idx[0]])
        ind_keys_sorted.append(k)
        ind_correct.append(1 if pred == true else 0)
    ind_correct = np.asarray(ind_correct, dtype=np.int64)
    ind_acc = float(ind_correct.mean())

    rng = np.random.RandomState(SEED)
    n = len(ind_correct)
    boots = [float(ind_correct[rng.randint(0, n, n)].mean()) for _ in range(BOOT)]
    ci_low = float(np.percentile(boots, 2.5))
    ci_high = float(np.percentile(boots, 97.5))

    return {
        "acc": acc, "bacc": bacc, "macro_f1_29": macro_f1_29,
        "macro_f1_present": macro_f1_present, "top3": top3,
        "ind_acc": ind_acc, "ind_ci_low": ci_low, "ind_ci_high": ci_high,
        "n_test_img": int(len(y_true)), "n_test_ind": int(n),
        "per_class": per_class,
        "ind_keys": ind_keys_sorted, "ind_correct": ind_correct.tolist(),
    }


def mcnemar_exact(b01, b10):
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, p))


# --------------------------------------------------------------------------- #
# 权重：先从本地 HF 缓存取，取不到才联网 / 走镜像
# --------------------------------------------------------------------------- #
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
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return timm.create_model(model_name, pretrained=True, num_classes=num_classes)


# --------------------------------------------------------------------------- #
# 训练 + 评估（与最初版一致，只多了指标落盘）
# --------------------------------------------------------------------------- #
def run_pipeline(data, assign, models, epochs, workers, force):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image
    import timm
    from sklearn.utils.class_weight import compute_class_weight
    from torch.cuda.amp import autocast, GradScaler
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("使用设备: %s | torch %s | timm %s" % (DEVICE, torch.__version__, timm.__version__))

    class_to_idx = {c: i for i, c in enumerate(TARGET_SPECIES)}
    n_classes = len(TARGET_SPECIES)

    train_files, val_files, test_files, test_ind_keys = [], [], [], []
    for (code, ind), paths in sorted(data.items()):
        sp = assign[(code, ind)]
        if sp == "train":
            train_files.extend(paths)
        elif sp == "val":
            val_files.extend(paths)
        else:
            test_files.extend(paths)
            test_ind_keys.extend(["%s_%s" % (code, ind)] * len(paths))
    log("训练 %d 张 / 验证 %d 张 / 测试 %d 张 / 测试个体 %d 个"
        % (len(train_files), len(val_files), len(test_files),
           len(set(test_ind_keys))))

    BAD_LIST = SAVE_DIR / "bad_images.txt"

    class WeedDataset(Dataset):
        def __init__(self, file_paths, transform=None):
            self.file_paths = file_paths
            self.transform = transform
            self.labels = [class_to_idx[p.parent.parent.parent.name.split("_")[0]]
                           for p in self.file_paths]

        def __len__(self):
            return len(self.file_paths)

        def __getitem__(self, idx):
            path = self.file_paths[idx]
            label = self.labels[idx]
            try:
                image = Image.open(cache_of(path)).convert("RGB")
                if self.transform:
                    image = self.transform(image)
                return image, label
            except Exception as e:
                # 坏图兜底：每张只告警一次，并记录到 bad_images.txt
                if str(path) not in BAD_SEEN:
                    BAD_SEEN.add(str(path))
                    log("[警告] 无法读取图片，已用纯黑图替代（仅提示一次）: %s | %s: %s"
                        % (path, type(e).__name__, e))
                    try:
                        with open(BAD_LIST, "a", encoding="utf-8") as fh:
                            fh.write("%s\t%s\t%s\n" % (path, type(e).__name__, e))
                    except OSError:
                        pass
                return torch.zeros((3, 224, 224), dtype=torch.float32), label

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_loader = DataLoader(WeedDataset(train_files, tf_train), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=workers, pin_memory=True,
                              drop_last=False)
    val_loader = DataLoader(WeedDataset(val_files, tf_eval), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=workers, pin_memory=True)
    test_loader = DataLoader(WeedDataset(test_files, tf_eval), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=workers, pin_memory=True)

    results = []
    for model_name in models:
        metrics_path = SAVE_DIR / ("metrics_%s.json" % model_name)
        weight_path = SAVE_DIR / ("%s_best.pth" % model_name)
        if metrics_path.is_file() and weight_path.is_file() and not force:
            log("[跳过] %s 已完成（%s 已存在，加 --force 可重跑）" % (model_name, metrics_path.name))
            results.append(json.load(open(metrics_path, encoding="utf-8")))
            continue

        t0 = time.time()
        log("")
        log("=" * 70)
        log("开始 %s  %s" % (model_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        log("=" * 70)

        model = build_model(timm, torch, model_name, n_classes).to(DEVICE)

        train_labels = train_loader.dataset.labels
        class_weights = compute_class_weight(class_weight="balanced",
                                             classes=np.arange(n_classes), y=train_labels)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float).to(DEVICE))
        optimizer = optim.AdamW(model.parameters(), lr=LR)
        scaler = GradScaler()

        history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
        best_f1, best_epoch = -1.0, 0

        for epoch in range(1, epochs + 1):
            te = time.time()
            model.train()
            running_loss, nb = 0.0, 0
            for bi, (images, labels) in enumerate(train_loader):
                images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item()
                nb += 1
                if (bi + 1) % 25 == 0:
                    log("  ep%d batch %d/%d loss %.4f (%.0fs)"
                        % (epoch, bi + 1, len(train_loader), loss.item(), time.time() - te))
            train_loss = running_loss / max(1, nb)

            model.eval()
            val_loss, vp, vl = 0.0, [], []
            with torch.no_grad(), autocast():
                for images, labels in val_loader:
                    images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                    outputs = model(images)
                    val_loss += criterion(outputs, labels).item()
                    vp.extend(outputs.argmax(1).cpu().numpy().tolist())
                    vl.extend(labels.cpu().numpy().tolist())
            val_loss /= max(1, len(val_loader))
            val_acc = float((np.asarray(vp) == np.asarray(vl)).mean())
            val_f1 = calc_metrics(np, vl, vp, np.eye(n_classes)[np.asarray(vp)],
                                  [""] * len(vl), n_classes)["macro_f1_29"]

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)

            log("ep%d/%d  train %.4f | val %.4f  acc %.4f  f1(27类) %.4f  (%.0fs)"
                % (epoch, epochs, train_loss, val_loss, val_acc, val_f1, time.time() - te))

            if val_f1 > best_f1:
                best_f1, best_epoch = val_f1, epoch
                torch.save(model.state_dict(), weight_path)
                log("  --> 已保存最优权重 (val macro-F1 %.4f)" % best_f1)

        # ---------------- 测试集评估 ----------------
        log("--> 载入最优权重（第 %d 轮，val F1 %.4f）在测试集评估 ..." % (best_epoch, best_f1))
        model.load_state_dict(torch.load(str(weight_path), map_location=DEVICE))
        model.eval()
        y_true, y_pred, prob = [], [], []
        with torch.no_grad(), autocast():
            for images, labels in test_loader:
                images = images.to(DEVICE, non_blocking=True)
                outputs = model(images)
                prob.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())
                y_pred.extend(outputs.argmax(1).cpu().numpy().tolist())
                y_true.extend(labels.numpy().tolist())
        prob = np.concatenate(prob, axis=0)

        m = calc_metrics(np, y_true, y_pred, prob, test_ind_keys, n_classes)
        m.update({"model": model_name, "best_epoch": best_epoch,
                  "n_train_img": len(train_files), "n_val_img": len(val_files),
                  "elapsed_min": round((time.time() - t0) / 60.0, 1)})
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(m, fh, ensure_ascii=False, indent=2)

        log("")
        log("★ %s 测试集：Acc %.4f | Macro-F1(27类) %.4f | 平衡Acc %.4f | Top3 %.4f | 个体级 %.4f [%.4f, %.4f]（%d 张 / %d 个体）"
            % (model_name, m["acc"], m["macro_f1_29"], m["bacc"], m["top3"],
               m["ind_acc"], m["ind_ci_low"], m["ind_ci_high"],
               m["n_test_img"], m["n_test_ind"]))

        # 逐类指标
        with open(SAVE_DIR / ("per_class_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["类别码", "物种", "Precision", "Recall", "F1", "测试图片数"])
            for c, p, r, f1, sup in m["per_class"]:
                w.writerow([TARGET_SPECIES[c], _species_name(c), round(p, 4),
                            round(r, 4), round(f1, 4), sup])

        # 个体级明细
        with open(SAVE_DIR / ("individual_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["个体", "是否正确", "图片数"])
            cnt = defaultdict(int)
            for k in test_ind_keys:
                cnt[k] += 1
            for k, c in zip(m["ind_keys"], m["ind_correct"]):
                w.writerow([k, c, cnt[k]])

        # 训练曲线
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history["epoch"], history["train_loss"], label="Train Loss")
        plt.plot(history["epoch"], history["val_loss"], label="Val Loss")
        plt.title("%s Loss" % model_name)
        plt.xlabel("Epoch")
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history["epoch"], history["val_acc"], label="Val Acc", color="green")
        plt.plot(history["epoch"], history["val_f1"], label="Val Macro-F1", color="orange")
        plt.title("%s Val Metrics" % model_name)
        plt.xlabel("Epoch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(SAVE_DIR / ("%s_curve.png" % model_name), dpi=200)
        plt.close()

        # 混淆矩阵
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        with open(SAVE_DIR / ("confusion_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["真实\\预测"] + TARGET_SPECIES)
            for i, row in enumerate(cm):
                w.writerow([TARGET_SPECIES[i]] + [int(v) for v in row])
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=False, cmap="Blues",
                    xticklabels=TARGET_SPECIES, yticklabels=TARGET_SPECIES)
        plt.title("%s Confusion Matrix (Test)" % model_name)
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(SAVE_DIR / ("%s_confusion_matrix.png" % model_name), dpi=200)
        plt.close()

        with open(SAVE_DIR / ("history_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_f1_29"])
            for i in range(len(history["epoch"])):
                w.writerow([history["epoch"][i], round(history["train_loss"][i], 6),
                            round(history["val_loss"][i], 6),
                            round(history["val_acc"][i], 6), round(history["val_f1"][i], 6)])

        log("  已保存：metrics/per_class/individual/confusion/curve/history  (%s)" % model_name)
        results.append(m)

    return results


def _species_name(c):
    """按类别码取中文名（从目录名解析，避免硬编码）。"""
    for p in META_DIR.iterdir():
        if p.is_dir() and p.name.startswith(TARGET_SPECIES[c]):
            return p.name.split("_", 1)[1] if "_" in p.name else p.name
    return TARGET_SPECIES[c]


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def write_summary():
    results = []
    for m in MODELS:
        p = SAVE_DIR / ("metrics_%s.json" % m)
        if p.is_file():
            results.append(json.load(open(p, encoding="utf-8")))
        else:
            log("[跳过] 缺少 %s" % p.name)
    if not results:
        log("没有任何 metrics_*.json，无法汇总。")
        return

    results.sort(key=lambda r: -r["acc"])
    with open(SAVE_DIR / "benchmark_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["排名", "模型", "Accuracy", "Macro-F1(27类)", "Macro-F1(实际类)",
                    "平衡准确率", "Top3", "个体级准确率", "个体级CI下限", "个体级CI上限",
                    "测试图片", "测试个体", "最优epoch", "训练图片", "验证图片", "耗时(分钟)"])
        for i, r in enumerate(results, 1):
            w.writerow([i, r["model"], round(r["acc"], 4), round(r["macro_f1_29"], 4),
                        round(r["macro_f1_present"], 4), round(r["bacc"], 4),
                        round(r["top3"], 4), round(r["ind_acc"], 4),
                        round(r["ind_ci_low"], 4), round(r["ind_ci_high"], 4),
                        r["n_test_img"], r["n_test_ind"], r["best_epoch"],
                        r["n_train_img"], r["n_val_img"], r.get("elapsed_min", "")])

    pairs = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a, b = results[i], results[j]
            if a["ind_keys"] != b["ind_keys"]:
                pairs.append([a["model"], b["model"], "", "", "", "个体列表不一致，跳过"])
                continue
            b01 = sum(1 for x, y in zip(a["ind_correct"], b["ind_correct"]) if x == 1 and y == 0)
            b10 = sum(1 for x, y in zip(a["ind_correct"], b["ind_correct"]) if x == 0 and y == 1)
            p = mcnemar_exact(b01, b10)
            pairs.append([a["model"], b["model"], b01, b10, round(p, 4),
                          "显著" if p < 0.05 else "不显著"])
    with open(SAVE_DIR / "mcnemar_pairwise.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["模型A(较好)", "模型B", "A对B错(个体)", "A错B对(个体)", "p值", "结论"])
        w.writerows(pairs)

    log("")
    log("=" * 78)
    log("汇总完成：%d 个模型" % len(results))
    for r in results:
        log("  %-28s Acc %.4f | F1(27) %.4f | 个体级 %.4f [%.4f, %.4f]"
            % (r["model"], r["acc"], r["macro_f1_29"], r["ind_acc"],
               r["ind_ci_low"], r["ind_ci_high"]))
    log("结果目录：%s" % SAVE_DIR)
    log("=" * 78)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="逗号分隔，只跑指定模型")
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker 数")
    ap.add_argument("--force", action="store_true", help="已有结果也重跑")
    ap.add_argument("--split-only", action="store_true", help="只打印划分，不训练")
    ap.add_argument("--summary-only", action="store_true", help="只重新汇总")
    args = ap.parse_args()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    if args.summary_only:
        write_summary()
        return

    log("数据目录：%s" % META_DIR)
    data, names = collect_files(TARGET_SPECIES)
    assign = stratified_split(data)
    rows = split_table(data, names, assign)
    print_split(rows)
    write_split_csv(rows, SAVE_DIR / "split_check_by_class.csv")
    log("划分已写入 %s" % (SAVE_DIR / "split_check_by_class.csv"))

    if args.split_only:
        return

    models = [m for m in (args.models.split(",") if args.models else MODELS) if m]
    try:
        run_pipeline(data, assign, models, args.epochs, args.workers, args.force)
    except Exception:
        log("训练中断：")
        traceback.print_exc()
        raise
    write_summary()


if __name__ == "__main__":
    main()
