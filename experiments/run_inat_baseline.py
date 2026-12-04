# -*- coding: utf-8 -*-
"""实验2：iNat 生态域域内基线（26 类，已删 412 南瓜/413 西葫芦）

训练/测试均来自「筛选完成的 inaturlist」，沿用清单里已有的 train/val/test 划分
（按 0.5° 地理网格分组构建，31,203 / 4,014 / 4,007）。

评测协议与「元数据集基准模型测试」逐项对齐，方便两域数字直接比较：
  - 分类头 26 类，类别索引按 物种码 排序（与元数据集同一顺序）
  - 训练增广：RandomResizedCrop(224) + 水平翻转 + ColorJitter(0.2)
  - 评估：Resize(256) + CenterCrop(224)，ImageNet 归一化
  - AdamW(5e-4, wd 0.01)、batch 64、20 epoch、平衡类别权重、AMP
  - 按验证集 macro-F1 保存最优权重，最后在测试集评估

用法：
    python run_inat_baseline.py --check                  # 只体检，不训练（无需 GPU）
    python run_inat_baseline.py --split-only             # 只打印各类划分
    python run_inat_baseline.py --models resnet50 --epochs 1 --max-batches 30   # 冒烟
    python run_inat_baseline.py                          # 默认跑 resnet50 + convnext_base
    python run_inat_baseline.py --models resnet50 --device cuda:0               # 多卡并行
已有 metrics_*.json 的模型会自动跳过，中断后直接重跑即可续上。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import INAT_CLEAN, CURATED, RESULTS_INAT  # noqa: E402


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

# ============================== 配置区 ==============================
DATA_ROOT = Path(INAT_CLEAN)
MANIFEST = DATA_ROOT / "_meta" / "Dataset_split_manifest.csv"
# 仅用于取「物种码 -> 中文名」的固定顺序，让类别索引和元数据集完全一致
CODE_DIR = Path(CURATED)
SAVE_DIR = Path(RESULTS_INAT)

MODELS = ["resnet50", "convnext_base"]
NUM_EPOCHS = 20
BATCH_SIZE = 64
LR = 5e-4
WEIGHT_DECAY = 0.01
SEED = 42
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SPLITS = ("train", "val", "test")
# ===================================================================

BAD_SEEN = set()


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 类别顺序：从元数据集目录解析 物种码 -> 中文名
# --------------------------------------------------------------------------- #
def load_code_map():
    code2cn, cn2code = {}, {}
    if not CODE_DIR.is_dir():
        return code2cn, cn2code
    for p in sorted(CODE_DIR.iterdir()):
        if not p.is_dir() or "_" not in p.name:
            continue
        code, cn = p.name.split("_", 1)
        if not code.isdigit():
            continue
        code2cn[code] = cn
        cn2code[cn] = code
    return code2cn, cn2code


# --------------------------------------------------------------------------- #
# 读清单
# --------------------------------------------------------------------------- #
# 2026-11-24：412 南瓜 / 413 西葫芦 已从两域删除，清单里这些行必须跳过，
# 否则 build_classes 会把它们当成「未知类」排到末尾，导致类别索引错位。
DELETED_CN = {"南瓜", "西葫芦"}
DELETED_CODE = {"412", "413"}


def read_manifest(path=MANIFEST):
    if not path.is_file():
        raise SystemExit("清单不存在：%s" % path)
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            p = (r.get("image_path") or "").strip()
            cn = (r.get("chinese_name") or "").strip()
            sp = (r.get("split") or "").strip().lower()
            if not p or not cn:
                continue
            if cn in DELETED_CN:          # 已删除的物种
                continue
            rows.append({
                "path": DATA_ROOT / p,
                "cn": cn,
                "split": sp,
                "grid": (r.get("grid_cell") or "").strip(),
                "photo_id": (r.get("inat_photo_id") or "").strip(),
                "species": (r.get("species_name") or "").strip(),
            })
    return rows


def build_classes(rows, code2cn, cn2code):
    present = sorted({r["cn"] for r in rows})
    # 先按物种码排序（与元数据集一致），解析不到的排最后
    known = sorted([c for c in present if c in cn2code], key=lambda c: cn2code[c])
    unknown = sorted([c for c in present if c not in cn2code])
    return known + unknown, {c: i for i, c in enumerate(known + unknown)}


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
def cmd_check(rows, classes, cls2idx, cn2code):
    log("=" * 78)
    log("实验2 体检：iNat 生态域域内基线")
    log("=" * 78)
    log("数据根目录：%s" % DATA_ROOT)
    log("清单文件  ：%s" % MANIFEST)

    # 环境
    try:
        import torch
        log("torch     ：%s | cuda 可用 %s | 设备数 %s"
            % (torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()))
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                log("  gpu%d：%s" % (i, torch.cuda.get_device_name(i)))
    except Exception as e:
        log("torch     ：不可用（%s: %s）" % (type(e).__name__, e))
    try:
        import timm
        log("timm      ：%s" % timm.__version__)
    except Exception as e:
        log("timm      ：不可用（%s: %s）" % (type(e).__name__, e))

    # 样本量
    log("")
    log("清单行数  ：%d" % len(rows))
    cnt_split = Counter(r["split"] for r in rows)
    for s in SPLITS:
        log("  %-5s %6d 张" % (s, cnt_split.get(s, 0)))
    bad_split = [s for s in cnt_split if s not in SPLITS]
    if bad_split:
        log("  [警告] 出现未知 split 值：%s" % bad_split)

    log("类别数    ：%d" % len(classes))
    log("类别顺序  ：%s" % ", ".join("%d:%s" % (i, c) for i, c in enumerate(classes)))

    # 文件存在性
    missing = [r for r in rows if not r["path"].is_file()]
    log("文件缺失  ：%d" % len(missing))
    for r in missing[:5]:
        log("  %s" % r["path"])

    # 重复
    dup_path = [p for p, c in Counter(str(r["path"]) for r in rows).items() if c > 1]
    log("重复路径  ：%d" % len(dup_path))

    # 每类分布
    log("")
    log("%-4s %-10s %7s %7s %7s %8s" % ("码", "物种", "train", "val", "test", "合计"))
    log("-" * 52)
    empty_cls = []
    for c in classes:
        n = [sum(1 for r in rows if r["cn"] == c and r["split"] == s) for s in SPLITS]
        if min(n) == 0:
            empty_cls.append(c)
        log("%-4s %-10s %7d %7d %7d %8d"
            % (cn2code.get(c, "-"), c, n[0], n[1], n[2], sum(n)))
    log("-" * 52)
    if empty_cls:
        log("[警告] 以下类别某个划分集为空：%s" % ", ".join(empty_cls))

    # 地理网格泄露自检（本文最重要的划分约束）
    grid_sets = {}
    leak = []
    for s in SPLITS:
        grid_sets[s] = {(r["cn"], r["grid"]) for r in rows if r["split"] == s}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = grid_sets[a] & grid_sets[b]
        if inter:
            leak.append("%s∩%s=%d" % (a, b, len(inter)))
    log("")
    log("网格泄露自检（同物种同网格不应跨划分）：%s"
        % ("通过，0 交集" if not leak else "失败 " + ", ".join(leak)))
    log("网格总数  ：%d" % len({r["grid"] for r in rows}))

    # 抽查图片可读性
    try:
        from PIL import Image
        sample = random.Random(0).sample(rows, min(200, len(rows)))
        bad = 0
        sizes = []
        for r in sample:
            try:
                with Image.open(r["path"]) as im:
                    im.verify()
                with Image.open(r["path"]) as im:
                    sizes.append(im.size)
            except Exception:
                bad += 1
        log("抽查 200 张：损坏 %d 张" % bad)
        if sizes:
            w = [s[0] for s in sizes]
            h = [s[1] for s in sizes]
            log("尺寸范围  ：宽 %d~%d，高 %d~%d" % (min(w), max(w), min(h), max(h)))
    except Exception as e:
        log("图片抽查跳过：%s: %s" % (type(e).__name__, e))

    total_mb = sum(r["path"].stat().st_size for r in rows if r["path"].is_file()) / 1024 ** 2
    log("图片总体积：%.1f MB" % total_mb)
    log("")
    ok = not missing and not dup_path and not empty_cls and not leak and not bad_split
    log("体检结论  ：%s" % ("通过，可以开跑" if ok else "有问题，先处理上面的警告"))
    log("=" * 78)
    return ok


# --------------------------------------------------------------------------- #
# 划分打印
# --------------------------------------------------------------------------- #
def cmd_split(rows, classes, cn2code):
    log("%-4s %-10s %7s %7s %7s %8s" % ("码", "物种", "train", "val", "test", "合计"))
    log("-" * 52)
    tot = [0, 0, 0]
    for c in classes:
        n = [sum(1 for r in rows if r["cn"] == c and r["split"] == s) for s in SPLITS]
        for i in range(3):
            tot[i] += n[i]
        log("%-4s %-10s %7d %7d %7d %8d"
            % (cn2code.get(c, "-"), c, n[0], n[1], n[2], sum(n)))
    log("-" * 52)
    log("%-15s %7d %7d %7d %8d"
        % ("合计 %d 类" % len(classes), tot[0], tot[1], tot[2], sum(tot)))


# --------------------------------------------------------------------------- #
# 指标（纯 numpy，口径与元数据集基准一致）
# --------------------------------------------------------------------------- #
def calc_metrics(np, y_true, y_pred, prob, n_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    acc = float((y_true == y_pred).mean())
    k = min(3, prob.shape[1])
    top3 = float(np.mean([yt in row for yt, row in zip(y_true, np.argsort(-prob, axis=1)[:, :k])]))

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
    return {"acc": acc, "bacc": bacc, "macro_f1": macro_f1, "top3": top3,
            "n_test_img": int(len(y_true)), "per_class": per_class}


def mcnemar_exact(b01, b10):
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)))


# --------------------------------------------------------------------------- #
# 权重：优先本地 HF 缓存，其次 hf-mirror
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
    log("  本地缓存未命中，尝试 hf-mirror 取权重 ...")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    return timm.create_model(model_name, pretrained=True, num_classes=num_classes)


# --------------------------------------------------------------------------- #
# 训练 + 评估
# --------------------------------------------------------------------------- #
def run_pipeline(rows, classes, cls2idx, cn2code, models, args):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from PIL import Image, ImageOps
    import timm
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

    if args.device:
        DEVICE = torch.device(args.device)
    else:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEVICE.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("指定了 %s 但当前环境看不到 GPU" % DEVICE)
    log("使用设备: %s | torch %s | timm %s" % (DEVICE, torch.__version__, timm.__version__))

    n_classes = len(classes)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    log("训练 %d 张 / 验证 %d 张 / 测试 %d 张 / %d 类"
        % (len(train_rows), len(val_rows), len(test_rows), n_classes))

    BAD_LIST = args.save_dir / "bad_images.txt"

    class WeedDataset(Dataset):
        def __init__(self, items, transform=None):
            self.items = items
            self.labels = [cls2idx[r["cn"]] for r in items]
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            path = self.items[idx]["path"]
            label = self.labels[idx]
            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                if self.transform:
                    im = self.transform(im)
                return im, label
            except Exception as e:
                if str(path) not in BAD_SEEN:
                    BAD_SEEN.add(str(path))
                    log("[警告] 无法读取图片，用纯黑图替代：%s | %s: %s"
                        % (path, type(e).__name__, e))
                    try:
                        with open(BAD_LIST, "a", encoding="utf-8") as fh:
                            fh.write("%s\t%s\t%s\n" % (path, type(e).__name__, e))
                    except OSError:
                        pass
                return torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.float32), label

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(args.rrc_min_scale, 1.0)),
        transforms.RandomHorizontalFlip(),
        *([transforms.RandomRotation(args.rotation)] if args.rotation else []),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    dl_kw = dict(num_workers=args.workers, pin_memory=(DEVICE.type == "cuda"))
    if args.workers > 0:
        dl_kw.update(persistent_workers=True, prefetch_factor=2)

    train_loader = DataLoader(WeedDataset(train_rows, tf_train), batch_size=args.batch_size,
                              shuffle=True, drop_last=False, **dl_kw)
    val_loader = DataLoader(WeedDataset(val_rows, tf_eval), batch_size=args.batch_size,
                            shuffle=False, **dl_kw)
    test_loader = DataLoader(WeedDataset(test_rows, tf_eval), batch_size=args.batch_size,
                             shuffle=False, **dl_kw)

    # AMP 兼容 torch 1.x / 2.4+
    use_amp = bool(args.amp) and DEVICE.type == "cuda"
    try:
        amp_ctx = lambda: torch.amp.autocast(DEVICE.type, enabled=use_amp)
        scaler = torch.amp.GradScaler(DEVICE.type, enabled=use_amp)
    except AttributeError:
        amp_ctx = lambda: torch.cuda.amp.autocast(enabled=use_amp)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    results = []
    for model_name in models:
        metrics_path = args.save_dir / ("metrics_%s.json" % model_name)
        weight_path = args.save_dir / ("%s_best.pth" % model_name)
        if metrics_path.is_file() and weight_path.is_file() and not args.force:
            log("[跳过] %s 已完成（%s 已存在，加 --force 可重跑）"
                % (model_name, metrics_path.name))
            results.append(json.load(open(metrics_path, encoding="utf-8")))
            continue

        t0 = time.time()
        log("")
        log("=" * 70)
        log("开始 %s  %s" % (model_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        log("=" * 70)

        model = build_model(timm, torch, model_name, n_classes).to(DEVICE)

        if args.class_weights:
            cnt = np.bincount(np.asarray(train_loader.dataset.labels, dtype=np.int64),
                              minlength=n_classes).astype(np.float64)
            w = cnt.sum() / (n_classes * np.maximum(cnt, 1.0))
            log("  类别权重开启：最大/最小 %.2f" % (w.max() / max(w.min(), 1e-12)))
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float).to(DEVICE))
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        if args.scheduler == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        else:
            scheduler = None

        history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "lr": []}
        best_f1, best_epoch = -1.0, 0

        for epoch in range(1, args.epochs + 1):
            te = time.time()
            model.train()
            running_loss, nb = 0.0, 0
            for bi, (images, labels) in enumerate(train_loader):
                images = images.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item()
                nb += 1
                if (bi + 1) % 50 == 0:
                    log("  ep%d batch %d/%d loss %.4f (%.0fs)"
                        % (epoch, bi + 1, len(train_loader), loss.item(), time.time() - te))
                if args.max_batches and (bi + 1) >= args.max_batches:
                    log("  [冒烟] 已跑满 --max-batches %d，提前结束本轮" % args.max_batches)
                    break
            train_loss = running_loss / max(1, nb)

            model.eval()
            val_loss, vp, vl, nvb = 0.0, [], [], 0
            with torch.no_grad():
                for bi, (images, labels) in enumerate(val_loader):
                    images = images.to(DEVICE, non_blocking=True)
                    labels = labels.to(DEVICE, non_blocking=True)
                    with amp_ctx():
                        outputs = model(images)
                        val_loss += criterion(outputs, labels).item()
                    nvb += 1
                    vp.extend(outputs.argmax(1).cpu().numpy().tolist())
                    vl.extend(labels.cpu().numpy().tolist())
                    if args.max_batches and (bi + 1) >= args.max_batches:
                        break
            val_loss /= max(1, nvb)
            val_acc = float((np.asarray(vp) == np.asarray(vl)).mean())
            val_f1 = calc_metrics(np, vl, vp, np.eye(n_classes)[np.asarray(vp)], n_classes)["macro_f1"]

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)
            history["lr"].append(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                scheduler.step()

            log("ep%d/%d  train %.4f | val %.4f  acc %.4f  f1(%d类) %.4f  (%.0fs)"
                % (epoch, args.epochs, train_loss, val_loss, val_acc, n_classes, val_f1,
                   time.time() - te))

            if val_f1 > best_f1:
                best_f1, best_epoch = val_f1, epoch
                torch.save(model.state_dict(), weight_path)
                log("  --> 已保存最优权重 (val macro-F1 %.4f)" % best_f1)

        log("--> 载入最优权重（第 %d 轮，val F1 %.4f）在测试集评估 ..." % (best_epoch, best_f1))
        model.load_state_dict(torch.load(str(weight_path), map_location=DEVICE))
        model.eval()
        y_true, y_pred, prob = [], [], []
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(DEVICE, non_blocking=True)
                with amp_ctx():
                    outputs = model(images)
                prob.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())
                y_pred.extend(outputs.argmax(1).cpu().numpy().tolist())
                y_true.extend(labels.numpy().tolist())
        prob = np.concatenate(prob, axis=0)

        m = calc_metrics(np, y_true, y_pred, prob, n_classes)
        m.update({"model": model_name, "best_epoch": best_epoch,
                  "n_train_img": len(train_rows), "n_val_img": len(val_rows),
                  "n_classes": n_classes, "classes": classes,
                  "elapsed_min": round((time.time() - t0) / 60.0, 1),
                  "device": str(DEVICE), "torch": torch.__version__, "timm": timm.__version__,
                  "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                  "seed": SEED, "class_weights": bool(args.class_weights),
                  "rrc_min_scale": args.rrc_min_scale, "rotation": args.rotation,
                  "scheduler": args.scheduler,
                  "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(m, fh, ensure_ascii=False, indent=2)

        log("")
        log("★ %s 测试集：Acc %.4f | Macro-F1(%d类) %.4f | 平衡Acc %.4f | Top3 %.4f（%d 张）"
            % (model_name, m["acc"], n_classes, m["macro_f1"], m["bacc"],
               m["top3"], m["n_test_img"]))

        with open(args.save_dir / ("per_class_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["类别码", "物种", "Precision", "Recall", "F1", "测试图片数"])
            for c, p, r, f1, sup in m["per_class"]:
                w.writerow([cn2code.get(classes[c], "-"), classes[c],
                            round(p, 4), round(r, 4), round(f1, 4), sup])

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
        plt.savefig(args.save_dir / ("%s_curve.png" % model_name), dpi=200)
        plt.close()

        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        with open(args.save_dir / ("confusion_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["真实\\预测"] + [cn2code.get(c, c) for c in classes])
            for i, row in enumerate(cm):
                w.writerow([cn2code.get(classes[i], classes[i])] + [int(v) for v in row])
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=False, cmap="Blues",
                    xticklabels=[cn2code.get(c, c) for c in classes],
                    yticklabels=[cn2code.get(c, c) for c in classes])
        plt.title("%s Confusion Matrix (Test)" % model_name)
        plt.ylabel("True")
        plt.xlabel("Predicted")
        plt.xticks(rotation=90)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(args.save_dir / ("%s_confusion_matrix.png" % model_name), dpi=200)
        plt.close()

        with open(args.save_dir / ("history_%s.csv" % model_name), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "val_f1", "lr"])
            for i in range(len(history["epoch"])):
                w.writerow([history["epoch"][i], round(history["train_loss"][i], 6),
                            round(history["val_loss"][i], 6),
                            round(history["val_acc"][i], 6),
                            round(history["val_f1"][i], 6),
                            "%.3e" % history["lr"][i]])

        log("  已保存：metrics / per_class / confusion / curve / history / best.pth（%s）"
            % model_name)
        results.append(m)

    return results


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def write_summary(save_dir, models):
    results = []
    for m in models:
        p = save_dir / ("metrics_%s.json" % m)
        if p.is_file():
            results.append(json.load(open(p, encoding="utf-8")))
        else:
            log("[跳过] 缺少 %s" % p.name)
    if not results:
        log("没有任何 metrics_*.json，无法汇总。")
        return

    results.sort(key=lambda r: -r["acc"])
    with open(save_dir / "benchmark_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["排名", "模型", "Accuracy", f"Macro-F1({results[0]['n_classes']}类)",
                    "平衡准确率", "Top3", "测试图片", "最优epoch", "训练图片", "验证图片",
                    "耗时(分钟)", "设备"])
        for i, r in enumerate(results, 1):
            w.writerow([i, r["model"], round(r["acc"], 4), round(r["macro_f1"], 4),
                        round(r["bacc"], 4), round(r["top3"], 4), r["n_test_img"],
                        r["best_epoch"], r["n_train_img"], r["n_val_img"],
                        r.get("elapsed_min", ""), r.get("device", "")])

    log("")
    log("=" * 78)
    log("汇总完成：%d 个模型（测试集 %d 张 / %d 类）"
        % (len(results), results[0]["n_test_img"], results[0]["n_classes"]))
    for r in results:
        log("  %-24s Acc %.4f | F1 %.4f | 平衡Acc %.4f | Top3 %.4f | %.1f 分钟"
            % (r["model"], r["acc"], r["macro_f1"], r["bacc"], r["top3"],
               r.get("elapsed_min", 0)))
    log("结果目录：%s" % save_dir)
    log("=" * 78)


def require_env():
    """训练前确认解释器可用，给出可操作的提示。"""
    missing = []
    info = {}
    for name in ("torch", "timm", "torchvision"):
        try:
            mod = __import__(name)
            info[name] = getattr(mod, "__version__", "?")
        except Exception as e:
            missing.append("%s（%s）" % (name, type(e).__name__))
    if missing:
        log("[环境错误] 当前解释器缺少：%s" % "、".join(missing))
        log("当前解释器：%s" % sys.executable)
        log("请改用你之前跑 run_full_benchmark.py 的那个 python（带 CUDA 和 timm），例如：")
        log("  /path/to/python run_inat_baseline.py --check")
        log("快速检测候选解释器：")
        log("  for p in $(which -a python python3 2>/dev/null); do "
            "echo -n \"$p  \"; $p -c 'import torch,timm;"
            "print(torch.__version__, torch.cuda.is_available(), timm.__version__)' "
            "2>&1 | tail -1; done")
        sys.exit(2)
    log("环境：torch %s | timm %s | torchvision %s" %
        (info["torch"], info["timm"], info.get("torchvision", "?")))
    try:
        import torch
        if not torch.cuda.is_available():
            log("[警告] torch 看不到 GPU，将以 CPU 训练（会非常慢）。"
                "若要 GPU，请确认在 GPU 节点 / 正确的解释器下运行。")
        else:
            log("GPU：%d 张，0 号卡 %s"
                % (torch.cuda.device_count(), torch.cuda.get_device_name(0)))
    except Exception:
        pass


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="实验2：iNat 生态域域内基线")
    ap.add_argument("--models", default="", help="逗号分隔，默认 %s" % ",".join(MODELS))
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--workers", type=int, default=8, help="DataLoader worker 数")
    ap.add_argument("--device", default="", help="如 cuda:0 / cuda:1，默认自动")
    ap.add_argument("--save-dir", default=str(SAVE_DIR))
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="关闭混合精度")
    ap.add_argument("--no-class-weights", dest="class_weights", action="store_false",
                    help="关闭平衡类别权重")
    ap.add_argument("--rrc-min-scale", type=float, default=0.08,
                    help="RandomResizedCrop 最小缩放，默认 0.08（与元数据集基准一致）")
    ap.add_argument("--rotation", type=float, default=0.0,
                    help="随机旋转角度，默认 0（关闭，保持与元数据集基准一致）")
    ap.add_argument("--scheduler", default="none", choices=["none", "cosine"],
                    help="学习率调度，默认 none（与元数据集基准一致）")
    ap.add_argument("--max-batches", type=int, default=0, help="每轮最多几个 batch（冒烟用）")
    ap.add_argument("--force", action="store_true", help="已有结果也重跑")
    ap.add_argument("--check", action="store_true", help="只体检，不训练")
    ap.add_argument("--split-only", action="store_true", help="只打印各类划分")
    ap.add_argument("--summary-only", action="store_true", help="只重新汇总")
    args = ap.parse_args()
    args.save_dir = Path(args.save_dir)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    if args.summary_only:
        write_summary(args.save_dir, [m for m in (args.models.split(",") if args.models else MODELS) if m])
        return

    code2cn, cn2code = load_code_map()
    rows = read_manifest()
    classes, cls2idx = build_classes(rows, code2cn, cn2code)

    if args.check:
        ok = cmd_check(rows, classes, cls2idx, cn2code)
        sys.exit(0 if ok else 1)

    log("清单：%s（%d 行 / %d 类）" % (MANIFEST, len(rows), len(classes)))
    cmd_split(rows, classes, cn2code)
    if args.split_only:
        return

    models = [m for m in (args.models.split(",") if args.models else MODELS) if m]
    require_env()
    try:
        run_pipeline(rows, classes, cls2idx, cn2code, models, args)
    except Exception:
        log("训练中断：")
        traceback.print_exc()
        raise
    write_summary(args.save_dir, models)


if __name__ == "__main__":
    main()
