# -*- coding: utf-8 -*-
"""稳健版一致性：逐类 F1 / 逐类召回 的跨模态相关 + 稀疏混淆矩阵的受限版本。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_CURATED, RESULTS_HYPER  # noqa: E402

import csv
import numpy as np

CL = ["301", "302", "303", "304", "306", "308", "311", "313", "315", "316", "317",
      "401", "403", "404", "407", "409", "410", "411", "415", "416", "418",
      "501", "502", "503", "504", "505"]
IMG_PC = os.path.join(RESULTS_CURATED, "per_class_resnet50.csv")
SPEC_PC = os.path.join(RESULTS_HYPER, "per_class_svm.csv")


def load_pc(path, key_pos=0):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        k = r[list(r.keys())[0]].strip()
        out[k] = r
    return out


img = load_pc(IMG_PC)
spec = load_pc(SPEC_PC)
keyf1 = [k for k in list(spec.values())[0] if k.lower() == "f1"]
f1_img = np.array([float(img[c]["F1"]) for c in CL])
f1_spc = np.array([float(spec[c]["F1"]) for c in CL])
rec_img = np.array([float(img[c]["Recall"]) for c in CL])
rec_spc = np.array([float(spec[c]["Recall"]) for c in CL])


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def sp(r1, r2):
    a, b = r1 - r1.mean(), r2 - r2.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


rng = np.random.RandomState(0)
for tag, x, y in (("逐类 F1", f1_img, f1_spc), ("逐类召回", rec_img, rec_spc)):
    rho = sp(rank(x), rank(y))
    null = [sp(rank(x), rank(y[rng.permutation(len(y))])) for _ in range(10000)]
    p = float((np.abs(np.array(null)) >= abs(rho)).mean())
    print("%s：Spearman rho = %+.3f, p = %.4f (n=26 类)" % (tag, rho, p))

print("\n逐类难度排名（F1 越低越难），两模态并列:")
order = np.argsort(f1_img + f1_spc)
print("%-6s %8s %8s %8s" % ("类别", "图像F1", "光谱F1", "平均"))
for i in order[:8]:
    print("%-6s %8.4f %8.4f %8.4f" % (CL[i], f1_img[i], f1_spc[i], (f1_img[i] + f1_spc[i]) / 2))

print("\n两模态都不难的类（F1 均 ≥ 0.95）:")
easy = [CL[i] for i in range(26) if f1_img[i] >= 0.95 and f1_spc[i] >= 0.95]
print("  %d 类: %s" % (len(easy), ", ".join(easy)))
print("任一模态 <0.90 的类:")
hard = [(CL[i], f1_img[i], f1_spc[i]) for i in range(26) if min(f1_img[i], f1_spc[i]) < 0.90]
for c, a, b in sorted(hard, key=lambda t: min(t[1], t[2])):
    print("  %s : 图像 %.3f | 光谱 %.3f" % (c, a, b))
