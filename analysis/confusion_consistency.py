# -*- coding: utf-8 -*-
"""混淆结构一致性：图像 vs 光谱在 26 类上的错分模式是否重合。

做法：把两个 26x26 混淆矩阵按行归一化，取全部非对角元素（650 个），
计算 Spearman 秩相关；显著性用 5000 次行列置换（打乱类别顺序）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_CURATED, RESULTS_HYPER  # noqa: E402

import csv
import numpy as np

CL = ["301", "302", "303", "304", "306", "308", "311", "313", "315", "316", "317",
      "401", "403", "404", "407", "409", "410", "411", "415", "416", "418",
      "501", "502", "503", "504", "505"]
IMG = os.path.join(RESULTS_CURATED, "confusion_resnet50.csv")
SPEC = os.path.join(RESULTS_HYPER, "confusion_svm.csv")


def load_img(path):
    with open(path, encoding="utf-8-sig") as f:
        rr = list(csv.reader(f))
    labels = [c.strip() for c in rr[0][1:]]
    M = np.array([[int(float(x)) for x in r[1:]] for r in rr[1:] if r], dtype=float)
    idx = [labels.index(c) for c in CL if c in labels]
    return M[np.ix_(idx, idx)]


def load_spec(path):
    with open(path, encoding="utf-8-sig") as f:
        rr = list(csv.reader(f))
    return np.array([[int(float(x)) for x in r] for r in rr if r], dtype=float)


def rownorm(M):
    s = M.sum(1, keepdims=True)
    return M / np.where(s == 0, 1, s)


A = rownorm(load_img(IMG))   # 图像（行=真实）
B = rownorm(load_spec(SPEC))  # 光谱
mask = ~np.eye(26, dtype=bool)
va, vb = A[mask], B[mask]


def rankdata(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1)
    # 处理并列
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


ra, rb = rankdata(va), rankdata(vb)


def spearman(r1, r2):
    r1 = r1 - r1.mean(); r2 = r2 - r2.mean()
    return float((r1 @ r2) / np.sqrt((r1 @ r1) * (r2 @ r2)))


rho = spearman(ra, rb)
print("Spearman rho = %.4f  (n=%d 个非对角元素)" % (rho, len(va)))

rng = np.random.RandomState(0)
null = []
for _ in range(5000):
    p = rng.permutation(26)
    Bp = B[np.ix_(p, p)][mask]
    null.append(spearman(rankdata(Bp), ra))
null = np.array(null)
pval = float((null >= rho).mean())
print("置换检验 p = %.5f （5000 次）" % pval)

print("\n两模态都容易错的类别对（图像错分率 × 光谱错分率，取前 10）:")
prod = []
for i in range(26):
    for j in range(26):
        if i != j and A[i, j] > 0.005 and B[i, j] > 0.005:
            prod.append((A[i, j] * B[i, j], CL[i], CL[j], A[i, j], B[i, j]))
prod.sort(reverse=True)
for _, a, b, x, y in prod[:10]:
    print("  %s -> %s : 图像 %.1f%% | 光谱 %.1f%%" % (a, b, 100 * x, 100 * y))

print("\n单模态独有的错分（另一模态几乎不错）：")
print("  图像错得多而光谱不错:")
solo = []
for i in range(26):
    for j in range(26):
        if i != j and A[i, j] >= 0.05 and B[i, j] <= 0.01:
            solo.append((A[i, j], CL[i], CL[j], A[i, j], B[i, j]))
for _, a, b, x, y in sorted(solo, reverse=True)[:6]:
    print("    %s -> %s : 图像 %.1f%% | 光谱 %.1f%%" % (a, b, 100 * x, 100 * y))
