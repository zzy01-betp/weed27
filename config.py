# -*- coding: utf-8 -*-
"""
Weed27 —— 集中路径配置
================================================================================
所有脚本通过本模块解析数据路径，不写死绝对路径。

默认根目录为 ~/weed27_data，可用环境变量覆盖：

    export WEED27_ROOT=/path/to/weeds

根目录下应包含以下内容（与论文 Methods 描述的目录结构一致）：

    元数据集/                  curated 域发布集
                              <物种码>_<中文名>/<批次 01-05>/<个体 001-030>/*.jpg
    重新整理杂草数据集/         curated 域原始整理目录（构建 元数据集 的输入之一）
    杂草实验照片/              curated 域补充采集（含异地采集的两个物种子目录）
    inaturlist/                iNaturalist 原始下载
    筛选完成的inatrulist/      经筛选并含 train/val/test 划分的 iNat 版本

中间产物与结果默认写在根目录下，可通过下方常量改写。

目录名保留原中文，是因为它们就是数据集实际的物理结构；脚本不依赖目录名的
语义，只依赖本文件给出的路径。若你的本地布局不同，改这一个文件即可。
================================================================================
"""
import os

# ------------------------------------------------------------------ 根目录
ROOT = os.environ.get("WEED27_ROOT", os.path.expanduser("~/weed27_data"))

# ------------------------------------------------------------------ 数据目录
CURATED = os.path.join(ROOT, "元数据集")                 # 发布集，34,444 张，27 类
CURATED_RAW = os.path.join(ROOT, "重新整理杂草数据集")     # 原始整理目录
CURATED_EXTRA = os.path.join(ROOT, "杂草实验照片")         # 补充采集
INAT_RAW = os.path.join(ROOT, "inaturlist")               # iNat 原始
INAT_CLEAN = os.path.join(ROOT, "筛选完成的inatrulist")    # iNat 筛选版（含划分）

# ------------------------------------------------------------------ 中间产物
SCAN = os.path.join(ROOT, "_scan")                        # 清单、物种主表、划分表
CACHE = os.path.join(ROOT, "_cache")                      # 1024px 图像缓存

# ------------------------------------------------------------------ 结果目录
RESULTS_CURATED = os.path.join(ROOT, "元数据集基准模型测试results")   # 实验 1
RESULTS_INAT = os.path.join(ROOT, "inat基准模型测试results")          # 实验 2
RESULTS_CROSS = os.path.join(ROOT, "跨域results")                     # 实验 3/4
RESULTS_MERGED = os.path.join(ROOT, "合并域seedresults")              # 实验 5
RESULTS_HYPER = os.path.join(ROOT, "高光谱results")                   # 非本论文，分析脚本对照用


def ensure(*dirs):
    """建目录（幂等）。脚本写结果前调用，避免因目录缺失中断。"""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def report():
    """打印当前解析到的路径，便于用户确认配置是否正确。"""
    print("WEED27_ROOT =", ROOT)
    for name, path in [
        ("CURATED", CURATED),
        ("CURATED_RAW", CURATED_RAW),
        ("CURATED_EXTRA", CURATED_EXTRA),
        ("INAT_RAW", INAT_RAW),
        ("INAT_CLEAN", INAT_CLEAN),
        ("SCAN", SCAN),
        ("CACHE", CACHE),
        ("RESULTS_CURATED", RESULTS_CURATED),
        ("RESULTS_INAT", RESULTS_INAT),
        ("RESULTS_CROSS", RESULTS_CROSS),
        ("RESULTS_MERGED", RESULTS_MERGED),
    ]:
        print(f"  {name:16s} {'OK ' if os.path.exists(path) else 'MISS'} {path}")


if __name__ == "__main__":
    report()
