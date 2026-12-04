# Weed27

Code and evaluation protocol for **Weed27**, a two-domain image dataset for fine-grained
weed recognition: a *curated* domain of greenhouse photographs organised by species, phenological
batch and individual plant, and a *citizen-science* domain drawn from iNaturalist.

This repository contains the scripts that build the dataset, the five evaluation experiments
reported in the accompanying data descriptor, and the scripts that produce every figure and table
in that paper. It does **not** contain images or model weights; those are distributed with the
dataset deposit (see [Dataset](#dataset)).

---

## Dataset

| | Curated domain | Citizen-science domain |
|---|---|---|
| Species | 27 (4 families) | 26 (same list, minus one species absent here) |
| Images | 34,444 | 35,762 |
| Individuals / observations | 786 individuals | ~20,500 observations |
| Label space used for cross-domain comparison | 27 classes | 26 classes |

Four families are represented: Amaranthaceae (9 *Amaranthus*), Cucurbitaceae (11),
Solanaceae (3) and Asteraceae (4). Images are released with a per-image manifest giving species,
domain, split, individual or observation identifier, and — for the citizen-science domain — the
0.5° geographic grid cell used to prevent leakage between splits.

> **Dataset DOI:** `TODO — insert DOI once the deposit is public`
> **Licence (images):** `TODO — CC BY 4.0`

### The 27-class / 26-class protocol

This distinction matters and is easy to get wrong. One species, *Benincasa hispida* (code 410),
occurs only in the curated domain. The curated baseline therefore evaluates over 27 classes,
whereas every cross-domain and merged-domain experiment uses the 26-class intersection. When
evaluating a 27-class checkpoint on the 26-class domain, the logit for class 410 is masked before
the argmax (`--mask-excluded`); this preserves comparability and simultaneously yields a diagnostic
of how often the model falls back on the absent class.

Do not mix numbers produced under the two protocols.

---

## Repository layout

```
config.py                  all data paths, resolved from WEED27_ROOT
harvest/                   iNaturalist retrieval and manifest construction
  scrape_inat.py           query and download observations
  build_manifest.py        per-image manifest with grid-grouped 8:1:1 split
  enrich_places.py         attach locality strings
  make_species_table.py    per-species image counts
  data.txt                 target species list (code + binomial)
curate/                    curated domain: inventory -> master table -> deduplicated dataset
  step1_scan.py            inventory the working directories
  step2_scan_raw.py        inventory the supplementary collection
  step3_species_master.py  build the species master table
  step4_extract_dedup.py   hash-based duplicate removal
  step5_build_metadataset.py   assemble <species>/<batch>/<individual>/ structure
  step6_update_species.py  apply final species-list corrections
experiments/               the five reported experiments
  run_full_benchmark.py    E1  curated-domain baseline, four backbones
  run_inat_baseline.py     E2  citizen-science baseline, two backbones
  run_cross_domain.py      E3/E4  cross-domain inference (no training)
  run_merged_seed.py       E5  merged-domain training, five seeds
analysis/                  per-class difficulty and confusion-matrix consistency
```

---

## Installation

Python 3.9 or newer; a CUDA GPU is required for training (evaluated on an A800 80 GB) and is
optional for inference.

```bash
git clone https://github.com/<your-github-username>/weed27.git
cd weed27
pip install -r requirements.txt
```

---

## Data preparation

No path is hard-coded. Every script resolves its inputs through `config.py`, which reads a single
environment variable:

```bash
export WEED27_ROOT=/path/to/weeds
```

The directory beneath `WEED27_ROOT` is the one described in the paper:

```
$WEED27_ROOT/
  元数据集/                  curated release set
                            <species-code>_<name>/<batch 01-05>/<individual 001-030>/*.jpg
  重新整理杂草数据集/         curated working directory (input to step5)
  杂草实验照片/              supplementary curated collection (input to step5)
  inaturlist/                raw iNaturalist download
  筛选完成的inatrulist/       filtered iNaturalist set with train/val/test assignments
```

Intermediate tables are written to `$WEED27_ROOT/_scan/`, cached 1024 px images to
`$WEED27_ROOT/_cache/`, and results to per-experiment directories under `$WEED27_ROOT/`.
Check your configuration before running anything:

```bash
python config.py          # prints every resolved path and whether it exists
```

If your layout differs, edit `config.py`; nothing else needs to change.

---

## Reproducing the experiments

All four scripts accept `--split-only` (print the split and exit) and `--models` (restrict the run to
one backbone). `run_inat_baseline.py` and `run_merged_seed.py` additionally accept `--check`, which
validates data, split and class ordering without touching the GPU, and `--max-batches` for a smoke
run; on `run_full_benchmark.py` a smoke run is `--epochs 1 --models resnet50`. Results already
present in the output directory are skipped, so an interrupted run can simply be restarted.

| # | Experiment | Script | Command |
|---|---|---|---|
| E1 | Curated baseline, 4 backbones (27 classes) | `experiments/run_full_benchmark.py` | `python run_full_benchmark.py` |
| E2 | Citizen-science baseline, 2 backbones (26 classes) | `experiments/run_inat_baseline.py` | `python run_inat_baseline.py` |
| E3 | Curated → citizen-science inference | `experiments/run_cross_domain.py` | `python run_cross_domain.py --train-domain meta --test-domain inat` |
| E4 | Citizen-science → curated inference | `experiments/run_cross_domain.py` | `python run_cross_domain.py --train-domain inat --test-domain meta` |
| E5 | Merged-domain training, 5 seeds | `experiments/run_merged_seed.py` | `python run_merged_seed.py` |

Run each from inside `experiments/`. All five share one fixed split (`SPLIT_SEED=42`, stratified by
species, 8:1:1 at the individual level); the five seeds of E5 vary only initialisation, data order,
augmentation randomness and dropout — never the split — so that seeds are paired and comparable.

For E3 and E4 the 27-class checkpoint is matched against a 26-class target by masking the logit of
the absent class before the argmax. **This is the default**, and `mask_excluded: true` in the
resulting JSON records it; pass `--no-mask` only if you deliberately want the unmasked 27-class
comparison. The masked and unmasked numbers are not interchangeable.

Before trusting a cross-domain number, run the self-check, which re-evaluates a checkpoint on its
own source-domain test set and should reproduce the E1 or E2 figure exactly:

```bash
python run_cross_domain.py --self-check
```

A mismatch means preprocessing or class ordering differs, and no cross-domain result should be
reported until it is resolved.

---

## Reported results

Reference values, for checking a reproduction (accuracy unless stated; exact figures and confidence
intervals are in the paper).

**E1 — curated domain, 27 classes, 3,532 test images / 79 individuals**

| Backbone | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| ResNet-50 | 0.9572 | 0.9553 | 0.9601 |
| ConvNeXt-B | 0.9371 | 0.9338 | 0.9423 |
| ViT-S/16 | 0.9346 | 0.9298 | 0.9378 |
| Swin-T | 0.9306 | 0.9288 | 0.9331 |

**E2 — citizen-science domain, 26 classes, 3,644 test images**

| Backbone | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| ConvNeXt-B | 0.8326 | 0.7641 | 0.7601 |
| ResNet-50 | 0.8205 | 0.7594 | 0.7649 |

**E3/E4 — cross-domain inference, ResNet-50, no fine-tuning**

| Direction | Test images | Accuracy | Macro-F1 |
|---|---|---|---|
| curated → citizen-science | 3,644 | 0.2316 | 0.1813 |
| citizen-science → curated | 3,422 | 0.2937 | 0.2929 |

**E5 — merged domain, ResNet-50, 5 seeds (mean)**

| Test set | Accuracy | Macro-F1 |
|---|---|---|
| Merged | 0.8918 | 0.8821 |
| Curated (26 classes) | 0.9568 | 0.9535 |
| Citizen-science | 0.8307 | 0.7673 |

Reproductions typically land within about 0.1–0.3 points of these values; larger deviations point
to a different split, a different class ordering, or a preprocessing difference rather than to
hardware.

---

## Citation

```bibtex
@article{zheng_weed27,
  title  = {Weed27: a two-domain image dataset for fine-grained weed recognition},
  author = {Zheng, Zhiyun and Li, Xuankun},
  year   = {2026},
  note   = {Data descriptor submitted to Scientific Data}
}
```

Please cite the dataset deposit as well once its DOI is assigned.

---

## Licence

Code: MIT (see `LICENSE`). Images: see the dataset deposit — the curated domain is released under
the licence stated there, while citizen-science images retain the per-observation licence recorded
on iNaturalist and are redistributed only where that licence permits.
