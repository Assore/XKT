# Knowledge Tracing with Hierarchical KC Dependencies

This repository contains the code used for the paper:

**Unveiling the Impact of Hierarchical Knowledge Dependencies on Knowledge Tracing: A Spatial Structure Perspective**

The project studies how hierarchical relations among knowledge components (KCs) can improve knowledge tracing. Instead of using only temporal response sequences, the paper models KC dependencies as a directed graph and introduces first-order, second-order, and third-order spatial neighborhoods around a target KC. The main finding is that **second-order spatial structure consistently gives the best overall performance**, while also supporting interpretable analysis with SHAP.

## What is in this repo

- KT models: `DKT`, `DKT+`, `DKVMN`, `SAKT`, `SAINT`, `GKT`, `KQN`, `SAKT_PLUS`
- Data loaders in `data_loaders/`
- Training entry script: `train.py`
- Model configs: `config.json`
- Example datasets and checkpoints in `datasets/` and `ckpts/`

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Edit `config.json` if you want to change training settings.

3. Run training:

```bash
python train.py --model_name kqn --dataset_name Generation
```

Common model names include:

`dkt`, `dkt+`, `dkvmn`, `sakt`, `saint`, `gkt`, `kqn`, `SAKT_PLUS`

Common dataset names in the code include:

`ASSIST2009`, `ASSIST2015`, `Algebra2005`, `Statics2011`, `Generation`

## Paper Summary

- The paper focuses on **spatial structure** between KCs, not only temporal learning behavior.
- KC relations are learned as a directed dependency graph and expanded into multi-hop neighborhoods.
- Spatial features are injected into both deep KT models and interpretable machine learning models.
- Experiments show that **second-order KC structure** is usually the most effective balance between useful context and noise.
- SHAP analysis is used to explain which neighboring KC features most affect prediction.

## Citation

If you use this repository, please cite:

```bibtex
@article{wei2026spatialkt,
  title={Unveiling the Impact of Hierarchical Knowledge Dependencies on Knowledge Tracing: A Spatial Structure Perspective},
  author={Wei, Yuang and Jia, Rui and Ding, Yingwen and Jiang, Bo},
  journal={Frontiers of Digital Education},
  year={2026},
  doi={10.1007/s44366-026-0097-8}
}
```
