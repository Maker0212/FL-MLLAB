# FL-MLLAB

**Federated Learning and Generative Models | 聯邦生成式學習實驗程式庫**

Research companion for **聯邦 LLM/VLM 技術研析與驗證**. The report covers federated generative learning, Flow Matching, Drifting, Stable Diffusion/LoRA, heterogeneity, personalization and privacy diagnostics.

This repository contains selected original experiment components and portable training implementations. It does not claim that all historical GPU experiments are reproduced.

## Quick start (NumPy-only)

```bash
git clone https://github.com/Maker0212/FL-MLLAB.git
cd FL-MLLAB
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fl_mllab fm
python -m fl_mllab drifting
python -m fl_mllab lora
python -m fl_mllab partition --output outputs/partitions.json
```

Windows PowerShell: activate with `.venv\Scripts\Activate.ps1`.

## Neural image training

```bash
python -m pip install -r requirements-training.txt
python -m fl_mllab.training.run_images --model fm --synthetic --clients 2 --rounds 1 --batch 2 --out outputs/fm_smoke
python -m fl_mllab.training.run_images --model drifting --synthetic --clients 2 --rounds 1 --batch 2 --out outputs/drift_smoke
```

For real CIFAR-10, original UNet training, local SD1.4 LoRA, sampling and evaluation, see [training guide](docs/TRAINING.md).

## Report-to-code index

| Report section | Implementation | Scope |
| --- | --- | --- |
| 3.1 / 4.1 Data heterogeneity | `partitions.py`, `training/federated.py` | Original partition; portable FedAvg/FedSGD/FedAdam/FedProx |
| 3.2 / 4.2 Flow Matching | `fm.py`, `training/fm_original.py`, `training/run_original_fm.py`, `training/run_images.py` | Original B2 UNet component; portable conditional/unconditional FM |
| 3.3 / 4.3 Drifting | `numpy_reference.py`, `training/drifting.py`, `training/run_images.py` | Original reference operator; portable one-step image training |
| 3.4 / 4.4 Diffusion/LoRA | `lora.py`, `training/lora_core.py`, `training/sd_cache.py`, `training/sd_lora.py`, `training/sd_sample.py` | Original LoRA core; portable domain-federated SD training |
| 4.1 Evaluation | `evaluation/` | FD, KID, precision/recall, class coverage |
| 4.5 Personalization | `personalization/` | Original shared/private parameter interface and portable FM training |
| 4.5 Privacy | `privacy/` | Original grouped copy detector and per-example clipping; no formal DP guarantee |
| 6.1 Few-step generation | `training/distill.py` | Portable one-step student |
| 6.3 Data augmentation | `augmentation/run_classifier.py` | Portable matched-exposure downstream test |
| 4.6 Analysis | `scripts/plot_training.py` | Portable training plots |

## Repository layout

```text
fl_mllab/
  training/         # FL optimizers, FM, Drifting, SD/LoRA
  evaluation/       # feature metrics and class coverage
  personalization/  # shared/private parameter interface
  privacy/          # grouped pixel-copy diagnostic and clipping
  augmentation/     # downstream synthetic-data comparison
  partitions.py     # IID / label skew / feature skew
  fm.py             # analytic CPU check
  numpy_reference.py
  lora.py
configs/            # example contracts
scripts/            # visualization
tests/              # unit tests (training tests need optional dependencies)
docs/               # assumptions, training and provenance
```

## Documentation and limitations

- [Training guide](docs/TRAINING.md)
- [CPU experiment notes](docs/EXPERIMENTS.md)
- [Source and release scope](docs/SOURCE_NOTES.md)
- [Additional portable experiments](docs/EXTENSIONS.md)

The code distinguishes original components from new portable wrappers and synthetic verification examples. Historical multi-seed results, weights, datasets, exact environment locks and internal research records are not distributed. Full GPU training and report-level metrics are not independently revalidated here. See [CPU CI runs](https://github.com/Maker0212/FL-MLLAB/actions) for actual verification status. The current package does not train LLM/VLM models, and does not establish formal differential privacy.

## License

The Drifting reference retains the upstream MIT notice in [THIRD_PARTY_LICENSE](THIRD_PARTY_LICENSE). External frameworks, models and data have their own licenses. No project-wide license is selected; public availability alone does not grant an open-source license.

## 中文說明

本程式庫整理聯邦生成式學習的原始實驗元件、可攜式訓練入口及評估工具，並清楚區分原始程式與簡化驗證。FM、Drifting、Stable Diffusion/LoRA 可作為主要實驗方向；另提供個人化 FM、少步生成蒸餾、資料補償分類、記憶化與裁切診斷的可攜式實驗。完整歷史實驗尚未全部移植及重新驗證，不應將簡化結果當成報告中的 FID/KID/FD-DINO 數字。
