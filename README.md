# FL-MLLAB

Federated learning and generative model experiments | 聯邦生成式學習實驗程式庫

A standalone research companion for the technical report **聯邦 LLM/VLM 技術研析與驗證**. This repository focuses on federated generative learning: data heterogeneity, Flow Matching, Drifting and low-rank adaptation. It is a CPU verification release, not a claim of new state-of-the-art methods or a full reproduction of the report's GPU benchmarks.

## Quick start

Python 3.10+ is recommended.

```bash
git clone https://github.com/Maker0212/FL-MLLAB.git
cd FL-MLLAB
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fl_mllab fm --seed 0
python -m fl_mllab drifting --seed 0
python -m fl_mllab lora --seed 0
python -m fl_mllab partition --seed 0 --output outputs/partitions.json
```

All four commands use synthetic data or analytical moments by default; no downloads, GPU or credentials are required.

## Experiment index

| Report section | Entry point | What it verifies | Status |
| --- | --- | --- | --- |
| 3.1 / 4.1: data heterogeneity | `python -m fl_mllab partition` | IID, class-wise Dirichlet label skew, within-class feature clustering; exact coverage and provenance | Original partition module and tests |
| 3.2 / 4.2: Flow Matching | `python -m fl_mllab fm` | Exact-gradient affine FM regression; E=1 pooled equivalence and E=5 local-update effect | Standalone analytic example |
| 3.3 / 4.3: Drifting | `python -m fl_mllab drifting` | Fixed synthetic query local vs pooled feature displacement | Original NumPy reference operator plus standalone diagnostic |
| 3.4 / 4.4: LoRA | `python -m fl_mllab lora` | Factor-average vs product-average algebra | Standalone portable analysis of the same identity |

See [experiment notes](docs/EXPERIMENTS.md) for assumptions, output fields and limitations.

## Repository layout

```text
fl_mllab/
  partitions.py       # IID / label skew / feature skew
  fm.py               # analytical FM verification
  numpy_reference.py  # Drifting operator reference
  drifting_demo.py    # fixed-feature diagnostic
  lora.py             # factor aggregation comparison
  __main__.py         # CLI
tests/                # CPU unit tests
docs/                 # experimental contracts and coverage
THIRD_PARTY_LICENSE   # MIT notice for the upstream Drifting operator
```

## Scope and reproducibility

The partition and NumPy reference modules are selected components from the experimental codebase; the small CLI examples are standalone reimplementations of technical checks, not the historical full-scale runs. No private data, checkpoints, unpublished result files or infrastructure configuration are distributed here. CIFAR-10 image generation, ImageNet reproduction, DomainNet Stable Diffusion training, personalization and privacy runs are not reproduced by these scripts. The current release does not train LLM/VLM models or provide a formal DP guarantee.

The Drifting reference includes the upstream MIT notice in [THIRD_PARTY_LICENSE](THIRD_PARTY_LICENSE). A project-wide license has not yet been selected; do not infer an open-source license for other files merely from public visibility.

## 中文說明

本程式庫為研究報告的實驗輔助程式，第一版提供不依賴 GPU 的可執行驗證、原實驗資料分割模組與 Drifting 參考算子。完整影像生成訓練及報告中的 FID/KID/FD-DINO 數字不由本版重現，避免將簡化驗證誤認為正式實驗。各模組假設及輸出定義見 [Experiment notes](docs/EXPERIMENTS.md)。
