# Source and release scope

Selected original experiment components were ported with infrastructure-specific launch paths removed. Exact internal result files and model checkpoints are intentionally excluded. The original FM trainer is the B2 engineering implementation, not an assertion that later B2SB runs are reproduced. Original SD LoRA core includes the attention adapter and standard factor/exact/FedEx aggregation functions only. Feature metrics, private-block interface and copy-detector functions come from the original experimental code. The portable image model/FL trainer are new implementations to make CPU/GPU sanity runs possible; they are not historical results.

| File | Origin |
|---|---|
| training/fm_original.py | Original CIFAR-10 FM engineering trainer; relative import, explicit CUDA seed device and cursor-contract fix |
| training/lora_core.py | Original SD1.4 LoRA adapter/aggregation implementation; selected prefix |
| evaluation/feature_metrics.py | Original latent-diffusion feature metrics; removed machine-specific benchmark note; added input validation and SciPy sqrtm compatibility |
| evaluation/personalized_metrics.py | Original personalization metrics |
| personalization/private_block.py | Original shared/private U-Net middle-block interface with explicit validation |
| privacy/copy_detector.py | Original grouped pixel nearest-neighbor detector; removed internal calibration CLI; fixed device indexing and bounded exact audit memory |
| training/federated.py, image_models.py, drifting.py, run_images.py | Portable baseline, newly written |
| training/run_original_fm.py | New wrapper around the original FM training component |

The original Drifting reference uses third-party MIT code; see THIRD_PARTY_LICENSE. External torchcfm, torch, torchvision, diffusers, transformers and model/dataset providers have separate terms. No third-party weights are redistributed. The repository is not an end-to-end reproduction of all report results. No formal privacy claim is made. A project-wide license remains undecided.

Additional new portable scripts include SD latent caching, domain-federated LoRA training and sampling (using the selected original adapters), one-step student training, personalized FM, gradient clipping, class coverage, Clean-FID wrapper, and fixed-exposure data augmentation. These are not historical training scripts. Historical results are not claimed from these ports.
