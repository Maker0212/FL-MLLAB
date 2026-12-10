# Training and evaluation

## Environments

Use separate virtual environments for optional experiments. Python 3.10+; install PyTorch/Torchvision builds compatible with your GPU first if using CUDA. CPU examples need only requirements-training.txt. Original FM needs the original upstream revision in requirements-fm.txt; diffusion needs requirements-diffusion.txt and a locally available compatible SD1.4 model. These dependency ranges are installation guidance, not a frozen historical environment. No private model/data download happens automatically.

```bash
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests -v
python -m fl_mllab.training.run_images --model fm --synthetic --clients 2 --rounds 1 --batch 2 --out outputs/fm_smoke
python -m fl_mllab.training.run_images --model drifting --synthetic --clients 2 --rounds 1 --batch 2 --out outputs/drift_smoke
```

For real CIFAR-10 data:
```bash
python -m fl_mllab.training.run_images --model fm --conditional --partition Dirichlet --clients 10 --rounds 200 --batch 32 --local-steps 5 --data data --download --device cuda --out outputs/fm_cond
python -m fl_mllab.training.run_images --model drifting --partition Dirichlet --clients 10 --rounds 200 --batch 32 --local-steps 1 --method fedsgd --device cuda --data data --out outputs/drift
```

The portable FM is a compact convolutional field with optional true-label conditioning and Euler sampling. The portable Drifting model uses the original stopped-target NumPy operator on average-pooled RGB features; it is not the original DINO/MAE-feature generator. Both simulate full participation with one process, aggregate by sample count, use seeded within-client sampling, and report exposure and sample-weighted training loss. Sampling uses a separate seed and bounded batches. FedAvg/FedProx reset the local optimizer each round; FedSGD averages gradients then performs one server SGD step, while FedAdam here uses persistent PyTorch Adam on the negative weighted model delta (bias-corrected variant). No secure aggregation, DP or distributed network protocol is implemented. FS clusters pooled RGB features rather than historical encoder features. Losses and outputs are not historical FID values.

## Original FM component

```bash
python -m pip install -r requirements-fm.txt
python -m fl_mllab.training.run_original_fm --plan B2-FA-D03 --data data --download --device cuda --out outputs/fm_original
```

Plan names are inherited from the source; B2-FA-IID and B2-FA-D03 use 10 clients, 50 local steps and 800 rounds; B2-FA-2C uses 20 clients, 400 rounds. B2-FFM uses weighted simultaneous gradients and persistent Adam; the central plan requires a local checkout of the upstream repository at revision 7c653857de4c25b979a740ef8b6a5d5ddb09b6c1 via --upstream. The original trainer extracts the upstream central update using AST, and the wrapper rejects dirty or unpinned central checkouts. Its FL matcher is independent-coupling ConditionalFlowMatcher (sigma=0), not minibatch OT coupling. This is the original B2 component, not the later B2SB/F1 pipeline. The portable wrapper is newly written and its full-scale run has not been requalified. Use --units 1 --local 1 --batch 2 for a reduced test, not a report result. Checkpoints have hash receipts; resume requires matching configuration, data fingerprint and upstream revision. Use --stop-after N (within the full --units plan) and --checkpoint-every N for partial runs; resume with the same full plan and a new output directory. The default checkpoint interval is inherited; use --checkpoint-every for periodic snapshots.

## Stable Diffusion and LoRA

Provide a local SD1.4 directory containing unet, scheduler, vae, tokenizer and text_encoder; observe its model license. Make a CSV manifest with columns image,caption,domain (paths relative to your data root). For DomainNet, group the images by domain and provide a corresponding text caption. Do not upload the dataset or cache.

```bash
python -m pip install -r requirements-diffusion.txt
python -m fl_mllab.training.sd_cache --model /path/to/sd14 --root /path/to/images --manifest train.csv --out outputs/cache.npz --device cuda
python -m fl_mllab.training.sd_lora --model /path/to/sd14 --cache outputs/cache.npz --mode fl --aggregation factor --device cuda --out outputs/sd_fl
python -m fl_mllab.training.sd_sample --model /path/to/sd14 --adapter outputs/sd_fl/adapter.pt --prompt "a photograph of a bicycle" --out outputs/sd_sample.png --device cuda
```

The original SD attention LoRA adapter implementation (128 target projections for SD1.4, scale alpha/r=1) and factor/exact/FedEx aggregation are retained. The cache and adapter are bound to the content fingerprint of the five local model components; older unbound caches must be regenerated. Portable caching samples one latent per image and uses equal domain weights, fresh local AdamW for FL, persistent AdamW for centralized training. This wrapper does not replicate the historical balanced DomainNet manifest, cache variants, exposure protocol or validation splits. Full float32 UNet training is memory intensive; no GPU execution is claimed. Exact/FedEx keep dense residual buffers, which increase memory and communication costs. Do not describe these variants as same-byte comparisons.

## Feature quality, coverage and privacy diagnostics

Supply real/fake NPY feature matrices extracted with the same encoder/preprocessing:
```bash
python -m fl_mllab.evaluation.run_metrics --real real.npy --fake fake.npy --subset-size 100 --k 3
python -m fl_mllab.privacy.run_copy_detector --reference train_images.npy --groups duplicate_group_ids.npy --query generated_images.npy
python -m pip install -r requirements-plot.txt
python scripts/plot_training.py outputs/fm_smoke/history.json --out outputs/loss.pdf
```
Feature FD only equals FID when the exact Inception extractor and preprocessing match the intended FID protocol. DINO features yield FD-DINO, not FID. Unbiased KID estimates can be negative. Class coverage requires separately obtained labels and predictions; recall is undefined for undersized groups and is not classification recall. The original grouped pixel detector operates on 32x32 RGB inputs; group IDs must identify known duplicate groups. It flags d1 < d2/3 and offers a brute-force audit, but the original calibration assets are not bundled. It is not a complete privacy audit or formal privacy guarantee.

## Coverage boundaries

The report's full multi-seed FID/KID curves, original ImageNet Drifting and DriftXpress training, few-step teacher/student training, full personalization training, formal DP and augmentation runs are not yet packaged as historical reproductions. Original selected modules and newly written portable runners are explicitly differentiated. A successful smoke test is not a scientific reproduction.
