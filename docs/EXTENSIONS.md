# Additional portable experiments

These are new executable baselines, not the original historical runs.

## One-step generation / teacher-student distillation

After training a compact FM teacher with run_images:

```bash
python -m fl_mllab.training.distill --teacher outputs/fm_smoke/model.pt --updates 10 --batch 2 --teacher-steps 8 --out outputs/student
```

The shared FM teacher is integrated with Euler steps to create paired endpoint targets from noise; the student predicts the endpoint in one forward evaluation. The teacher is frozen. This uses only the shared teacher and synthetic noise (not individual client models). Match sample seeds, solver steps, and total training/inference cost for any comparison. It is not an exact reproduction of the original few-step experiment or a claim of quality parity.

## Personalized FM

```bash
python -m fl_mllab.personalization.run_personalized_fm --mode private --synthetic --clients 2 --rounds 1 --local-steps 1 --batch 2 --out outputs/private_smoke
python -m fl_mllab.personalization.run_personalized_fm --mode shared --data data --download --clients 4 --rounds 20 --out outputs/shared
```

The private variant uses the original middle-block split/merge interface; only shared parameters are aggregated and each client's middle block remains local. Client checkpoints are kept separate, and uplink bytes exclude private parameters. This single-process simulation does not implement cryptographic privacy. Compare private and shared runs at matched seeds/exposure; held-out client data and calibrated feature extraction are required for meaningful personalization evaluation. The historical CIFAR-100 experiment is not reproduced by this CIFAR-10 baseline.

## Gradient clipping

privacy/clipping.py provides global per-example L2 norm clipping and clipped-average diagnostics, without noise, sampling accountant, or a formal privacy guarantee. Do not call it DP-SGD.

## Image FID

```bash
python -m pip install -r requirements-fid.txt
python scripts/export_samples.py outputs/fm_smoke/samples.npy --out outputs/fake_images
python -m fl_mllab.evaluation.fid_images --real /path/to/real_images --fake outputs/fake_images
```

Clean-FID may fetch its public Inception weights on first use. Use the same reference split, preprocessing, sample counts and implementation as the intended evaluation. Sixteen smoke images cannot support a meaningful FID comparison. FD-DINO is computed by the feature-matrix evaluator with matched external DINO features; no encoder weights are bundled.

## Generated-data augmentation

Use samples and conditioning labels from a trained conditional portable FM model (set --sample-count to the intended number), or other authorized generated images with integer labels. Training labels are not independently validated. For large sample counts, GPU memory scales with the number of simultaneous samples; generate modest batches or provide your own arrays.

```bash
python -m fl_mllab.augmentation.run_classifier --generated outputs/fm_cond/samples.npy --labels outputs/fm_cond/conditioning_labels.npy --data data --device cuda --out outputs/augmentation
```

Both arms use the same initial classifier seed, real partition, local steps, round count and batch size; the augmented arm replaces a fixed fraction of each batch with samples from a common synthetic pool. Accuracy is measured on the untouched official CIFAR-10 test split. This is a portable fixed-exposure comparison; it does not reproduce the earlier industrial restoration or rare-class experiments. It does not establish that conditioning labels are correct or that generated data is private.
