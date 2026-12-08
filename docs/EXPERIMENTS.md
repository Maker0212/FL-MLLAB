# Experiment notes

## Data partitions (report 3.1, 4.1)

The original partition module accepts sample-order integer labels, number of clients, seed and optional frozen features. IID uses a random permutation split into nearly equal sizes. Dirichlet draws a class-wise probability vector and multinomial counts (default alpha=0.3); empty clients are disclosed, not resampled. FS clusters within each class independently with seeded k-means; group identities are class-local and proportions are not forced uniform. The feature extractor itself is not included. The CLI outputs synthetic manifests; callers can use `make_partition` and `write_manifest` for their own labels and features. Validate the manifest against the original sample order before training.

## Flow Matching (report 3.2, 4.2)

Two equally weighted Gaussian client distributions with means -1 and +1, variances 0.5 and 1.5, standard normal independent source Z, X=(1-t)Z+tY, target U=Y-Z, t=0.5. Fit an affine field with exact population gradients of half the squared loss. Central and IID clients use pooled moments; skew clients use their own moments. Compare 240 steps per client with E=1 and E=5; communication rounds differ, not an equal-communication test. Excess loss is the squared-loss difference to the pooled optimum (twice the optimized half-loss difference). E=1 equals central to numerical precision; local E=5 can differ. It illustrates a restricted quadratic case, not the behavior of an image UNet or a conclusion about all FL optimizers.

## Drifting (report 3.3, 4.3)

The NumPy reference is a float64 transcription of the upstream operator (inputs first quantized to float32). It retains weighted scale, two-axis affinity, floors, per-temperature RMS and force centering. The standalone demo uses the same 16 generated queries for two positive banks (32 samples each) drawn from synthetic distributions. Compare average local feature displacement with displacement from the concatenated positive bank, converting normalized goals back to original coordinates. Output includes relative displacement error and cosine similarity, not a parameter-gradient measurement or FID. A finite-sample gap is not evidence of a skew-specific causal mechanism. Upstream MIT attribution is retained; no upstream training platform is bundled.

## LoRA (report 3.4, 4.4)

Given aligned factors A (K,r,in) and B (K,out,r), with a common LoRA scale, the code computes factor average product and exact product average, using equal weights by default. The error equals minus the weighted centered cross-product. Relative errors use the exact-product norm or weighted RMS client spread. Undefined ratios (zero denominator) are JSON null. This is a single-layer algebra diagnostic, not a claim about model quality or a method for securely revealing individual adapters.

To use your own exported arrays:

```bash
python -m fl_mllab lora --npz /path/to/factors.npz --output outputs/lora.json
```

NPZ keys: A, B, optional weights (K nonnegative weights summing to one). Only use arrays you are authorized to analyze. No pickle or original checkpoints are required. Rank, scaling, layer identity and orientation must be aligned beforehand. Heterogeneous ranks are not supported.

## Full-scale report coverage

The report's CIFAR-10 Flow Matching and Drifting multi-seed benchmarks, ImageNet Drifting reproduction, Stable Diffusion / DomainNet training, personalization and privacy studies require their original model architectures, configuration, datasets, evaluation pipelines and independent environment validation. They are not included in this initial CPU package. Do not cite these synthetic outputs as the report's recorded FID, KID, FD-DINO or privacy results.
