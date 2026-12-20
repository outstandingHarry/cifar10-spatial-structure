# Spatial structure and CIFAR-10 classification

How much accuracy do classifiers lose when one fixed permutation changes the neighborhoods in every image? The experiment retrains the models for each layout. All RGB values and labels are preserved.

## Available results

Siyuan Wang and Chenxuan Xu · Deep Learning Project 3

We retrained each model on the same fixed permutation across the training, validation and test sets. The two archives contain 48 completed runs. The first analysis run extracts them into the corresponding results folders.

| Layout | MLP (%) | CNN (%) | ViT-P4 (%) |
|---|---:|---:|---:|
| Original | 53.36 ± 0.54 | 84.50 ± 0.40 | 66.95 ± 0.34 |
| 8 × 8 blocks | 53.46 ± 0.32 | 74.85 ± 0.18 | 66.22 ± 0.21 |
| 4 × 4 blocks | 53.60 ± 0.31 | 64.76 ± 1.32 | 66.71 ± 0.07 |
| Individual pixels | 53.72 ± 0.26 | 50.32 ± 1.15 | 50.14 ± 0.40 |

![Accuracy loss by model and spatial layout](layout_loss.png)

With 4 × 4 blocks, mean accuracy decreased by 0.20 points for P2, 0.24 for P4 and 6.29 for P8. P2 and P4 both preserve complete tokens. The results give little support for a special advantage from matching the block width exactly.

Values are means and sample standard deviations over training seeds 42, 123 and 456. Each block size uses a single fixed permutation across all seeds. The variation does not measure uncertainty across permutations.

The archived results are in results_A.zip (MLP and CNN) and results_B.zip (ViT). The combined CSV files are also available in analysis.zip.

## Recompute the analysis without training

From the repository root, use Python 3.11 or newer and run

```bash
python -m pip install -r requirements.txt
python analyze.py --include-vit
```

No GPU or dataset download is needed for this step. The script checks the split hash, permutation bijections, run coverage, validation checkpoints, test predictions and paired drops. It writes accuracy statistics, per-class results, paired prediction transitions and figures to analysis/. Run Python with assertions enabled.

## Train from scratch

1. Open train_mlp_cnn.ipynb or train_vit.ipynb in Google Colab. Select a GPU runtime and run all cells. Each notebook is independent. For a pipeline check, set MODE to "quick" and use a CPU or GPU. Never mix quick and full results.
2. Colab provides PyTorch and torchvision. For a local notebook, install Jupyter, IPython, the analysis dependencies and a compatible PyTorch/torchvision build for your hardware. The recorded training environment is in results/A/protocol.json. Both notebooks automatically fetch [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) through torchvision. The raw dataset is not bundled.
3. Each notebook writes a directory and ZIP named P3_<role>_<mode>_<protocol_id>. Completed runs are reused. For a clean rerun use an empty working directory and disable Drive persistence. Save archives before resetting the runtime. The archive includes scores and predictions, not model weights.
4. To analyze a fresh run, extract its archive directly into results/A or results/B in a working copy. The summary.csv file must sit immediately under the corresponding role directory. Keep a backup of the original evidence. Both full archives must use protocol 66b7bbc265ad. Run `python analyze.py --include-vit` after adding B. The accuracy table includes all patch sizes. The main plot uses P4 for the architecture comparison.

## Design

The split seed is 2026. Each class contributes 4,500 training and 500 validation examples. The official 10,000 test images are held out. The training split supplies the channel statistics. No augmentation is applied. For k = 8, 4 or 1, NumPy permutes non-overlapping k by k blocks using seed 9000 + k. The k = 32 condition is the identity. All splits use the same mapping.

The MLP has two hidden layers of width 128. The CNN uses two convolutions per stage with 32, 64 and 128 channels. The ViT uses three encoder layers, width 96 and four heads. P4 covers all layouts. P2 and P8 add paired controls for the 4 by 4 shuffle. Compare each patch size to its own original-image baseline.

Train for 15 epochs with cross-entropy, AdamW, initial learning rate 0.001, cosine decay, weight decay 0.01 and batch size 128. Choose the earliest maximum validation accuracy. The saved A runs used one NVIDIA L4 and took 467.25 seconds for training and validation combined. Hardware and library versions can affect runtime and numerical results.

## Evidence and limitations

- Each role’s summary.csv records one row per model, layout and seed. Each run has metrics.json, history.csv, predictions.csv and examples.png. Test indices are zero-based.
- Each role’s indices.npz holds train, val, test and k32, k8, k4, k1 arrays. The saved curves.png illustrates the first seed only. Use analysis/ for aggregated results.
- A positive drop is original accuracy minus shuffled accuracy in percentage points. Conditions share test examples. The three seeds are not three independent test sets. Models have different parameter counts and training costs.
- ChatGPT assisted with experiment planning, notebook and analysis code, documentation and report drafting. Siyuan Wang supplied the A runs. Chenxuan Xu used ChatGPT to run the ViT notebook in Colab and prepare the combined analysis. The 24 B runs took 3,881.60 seconds of training and validation on a Tesla T4. See results/B/protocol.json for details.

## References

- A. Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009.
- C. Ivan, [Convolutional Neural Networks on Randomized Data](https://arxiv.org/abs/1907.10935), 2019.
- A. Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), 2021.
- I. Loshchilov and F. Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), 2019.
