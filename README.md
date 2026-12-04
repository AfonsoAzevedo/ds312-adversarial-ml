
# Evaluating Adversarial Attacks and Defense Mechanisms in Deep Neural Networks

**DS 312 Machine Learning - Final Project**  
Embry-Riddle Aeronautical University | Fall 2026

## Overview

This project examines how FGSM and PGD adversarial attacks affect a convolutional neural network (CNN), and whether FGSM-based adversarial training improves its resistance to those attacks.

I used **CIFAR-10** and trained the same 288,746-parameter CNN in two ways: standard training on clean images and adversarial training with random-start, one-step projected FGSM. I then evaluated both models using white-box FGSM and PGD attacks generated separately for each model.

## Dataset and methods

- **Dataset:** [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) - 60,000 RGB images, 32 × 32 pixels, 10 classes.
- **Split:** 45,000 training, 5,000 validation, and the original 10,000 test images. The training/validation split is stratified (seed 42).
- **Model:** Three convolutional blocks with 32, 64, and 128 channels, followed by global average pooling and a linear classifier.
- **Training:** 30 epochs per model; AdamW, learning rate 0.001, batch size 128, weight decay 0.0001, cosine learning-rate schedule.
- **Defense:** Random-start, one-step projected FGSM training with perturbation limit 8/255 and step size 10/255.
- **Final attacks:** FGSM and PGD at 2/255, 4/255, and 8/255. PGD used 20 steps and two random restarts.

I selected model checkpoints and attack settings using validation data before running the final evaluation on all 10,000 test images. The baseline checkpoint is from epoch 29; the defended checkpoint is from epoch 26. The final settings are recorded in [`results/final_evaluation/protocol_locked.json`](results/final_evaluation/protocol_locked.json).

The dataset is **not** included in the repository. `src.prepare_data` downloads it using Torchvision and creates the saved dataset split.

## Results

The attack results below are **empirical robust accuracy**: the percentage of images classified correctly both before and after the attack.

| Test condition | Standard CNN | FGSM-trained CNN |
|---|---:|---:|
| Clean | 87.76% | 70.03% |
| FGSM, 2/255 | 14.51% | 62.93% |
| FGSM, 4/255 | 3.74% | 55.05% |
| FGSM, 8/255 | 2.02% | 39.43% |
| PGD-20, 2/255 | 2.82% | 62.62% |
| PGD-20, 4/255 | 0.00% | 53.77% |
| PGD-20, 8/255 | 0.00% | 33.96% |

Adversarial training improved resistance to the tested attacks, but reduced clean accuracy by **17.73 percentage points**. Training and validation took **395.72 seconds** for the standard CNN and **632.41 seconds** for the defended CNN on my Apple M2 MacBook Pro.

## Setup

The original experiments used macOS, Python 3.14.4, PyTorch 2.11.0, and the MPS backend. The pinned dependencies are in `requirements.txt`.

```bash
git clone https://github.com/AfonsoAzevedo/ds312-adversarial-ml.git
cd ds312-adversarial-ml
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.prepare_data
```

The training scripts require Apple MPS as implemented; final evaluation also supports CPU or CUDA with a compatible PyTorch installation.

## Check the saved results

Both selected checkpoints and the final evaluation records are included. To check them **without retraining or rerunning test attacks**, use:

```bash
python -m scripts.verify_frozen_artifacts
python -m scripts.check_checkpoint_loading
```

These checks validate the archived checkpoints, data splits, training histories, and reported measurements. They do not repeat test-set inference.

## Recreate the figures

The three figures used in the paper can be regenerated directly from the saved results and training logs:

```bash
python -m scripts.figures_for_report
```

The PNG and PDF files are saved in `results/final_evaluation/figures/`. Additional evaluation plots and adversarial-example illustrations can be regenerated with:

```bash
python -m src.plot_final_results
```

Neither command retrains a model or runs attacks.

## Reproduce training and evaluation (optional)

**Use a separate disposable copy of the repository.** It already includes the published checkpoints, training histories, and evaluation records; move those existing outputs out of the disposable copy before rerunning. The scripts deliberately refuse to overwrite the original experiment artifacts. Do not delete or replace the published records in the main repository.

After setting up that copy and removing its previous generated outputs, the training and validation sequence is:

```bash
python -m src.prepare_data
python -m src.train_baseline
python -m src.verify_baseline
python -m src.test_fgsm
python -m src.test_pgd
python -m src.train_adversarial --smoke-test
python -m src.train_adversarial
python -m src.verify_adversarial
```

To conduct a new, independently locked evaluation **in that disposable copy only**:

```bash
python -m src.evaluate_final validate
python -m src.evaluate_final lock --test-size 10000 --batch-size 64 --pgd-steps 20 --pgd-restarts 2 --rationale "PGD-20 matched PGD-40 on validation and required less time."
python -m src.evaluate_final test
python -m scripts.figures_for_report
```

Hardware and software differences may prevent an independent retraining run from reproducing every reported number exactly. The archived results are the measurements reported in the paper.

## Repository structure

- `src/` - CNN, dataset preparation, attacks, training, evaluation, and tests.
- `scripts/` - Saved-result checks and figure generation.
- `splits/` - Dataset split and validation-monitor indices.
- `checkpoints/` - Selected standard and adversarially trained CNNs.
- `logs/` - Training configurations, histories, and verification records.
- `results/final_evaluation/` - Locked protocol, test results, tables, and figures.

## Limitations

The results measure resistance to the **specific FGSM and PGD attacks tested**, not guaranteed robustness to every attack. I used one dataset, one architecture, and one training seed. Stronger evaluations or additional runs could produce different results.
