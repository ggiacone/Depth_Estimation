# CIL Monocular Depth Estimation

This repository contains a monocular depth estimation project for ETH Zurich’s Computational Intelligence Lab. It predicts a depth map from a single RGB image and saves the results in the required Kaggle submission format.

The main code is in `monodepth_NeuralNinjas.ipynb`. It includes dataset loading, augmentation, model definitions, training loops, evaluation, inference, and submission creation.

## Repository Structure

```text
.
|-- create_submission.py          # Converts saved .npy depth predictions into a submission CSV
|-- environment.yml               # Conda environment definition
|-- monodepth_NeuralNinjas.ipynb  # Main notebook for training, evaluation, and inference
|-- split_indices/                # Saved train/validation/test split indices
|-- submissions/                  # Generated submission CSV files
|-- weights/                      # Trained model weights
`-- preds/                        # Generated prediction .npy files, ignored by git
```

## Environment Setup

Create the conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate cil
```

Register the environment as a Jupyter kernel if needed:

```bash
python -m ipykernel install --user --name cil --display-name "Python (cil)"
```

Start JupyterLab:

```bash
jupyter lab
```

## Data Layout

The notebook expects the CIL monocular depth dataset to contain paired RGB images and depth files for training. The training folder is split into 80% training, 10% validation, and the remaining 10% held-out evaluation/test split. The split is created with seed `42` and saved in `split_indices/` for reproducible reuse.

```text
data/
|-- train/
|   |-- *_rgb.png
|   `-- *_depth.npy
`-- test/
    `-- *_rgb.png
```

No separate mask file is required. `SimpleDepthDataset` creates the `mask` tensor from the depth map with `depth > 0`, so invalid or missing depth pixels are ignored by the loss and evaluation. For Kaggle test images, `is_test=True` creates zero-filled placeholder `depth` and `mask` tensors because no ground-truth depth is available.

In `monodepth_NeuralNinjas.ipynb`, update these paths before running training or inference:

```python
DATA_ROOT = Path("./data/train")
path_test = Path("./data/test")
```

## Models

The notebook implements and evaluates several architectures:

- `TinyUNet`
- `TinyUNetDilation`
- `TinyViTEncoderCNNDecoder`
- `TinyDPT`
- `TinyDPT` with knowledge distillation
- `Pretrained_DPT` using `google/vit-base-patch16-384`
- `ResNet50TinyDPT` hybrid model

The final selected checkpoints are stored in `weights/final_results/`. These are the model weights used for the reported evaluation results and for submission generation.

The `create_all_models()` helper returns a list containing all final model entries. Use the list index to select a specific model; the indices map to models as follows:

| Index | Model |
| ---: | --- |
| `0` | Tiny U-Net |
| `1` | Dilated Tiny U-Net |
| `2` | TinyViT Encoder with CNN Decoder |
| `3` | TinyDPT |
| `4` | TinyDPT_Distillation |
| `5` | Pretrained DPT |
| `6` | ResNet50-TinyDPT Hybrid  |

## Training

Open `monodepth_NeuralNinjas.ipynb` and run the setup, dataset, model, and selected training cells. The notebook uses:

- Image size: `384`
- SILog loss
- AdamW optimizer
- Cosine annealing learning-rate scheduling
- Optional mixed precision when supported

Training sections are wrapped in triple-quoted blocks. To train a specific model, uncomment the corresponding block before running it.

During training, the best checkpoint for each model is saved under `weights/`, for example `weights/tinyUNet.pth`, `weights/tinyUNet_dil.pth`, or `weights/tinyDPT.pth`. After training, the checkpoints selected for final evaluation were collected in `weights/final_results/`.

## Evaluation

The notebook provides `create_all_models()` and `evaluate_all_models(...)` helpers to load final checkpoints and compare models on the held-out test split.

Example results stored in the notebook include:

| Model | Avg SILog Loss |
| --- | ---: |
| Tiny U-Net | 1.288017 |
| Dilated Tiny U-Net | 1.183964 |
| TinyViT Encoder with CNN Decoder | 0.949600 |
| TinyDPT | 0.821655 |
| TinyDPT with Distillation | 0.732564 |
| Pretrained DPT | 0.252764 |
| Hybrid ResNet50-TinyDPT |  0.273424 |

## Creating Submissions

Inference in the notebook writes one `.npy` depth map per test image into `preds/<model_name>/`. The helper in `create_submission.py` compresses and base64-encodes those files into the final CSV format.

From Python:

```python
from create_submission import submission

submission(
    pred_dir="./preds/dilated_tiny_u_net",
    out_csv="./submissions/dilated_tiny_u_net_submission.csv",
)
```

The notebook also includes `run_prediction_for_one_model(...)` and `run_predictions_for_all_models(...)` to load weights, generate predictions, and create submission files automatically.

## Notes

- `split_indices/` stores fixed train, validation, and test splits for reproducible evaluation.
- `weights/Old/` contains older experimental checkpoints.
- `submissions/` contains final CSV submissions from different models.
- The pretrained ViT and ResNet models may download weights the first time they are created.

## AI Usage Declaration

Tool used: [Gemini 3 Pro, GPT 5.5]<br>
Files affected: [monodepth_NeuralNinjas.ipynb, create_submission.py]<br>
Purpose: [Used for Debug, Submission/Evaluation Setup, Training Loop Setup and Optimizations]
