# CIL Monocular Depth Estimation

## AI Usage Declaration

Tool used: [Gemini 3 Pro, GPT 5.5]<br>
Files affected: [monodepth_NeuralNinjas.ipynb, create_submission.py]<br>
Purpose: [Used for Debug, Submission/Evaluation Setup, Training Loop Optimizations]

This repository contains the work for a monocular depth estimation project developed for the ETH Zurich Computational Intelligence Lab (CIL). The goal is to predict a dense depth map from a single RGB image and export predictions in the required Kaggle submission format.

The main implementation lives in `monodepth_NeuralNinjas.ipynb`. It includes dataset loading, augmentation, model definitions, training loops, evaluation, inference, and submission creation.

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

The `data/` and `preds/` directories are ignored by git. Place the challenge data locally under `data/` or update the paths in the notebook to match your machine.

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

The notebook expects the CIL monocular depth dataset to contain paired RGB images and depth files. A typical local layout is:

```text
data/
|-- train/
|   |-- *_rgb.png
|   `-- *_depth.npy
`-- test/
    `-- *_rgb.png
```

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

Final model checkpoints are stored in `weights/final_results/` and are used by the evaluation and inference helper functions in the notebook.

## Training

Open `monodepth_NeuralNinjas.ipynb` and run the setup, dataset, model, and selected training cells. The notebook uses:

- Image size: `384`
- SILog loss for supervised depth training
- AdamW optimizer
- Cosine annealing learning-rate scheduling
- Optional mixed precision when supported

Some training cells are wrapped in triple-quoted blocks. Uncomment the desired block before running a specific model training section.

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
| Hybrid ResNet50-TinyDPT | 0.291899 |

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
- `submissions/` contains generated CSV submissions from different models.
- The pretrained ViT and ResNet models may download weights the first time they are created.
