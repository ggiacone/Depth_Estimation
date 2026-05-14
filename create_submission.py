from pathlib import Path
import numpy as np
import pandas as pd
import base64
import zlib

def encode_depth(depth: np.ndarray) -> str:
    depth = np.asarray(depth, dtype=np.float16)
    compressed = zlib.compress(depth.tobytes(), level=9)
    encoded = base64.b64encode(compressed).decode("utf-8")
    return encoded

def submission(pred_dir, out_csv):
    
    pred_dir = Path(pred_dir)
    out_csv = Path(out_csv)

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    pred_files = sorted(pred_dir.glob("test_*.npy"))

    if len(pred_files) == 0:
        print(f"WARNING: No prediction files found in {pred_dir}")

    for pred_path in pred_files:
        depth = np.load(pred_path)

        idx = pred_path.stem.split("_")[-1]
        img_id = f"test_{idx}_depth"

        encoded_depth = encode_depth(depth)

        rows.append({
            "id": img_id,
            "Depths": encoded_depth,
        })

    df = pd.DataFrame(rows, columns=["id", "Depths"])
    df.to_csv(out_csv, index=False)

    print(f"Saved submission to {out_csv}")
    print(f"Number of predictions: {len(df)}")