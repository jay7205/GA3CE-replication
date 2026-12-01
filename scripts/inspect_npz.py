import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "data" / "intermediate" / "single_frame_predictions.npz"


def inspect_npz(file_path: Path):
    if not file_path.is_file():
        print(f"Error: File not found at {file_path}")
        return

    print("=" * 65)
    print(f"NPZ INSPECTOR: {file_path.name}")
    print(f"Full Path: {file_path.resolve()}")
    print(f"File Size: {file_path.stat().st_size} bytes")
    print("=" * 65)

    with np.load(file_path) as data:
        files = data.files
        print(f"\nTotal arrays stored: {len(files)}")
        print(f"Keys: {files}\n")

        for key in files:
            arr = data[key]
            print(f"[{key}]")
            print(f"  Shape: {arr.shape} | Dtype: {arr.dtype}")
            print(f"  Min: {np.min(arr):.4f} | Max: {np.max(arr):.4f}")

            # Print content depending on size
            if arr.size <= 20:
                print(f"  Values:\n{arr}")
            else:
                print(f"  First 2 rows/elements:\n{arr[:2]}")
                print(f"  ...")
            print("-" * 50)


def main():
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        if not target.is_absolute():
            target = ROOT / target
    else:
        target = DEFAULT_FILE

    inspect_npz(target)


if __name__ == "__main__":
    main()
