"""Import exported Colab/Kaggle checkpoints & eval artifacts back into D:\\StudyMateData."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from ml_pipeline.select_best_checkpoints import select_best

DATA_ROOT = Path("D:/StudyMateData")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=Path, default=DATA_ROOT / "studymate_trained_checkpoints.zip")
    args = parser.parse_args()

    if not args.zip_path.exists():
        raise FileNotFoundError(f"Cloud checkpoint bundle not found at {args.zip_path}")

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            for prefix in ("checkpoints/", "logs/", "eval_reports/"):
                if member.startswith(prefix):
                    dest = DATA_ROOT / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break

    manifest = select_best()
    print("Imported cloud artifacts and updated best_models_manifest.json:")
    print(manifest["selected_models"].keys())


if __name__ == "__main__":
    main()
