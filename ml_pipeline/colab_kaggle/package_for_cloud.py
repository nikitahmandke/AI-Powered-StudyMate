"""Package processed GPU datasets and ml_pipeline scripts into D:\\StudyMateData\\studymate_gpu_bundle.zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

DATA_PROCESSED = Path("D:/StudyMateData/processed")
PROJECT_ML = Path("E:/edi studymate/ml_pipeline")
OUT_ZIP = Path("D:/StudyMateData/studymate_gpu_bundle.zip")

GPU_DATASET_DIRS = [
    "module_b_classifier",
    "module_c_duplicates",
    "module_dh_scifact",
    "module_fh_qa",
]


def main() -> None:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dname in GPU_DATASET_DIRS:
            src_dir = DATA_PROCESSED / dname
            if not src_dir.exists():
                raise FileNotFoundError(f"Missing processed dataset dir: {src_dir}")
            for fpath in src_dir.rglob("*"):
                if fpath.is_file():
                    arcname = f"processed/{dname}/{fpath.relative_to(src_dir).as_posix()}"
                    zf.write(fpath, arcname)
                    file_count += 1

        for pyfile in PROJECT_ML.rglob("*.py"):
            arcname = f"ml_pipeline/{pyfile.relative_to(PROJECT_ML).as_posix()}"
            zf.write(pyfile, arcname)
            file_count += 1

    size_mb = round(OUT_ZIP.stat().st_size / (1024 ** 2), 2)
    print(f"Created {OUT_ZIP} ({file_count} files, {size_mb} MB)")


if __name__ == "__main__":
    main()
