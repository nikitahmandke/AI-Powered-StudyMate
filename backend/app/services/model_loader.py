"""Manifest-driven local model loader with lazy loading for memory-constrained Windows CPU."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from app.core.config import get_settings

if TYPE_CHECKING:
    import xgboost as xgb


class StudyMateModelManager:
    """Thread-safe lazy model manager reading best_models_manifest.json from D:\\."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flant5_infer_lock = threading.RLock()
        self._manifest: dict[str, Any] | None = None
        self._classifier_bundle: tuple[Any, Any] | None = None
        self._trocr_bundle: tuple[Any, Any] | None = None
        self._rapidocr_engine: Any | None = None
        self._embedder_bundle: tuple[Any, Any] | None = None
        self._flant5_bundle: tuple[Any, Any] | None = None
        self._planner_booster: xgb.Booster | None = None
        self._progress_booster: xgb.Booster | None = None
        self._whisper_models: dict[str, Any] = {}

    def get_manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            settings = get_settings()
            manifest_path = settings.ml_data_root / "checkpoints" / "best_models_manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(f"Best models manifest missing at {manifest_path}")
            self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return self._manifest

    def _load_hf_local_first(self, loader_cls: Any, model_id_or_path: Any, **kwargs: Any) -> Any:
        """Load HF model/tokenizer from local cache first so hub checks never stall offline/CPU runs."""
        try:
            return loader_cls.from_pretrained(model_id_or_path, local_files_only=True, **kwargs)
        except Exception:
            return loader_cls.from_pretrained(model_id_or_path, **kwargs)

    def _configure_torch_cpu(self) -> None:
        import torch

        settings = get_settings()
        if not torch.cuda.is_available():
            torch.set_num_threads(settings.cpu_threads)

    def get_classifier(self) -> tuple[Any, Any]:
        """Load fine-tuned DistilBERT subject classifier from best_models_manifest.json."""
        with self._lock:
            if self._classifier_bundle is None:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._configure_torch_cpu()
                manifest = self.get_manifest()
                b_info = manifest["selected_models"]["B_classifier"]
                ckpt_path = Path(b_info["checkpoint"])
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"DistilBERT checkpoint not found at {ckpt_path}")
                tok = self._load_hf_local_first(AutoTokenizer, ckpt_path)
                model = self._load_hf_local_first(AutoModelForSequenceClassification, ckpt_path).to("cpu")
                model.eval()
                self._classifier_bundle = (tok, model)
            return self._classifier_bundle

    def get_rapidocr(self) -> Any:
        """Lazy-load cached CPU ONNX RapidOCR tuned for multi-page upright notes (no redundant angle cls)."""
        with self._lock:
            if self._rapidocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR

                settings = get_settings()
                threads = min(4, max(1, settings.cpu_threads // 2))
                self._rapidocr_engine = RapidOCR(
                    use_cls=False,
                    intra_op_num_threads=threads,
                    inter_op_num_threads=1,
                )
            return self._rapidocr_engine

    def get_trocr(self) -> tuple[Any, Any]:
        """Lazy-load selected TrOCR-small handwritten OCR model."""
        with self._lock:
            if self._trocr_bundle is None:
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                self._configure_torch_cpu()
                manifest = self.get_manifest()
                a_info = manifest["selected_models"]["A_ocr_handwritten"]
                model_id_or_path = a_info["checkpoint"]
                proc = self._load_hf_local_first(TrOCRProcessor, model_id_or_path, use_fast=False)
                model = self._load_hf_local_first(VisionEncoderDecoderModel, model_id_or_path).to("cpu")
                model.eval()
                self._trocr_bundle = (proc, model)
            return self._trocr_bundle

    def unload_trocr(self) -> None:
        """Release TrOCR from RAM when idle on memory-constrained laptops."""
        with self._lock:
            self._trocr_bundle = None
        gc.collect()

    def get_embedder(self) -> tuple[Any, Any]:
        """Load shared fine-tuned BAAI/bge-small-en-v1.5 + LoRA checkpoint from manifest."""
        with self._lock:
            if self._embedder_bundle is None:
                from peft import PeftModel
                from transformers import AutoModel, AutoTokenizer

                self._configure_torch_cpu()
                manifest = self.get_manifest()
                cdh_info = manifest["selected_models"]["CDH_embeddings"]
                ckpt_path = Path(cdh_info["checkpoint"])
                base_id = "BAAI/bge-small-en-v1.5"
                tok = self._load_hf_local_first(AutoTokenizer, base_id)
                base_mod = self._load_hf_local_first(AutoModel, base_id).to("cpu")
                if ckpt_path.exists():
                    model = PeftModel.from_pretrained(base_mod, ckpt_path).to("cpu")
                else:
                    model = base_mod
                model.eval()
                self._embedder_bundle = (tok, model)
            return self._embedder_bundle

    def get_flant5(self, adapter_name: str = "rag_qa") -> tuple[Any, Any]:
        """Load single shared flan-t5-small base model and switch between rag_qa / quiz_gen LoRA adapters."""
        with self._lock:
            if self._flant5_bundle is None:
                from peft import PeftModel
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                self._configure_torch_cpu()
                manifest = self.get_manifest()
                rag_ckpt = Path(manifest["selected_models"]["H_rag_qa"]["checkpoint"])
                quiz_ckpt = Path(manifest["selected_models"]["F_quiz_gen"]["checkpoint"])
                base_id = "google/flan-t5-small"
                tok = self._load_hf_local_first(AutoTokenizer, base_id)
                base_mod = self._load_hf_local_first(AutoModelForSeq2SeqLM, base_id).to("cpu")
                peft_mod = PeftModel.from_pretrained(base_mod, rag_ckpt, adapter_name="rag_qa")
                if quiz_ckpt.exists():
                    peft_mod.load_adapter(str(quiz_ckpt), adapter_name="quiz_gen")
                peft_mod.eval()
                self._flant5_bundle = (tok, peft_mod)
            tok, peft_mod = self._flant5_bundle
            peft_mod.set_adapter(adapter_name)
            return tok, peft_mod

    @contextmanager
    def use_flant5(self, adapter_name: str = "rag_qa") -> Iterator[tuple[Any, Any]]:
        """Serialize FLAN-T5 adapter switching and generation across concurrent threads."""
        with self._flant5_infer_lock:
            tok, peft_mod = self.get_flant5(adapter_name=adapter_name)
            yield tok, peft_mod

    def get_planner_booster(self) -> xgb.Booster:
        """Load trained XGBoost study priority Booster from manifest."""
        with self._lock:
            if self._planner_booster is None:
                import xgboost as xgb

                manifest = self.get_manifest()
                ckpt = Path(manifest["selected_models"]["E_planner"]["checkpoint"])
                booster = xgb.Booster()
                booster.load_model(str(ckpt))
                self._planner_booster = booster
            return self._planner_booster

    def get_progress_booster(self) -> xgb.Booster:
        """Load trained Stage-1 XGBoost mastery/progress Booster from manifest."""
        with self._lock:
            if self._progress_booster is None:
                import xgboost as xgb

                manifest = self.get_manifest()
                ckpt = Path(manifest["selected_models"]["G_progress_tracking"]["stage1_xgb"]["checkpoint"])
                booster = xgb.Booster()
                booster.load_model(str(ckpt))
                self._progress_booster = booster
            return self._progress_booster

    def get_whisper(self, model_size: str = "base") -> Any:
        """Lazy-load faster-whisper CPU INT8 model ('base' or 'small') into D:\\StudyMateCache\\whisper."""
        size = model_size.lower().strip()
        if size not in {"base", "small"}:
            raise ValueError("Supported Whisper CPU models are 'base' and 'small'.")
        with self._lock:
            if size not in self._whisper_models:
                from faster_whisper import WhisperModel

                settings = get_settings()
                whisper_dir = settings.ml_cache_root / "whisper"
                whisper_dir.mkdir(parents=True, exist_ok=True)
                self._whisper_models[size] = WhisperModel(
                    size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=min(settings.cpu_threads, 8),
                    download_root=str(whisper_dir),
                )
            return self._whisper_models[size]

    def unload_whisper(self, model_size: str | None = None) -> None:
        """Unload cached Whisper model(s) from RAM after large batch processing."""
        with self._lock:
            if model_size:
                self._whisper_models.pop(model_size, None)
            else:
                self._whisper_models.clear()
            gc.collect()


_MODEL_MANAGER = StudyMateModelManager()


def get_model_manager() -> StudyMateModelManager:
    return _MODEL_MANAGER
