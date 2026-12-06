import os
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from .audio import SAMPLE_RATE, decode_recording
from .config import MAX_RECORDING_SECONDS, Settings
from .persian_text import normalize_for_display

if TYPE_CHECKING:
    from faster_whisper import WhisperModel


def add_bundled_cuda_to_path() -> None:
    # The optional Windows CUDA PyTorch wheel keeps its NVIDIA DLLs in torch/lib.
    if os.name != "nt":
        return
    spec = find_spec("torch")
    if spec is None or spec.origin is None:
        return
    library_dir = Path(spec.origin).parent / "lib"
    path = os.environ.get("PATH", "").split(os.pathsep)
    if (library_dir / "cublas64_12.dll").is_file() and str(library_dir) not in path:
        os.environ["PATH"] = os.pathsep.join(filter(None, (*path, str(library_dir))))


class PersianTranscriber:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: WhisperModel | None = None
        self._lock = Lock()

    def _load_model(self) -> "WhisperModel":
        if self.settings.stt_device == "cuda":
            add_bundled_cuda_to_path()
        from faster_whisper import WhisperModel

        return WhisperModel(
            str(self.settings.stt_dir),
            device=self.settings.stt_device,
            compute_type=self.settings.stt_compute_type,
            local_files_only=True,
        )

    def transcribe(self, data: bytes) -> tuple[str, float]:
        # Allow a short delay between the browser's stop timer and final audio packet.
        samples = decode_recording(data, MAX_RECORDING_SECONDS + 2)
        with self._lock:
            if self._model is None:
                self._model = self._load_model()
            segments, _ = self._model.transcribe(
                samples,
                language="fa",
                task="transcribe",
                beam_size=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 650},
            )
            text = " ".join(
                segment.text.strip()
                for segment in segments
                if segment.compression_ratio <= 2.4
            )
        return normalize_for_display(text), round(samples.size / SAMPLE_RATE, 2)
