import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOC_ROOT = ROOT.parent / "VOC" / "VoiceOfCustomerAgent-Git"
STT_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json")
MAX_RECORDING_SECONDS = 120
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_TEXT_LENGTH = 4000


@dataclass(frozen=True)
class Settings:
    stt_dir: Path
    stt_device: str
    stt_compute_type: str
    tts_model: Path
    tts_speaker: int
    tiny_ava_dir: Path
    omnivoice_python: Path
    omnivoice_dir: Path

    @classmethod
    def from_environment(cls) -> "Settings":
        device = os.getenv("VOICE_STT_DEVICE", "cuda")
        if device not in {"cuda", "cpu"}:
            raise ValueError("VOICE_STT_DEVICE must be cuda or cpu")
        default_compute_type = "float16" if device == "cuda" else "int8"
        return cls(
            stt_dir=(ROOT / os.getenv("VOICE_STT_DIR", "models/givia-v3-ct2")).resolve(),
            stt_device=device,
            stt_compute_type=os.getenv("VOICE_STT_COMPUTE_TYPE", default_compute_type),
            tts_model=(ROOT / os.getenv("VOICE_TTS_MODEL", "models/alifthi/onnx/model.onnx")).resolve(),
            tts_speaker=int(os.getenv("VOICE_TTS_SPEAKER", "2")),
            tiny_ava_dir=(ROOT / os.getenv("VOICE_TINY_AVA_DIR", "models/bench-tiny-ava")).resolve(),
            omnivoice_python=(ROOT / os.getenv(
                "VOICE_OMNIVOICE_PYTHON", str(VOC_ROOT / "venv/Scripts/python.exe")
            )).resolve(),
            omnivoice_dir=(ROOT / os.getenv(
                "VOICE_OMNIVOICE_DIR", str(VOC_ROOT / "ai_models/TTS/omnivoice-weights")
            )).resolve(),
        )

    @property
    def tts_config(self) -> Path:
        return self.tts_model.with_suffix(".onnx.json")

    def has_stt_files(self) -> bool:
        return all((self.stt_dir / filename).is_file() for filename in STT_FILES)

    def has_tts_files(self) -> bool:
        return self.tts_model.is_file() and self.tts_config.is_file()
