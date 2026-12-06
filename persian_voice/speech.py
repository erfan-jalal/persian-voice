import wave
from io import BytesIO
from textwrap import wrap
from threading import Lock
from typing import TYPE_CHECKING

from .config import Settings
from .persian_text import normalize_for_speech

if TYPE_CHECKING:
    from piper import PiperVoice


class NoSpeakableText(Exception):
    pass


def prepare_spoken_text(text: str) -> str:
    spoken = normalize_for_speech(text)
    if not any(character.isalpha() and "\u0600" <= character <= "\u06ff" for character in spoken):
        raise NoSpeakableText
    return spoken


class PersianVoice:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._voice: PiperVoice | None = None
        self._lock = Lock()

    def synthesize(self, text: str) -> bytes:
        spoken = prepare_spoken_text(text)
        from piper import PiperVoice, SynthesisConfig

        # Loading and inference share a lock to limit each model to a single request.
        with self._lock:
            if self._voice is None:
                self._voice = PiperVoice.load(
                    self.settings.tts_model, config_path=self.settings.tts_config, use_cuda=False
                )
            voice = self._voice
            if not 0 <= self.settings.tts_speaker < voice.config.num_speakers:
                raise ValueError("VOICE_TTS_SPEAKER is outside the model's speaker IDs")
            config = SynthesisConfig(speaker_id=self.settings.tts_speaker)
            sample_rate = voice.config.sample_rate
            pause = bytes(int(sample_rate * 0.15) * 2)
            output = BytesIO()
            wrote_audio = False
            blocks = (block for line in spoken.splitlines() for block in wrap(line, width=280))
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                for block in blocks:
                    for chunk in voice.synthesize(block, syn_config=config):
                        audio = chunk.audio_int16_bytes
                        if not audio:
                            continue
                        if wrote_audio:
                            wav.writeframesraw(pause)
                        wav.writeframesraw(audio)
                        wrote_audio = True
            if not wrote_audio:
                raise NoSpeakableText

        return output.getvalue()
