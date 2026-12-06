"""CPU backend using the Persian phoneme pipeline evaluated in the benchmark."""

import json
import re
import wave
from io import BytesIO
from pathlib import Path
from textwrap import wrap
from threading import Lock

import numpy as np

from .speech import NoSpeakableText, prepare_spoken_text

FILES = ("tiny-ava-v2.json", "tiny-ava-v2.onnx", "g2p_encoder.onnx", "g2p_decoder.onnx")
SPEAKERS = {"parisa": 0, "mana": 2}
PUNCTUATION = str.maketrans("،؟؛«»", ',?;""')
CLAUSE_BOUNDARIES = re.compile(r'([,;:.!?"…])')
VOWELS = set("aeoiuɑ")
REPR_TO_IPA = dict(zip("aAeoiupbtdkgq?fvszSZ;xhCjmnlry",
                     "a ɑ e o i u p b t d k ɡ q ʔ f v s z ʃ ʒ ʒ x h tʃ dʒ m n l r j".split(), strict=True))


class TinyAva:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = Lock()
        self._engine: TinyAvaEngine | None = None

    def is_available(self) -> bool:
        return all((self.path / name).is_file() for name in FILES)

    def synthesize(self, text: str, speaker: str) -> bytes:
        spoken = prepare_spoken_text(text)
        with self._lock:
            if self._engine is None:
                self._engine = TinyAvaEngine(self.path)
            return self._engine.render(spoken, SPEAKERS[speaker])


class TinyAvaEngine:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        config = json.loads((path / FILES[0]).read_text(encoding="utf-8"))
        self.sample_rate = config["sample_rate"]
        self.ids = {symbol: index for index, symbol in enumerate(config["symbols"])}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.synthesizer, self.encoder, self.decoder = (
            ort.InferenceSession(str(path / name), options, providers=["CPUExecutionProvider"])
            for name in FILES[1:]
        )

    def _phonemize(self, clause: str) -> str:
        tokens = np.array([[*(byte + 3 for byte in clause.encode("utf-8")), 1]], dtype=np.int64)
        mask = np.ones_like(tokens)
        hidden = self.encoder.run(None, {"input_ids": tokens, "attention_mask": mask})[0]
        generated = [0]
        for _ in range(256):
            logits = self.decoder.run(None, {
                "decoder_input_ids": np.array([generated], dtype=np.int64),
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
            })[0]
            token = int(logits[0, -1].argmax())
            if token == 1:
                return bytes(item - 3 for item in generated if 3 <= item <= 258).decode("utf-8", errors="replace")
            generated.append(token)
        raise RuntimeError("tiny-ava phonemizer reached its token limit")

    def _sentence(self, sentence: str, speaker: int) -> np.ndarray | None:
        phrase = [("<bos>", 0)]
        for part in CLAUSE_BOUNDARIES.split(sentence):
            part = part.strip()
            if not part:
                continue
            if CLAUSE_BOUNDARIES.fullmatch(part):
                phrase.append((part, 0))
                continue
            for word in self._phonemize(part).split():
                phones = word_phones(word)
                if not phones:
                    continue
                if phrase[-1][0] != "<bos>" and not CLAUSE_BOUNDARIES.fullmatch(phrase[-1][0]):
                    phrase.append(("<sp>", 0))
                phrase.extend(phones)
        if not any(phone != "<bos>" and not CLAUSE_BOUNDARIES.fullmatch(phone) for phone, _ in phrase):
            return None

        phrase.append(("<eos>", 0))
        tokens, stress = zip(*[(self.ids.get(phone, self.ids["<unk>"]), weight) for phone, weight in phrase])
        samples = self.synthesizer.run(None, {
            "tokens": np.array([tokens], dtype=np.int64),
            "stress": np.array([stress], dtype=np.int64),
            "voice": np.array([speaker], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.05], dtype=np.float32),
        })[0].reshape(-1)
        peak = float(np.max(np.abs(samples)))
        return samples * (min(1.0, 0.99 / peak) if peak else 1.0)

    def render(self, spoken: str, speaker: int) -> bytes:
        # Bound clauses even for editor input that contains no punctuation.
        output = BytesIO()
        silence = bytes(round(self.sample_rate * 0.1) * 2)
        wrote_audio = False
        with wave.open(output, "wb") as handle:
            handle.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            for sentence in re.split(r"(?<=[.!?…])\s+|\n+", spoken.translate(PUNCTUATION)):
                for block in wrap(sentence, width=120, break_on_hyphens=False):
                    audio = self._sentence(block, speaker)
                    if audio is None:
                        continue
                    if wrote_audio:
                        handle.writeframesraw(silence)
                    handle.writeframesraw((audio * 32767).astype("<i2").tobytes())
                    wrote_audio = True
        if not wrote_audio:
            raise NoSpeakableText
        return output.getvalue()


def word_phones(word: str) -> list[tuple[str, int]]:
    stem, suffix = word.rsplit("-", 1) if word.endswith(("-e", "-ye")) else (word, "")
    stem = stem.replace("-", "")
    if len(stem) > 1 and stem.startswith("?") and stem[1] in "aAeoiu":
        stem = stem[1:]
    sounds = [REPR_TO_IPA[unit] for unit in stem.replace("zh", "Z") if unit in REPR_TO_IPA]
    if not sounds:
        return []
    last_vowel = next((index for index in reversed(range(len(sounds))) if sounds[index] in VOWELS), -1)
    return [(phone, int(index == last_vowel)) for index, phone in enumerate(sounds)] + [
        (REPR_TO_IPA[unit], 2 if unit == "e" else 0) for unit in suffix
    ]
