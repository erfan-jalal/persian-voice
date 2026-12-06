"""Run OmniVoice in a local child process using its configured environment."""

import base64
import json
import os
import subprocess
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from typing import TextIO

from .config import ROOT
from .speech import NoSpeakableText

INSTRUCTIONS = {"female": "female, young adult", "male": "male, middle-aged"}
SEED = 4206
DEFAULT_STEPS = 32


class OmniVoice:
    def __init__(self, python: Path, model: Path) -> None:
        self.python = python
        self.model = model
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self._responses: Queue[str | None] = Queue()

    def is_available(self) -> bool:
        files = ("config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/config.json")
        return self.python.is_file() and all((self.model / file).is_file() for file in files)

    def _start(self) -> None:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
        self._process = subprocess.Popen(
            [str(self.python), "-B", "-u", "-m", "persian_voice.omni_worker", str(self.model)],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            encoding="utf-8", bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self._responses = Queue()
        assert self._process.stdout is not None
        Thread(target=read_responses, args=(self._process.stdout, self._responses), daemon=True).start()

    def synthesize(self, text: str, speaker: str) -> bytes:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._stop()
                self._start()
            assert self._process is not None and self._process.stdin is not None
            try:
                self._process.stdin.write(json.dumps({"text": text, "speaker": speaker}, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                line = self._responses.get(timeout=180)
                if line is None:
                    raise RuntimeError("OmniVoice worker exited before returning audio")
                response = json.loads(line)
                if response.get("error") == "unreadable-text":
                    raise NoSpeakableText
                if response.get("error"):
                    raise RuntimeError("OmniVoice synthesis failed in the local worker")
                return base64.b64decode(response["audio"], validate=True)
            except Empty as exc:
                self._stop()
                raise TimeoutError("OmniVoice did not respond within 180 seconds") from exc
            except NoSpeakableText:
                raise
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                self._stop()
                raise

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def close(self) -> None:
        with self._lock:
            self._stop()


def read_responses(output: TextIO, responses: Queue[str | None]) -> None:
    try:
        with output:
            for line in output:
                responses.put(line)
    finally:
        responses.put(None)
