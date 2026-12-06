"""OmniVoice model entry point. Standard output is reserved for the pipe protocol."""

import base64
import json
import sys
import traceback
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path

from .omni_voice import DEFAULT_STEPS, INSTRUCTIONS, SEED
from .speech import NoSpeakableText, prepare_spoken_text


def load_omni(path: Path):
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(str(path), device_map="cuda:0", dtype=torch.float16)

    def render(text, instruction, steps, seed, native_normalization):
        torch.manual_seed(seed)
        audio = model.generate(
            text=text if native_normalization else prepare_spoken_text(text),
            language="fa",
            instruct=instruction,
            num_step=steps,
            speed=1.0,
            normalize_text=native_normalization,
        )[0]
        result = BytesIO()
        sf.write(result, np.asarray(audio).reshape(-1), model.sampling_rate, format="WAV", subtype="PCM_16")
        return result.getvalue()

    return model, render


def main(path: Path) -> None:
    reply = sys.stdout
    render = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            text = request["text"]
            prepare_spoken_text(text)
            instruction = INSTRUCTIONS[request["speaker"]]
            with redirect_stdout(sys.stderr):
                if render is None:
                    _, render = load_omni(path)
                audio = render(text, instruction, DEFAULT_STEPS, SEED, False)
            response = {"audio": base64.b64encode(audio).decode("ascii")}
        except NoSpeakableText:
            response = {"error": "unreadable-text"}
        except Exception:
            traceback.print_exc(file=sys.stderr)
            response = {"error": "synthesis-failed"}
        print(json.dumps(response), file=reply, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
