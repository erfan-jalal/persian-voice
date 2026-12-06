from io import BytesIO

import av
import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE = 16_000


class InvalidRecording(Exception):
    pass


class RecordingTooLong(Exception):
    pass


def decode_recording(data: bytes, max_seconds: int) -> NDArray[np.float32]:
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    parts: list[NDArray[np.float32]] = []
    samples = 0

    def append_frames(frames: list[av.AudioFrame]) -> None:
        nonlocal samples
        for frame in frames:
            samples += frame.samples
            if samples > max_seconds * SAMPLE_RATE:
                raise RecordingTooLong
            parts.append(frame.to_ndarray().reshape(-1))

    try:
        with av.open(BytesIO(data)) as container:
            if not container.streams.audio:
                raise InvalidRecording
            for frame in container.decode(audio=0):
                append_frames(resampler.resample(frame))
            if parts:
                append_frames(resampler.resample(None))
    except (av.FFmpegError, ValueError, EOFError) as exc:
        raise InvalidRecording from exc

    if not samples:
        raise InvalidRecording
    return np.concatenate(parts)
