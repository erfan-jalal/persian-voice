"""Offline Persian TTS comparison. No HTTP service or external audio input."""

import argparse
import csv
import io
import json
import math
import random
import statistics
import sys
import time
import unicodedata
import wave
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from persian_voice.config import Settings
from persian_voice.omni_voice import INSTRUCTIONS, SEED
from persian_voice.omni_worker import load_omni
from persian_voice.tiny_ava import SPEAKERS, TinyAva
from persian_voice.persian_text import normalize_for_speech

CASES = json.loads(Path(__file__).with_name("tts_cases.json").read_text(encoding="utf-8"))
PIPER_SPEAKERS = {"fleurs": 0, "gptinformal": 1, "mana": 2, "psd_M04": 3, "psd_M12": 4, "psd_M27": 5, "psd_M40": 6}


def load_piper():
    import numpy as np
    from piper import PiperVoice
    from persian_voice.speech import PersianVoice

    settings = Settings.from_environment()
    model = PiperVoice.load(settings.tts_model, config_path=settings.tts_config, use_cuda=False)
    for name, speaker in PIPER_SPEAKERS.items():
        rng = np.random.default_rng(SEED)
        np.random.seed(rng.integers(2**31 - 1))
        voice = PersianVoice(replace(settings, tts_speaker=speaker))
        # Share the loaded ONNX session across speaker IDs for the benchmark.
        voice._voice = model
        yield f"alifthi-{name}", voice.synthesize


def pcm_info(audio):
    import numpy as np

    with wave.open(io.BytesIO(audio), "rb") as wav:
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if not len(data) or not np.any(data):
            raise ValueError("empty or silent audio")
        return {
            "rate": wav.getframerate(),
            "duration_s": round(wav.getnframes() / wav.getframerate(), 4),
            "peak": int(np.max(np.abs(data.astype(np.int32)))),
        }


def render_cases(root, label, say, cases):
    folder = root / label
    folder.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    say("یک جمله برای گرم شدن مدل.")
    warmup = round(time.perf_counter() - started, 4)
    rows = []
    for case in cases:
        started = time.perf_counter()
        audio = say(case["text"])
        elapsed = time.perf_counter() - started
        path = folder / f"{case['id']}.wav"
        path.write_bytes(audio)
        rows.append({**case, "synthesis_s": round(elapsed, 4), **pcm_info(audio)})
    (folder / "render.json").write_text(json.dumps({"warmup_s": warmup, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{label}: {len(rows)} clips, median {statistics.median(r['synthesis_s'] for r in rows):.3f}s", flush=True)


def clean(text):
    spoken = normalize_for_speech(text)
    letters = []
    for char in unicodedata.normalize("NFC", spoken):
        category = unicodedata.category(char)
        if category.startswith("M"):
            continue
        letters.append(char if char.isalnum() else " ")
    return " ".join("".join(letters).split())


def distance(expected, actual):
    row = list(range(len(actual) + 1))
    for index, reference_item in enumerate(expected, 1):
        current = [index]
        for column, actual_item in enumerate(actual, 1):
            current.append(min(current[-1] + 1, row[column] + 1, row[column - 1] + (reference_item != actual_item)))
        row = current
    return row[-1]


def score(root):
    from persian_voice.transcription import PersianTranscriber

    judge = PersianTranscriber(Settings.from_environment())
    summary = []
    outputs = []
    for folder in sorted(root.iterdir()):
        report_path = folder / "render.json"
        if not report_path.is_file():
            continue
        run = json.loads(report_path.read_text(encoding="utf-8"))
        totals = dict(char_errors=0, chars=0, word_errors=0, words=0, term_hits=0, terms=0)
        for row in run["rows"]:
            reference = clean(row["text"])
            recognized, _ = judge.transcribe((folder / f"{row['id']}.wav").read_bytes())
            normalized = clean(recognized)
            ref_chars, out_chars = reference.replace(" ", ""), normalized.replace(" ", "")
            ref_words, out_words = reference.split(), normalized.split()
            totals["char_errors"] += distance(ref_chars, out_chars)
            totals["chars"] += len(ref_chars)
            totals["word_errors"] += distance(ref_words, out_words)
            totals["words"] += len(ref_words)
            misses = [
                term for term in row["terms"]
                if not any(clean(alias).replace(" ", "") in out_chars for alias in term.split("|"))
            ]
            totals["term_hits"] += len(row["terms"]) - len(misses)
            totals["terms"] += len(row["terms"])
            outputs.append({"voice": folder.name, **row, "recognized": recognized, "misses": misses})
        timings = sorted(row["synthesis_s"] for row in run["rows"])
        result = {
            "voice": folder.name, "clips": len(timings),
            "cer_pct": round(100 * totals["char_errors"] / totals["chars"], 2),
            "wer_pct": round(100 * totals["word_errors"] / totals["words"], 2),
            "term_hits": totals["term_hits"], "terms": totals["terms"],
            "median_s": round(statistics.median(timings), 3),
            "p95_s": timings[math.ceil(0.95 * len(timings)) - 1],
            "median_rtf": round(statistics.median(row["synthesis_s"] / row["duration_s"] for row in run["rows"]), 3),
        }
        summary.append(result)
        print(json.dumps(result), flush=True)
    if not summary:
        raise RuntimeError("no generated clips to score")
    summary.sort(key=lambda result: (result["cer_pct"], -result["term_hits"]))
    (root / "results.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("piper", "omni", "tiny", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--omni-dir", type=Path)
    parser.add_argument("--tiny-dir", type=Path)
    parser.add_argument("--omni-steps", type=int, nargs="+", default=[32])
    parser.add_argument("--voice", choices=tuple(INSTRUCTIONS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--native-normalization", action="store_true", help="Use OmniVoice text normalization")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = json.loads(args.cases.read_text(encoding="utf-8")) if args.cases else CASES
    random.seed(args.seed)
    if args.stage == "piper":
        for voice, say in load_piper():
            render_cases(args.out, voice, say, cases)
    elif args.stage == "omni":
        if args.omni_dir is None:
            parser.error("--omni-dir is required for OmniVoice")
        import torch

        print("Loading local OmniVoice weights", flush=True)
        _, say = load_omni(args.omni_dir)
        for name, instruction in INSTRUCTIONS.items():
            if args.voice is not None and name != args.voice:
                continue
            for steps in args.omni_steps:
                torch.cuda.reset_peak_memory_stats()
                label = f"omni-{name}-{steps}" + ("-native" if args.native_normalization else "")

                def render(text):
                    return say(text, instruction, steps, args.seed, args.native_normalization)

                render_cases(args.out, label, render, cases)
                print(f"{label}: CUDA peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)
    elif args.stage == "tiny":
        if args.tiny_dir is None:
            parser.error("--tiny-dir is required for tiny-ava")
        model = TinyAva(args.tiny_dir)
        for speaker in SPEAKERS:
            render_cases(args.out, f"tiny-ava-{speaker}", lambda text: model.synthesize(text, speaker), cases)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
