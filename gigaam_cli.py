"""Расшифровка записей моделью GigaAM-v4 в srt, vtt, txt или json.

Запуск: gigaam_cli.py <формат> <каталог моделей> файл1 [файл2 ...]
Результат ложится рядом с исходником под тем же именем.
"""

import json
import sys
from pathlib import Path

import gigaam

MODEL = "v4_rnnt"
FORMATS = ("srt", "vtt", "txt", "json")
# Длинную реплику режем на субтитры по словам, чтобы строка помещалась на экран.
MAX_CUE_CHARS = 84


def timestamp(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cues(segments):
    """Делит длинную реплику по границам слов на куски примерно равной длины."""
    for seg in segments:
        if not seg.text.strip():
            continue
        if len(seg.text) <= MAX_CUE_CHARS or not seg.words:
            yield seg.start, seg.end, seg.text
            continue
        words = seg.words
        ends, total = [], 0
        for w in words:
            total += len(w.text) + 1
            ends.append(total)
        parts = -(-total // MAX_CUE_CHARS)
        cuts = sorted(
            {min(range(len(words) - 1), key=lambda i: abs(ends[i] - total * k / parts)) + 1 for k in range(1, parts)}
        )
        for a, b in zip([0, *cuts], [*cuts, len(words)]):
            chunk = words[a:b]
            yield chunk[0].start, chunk[-1].end, " ".join(w.text for w in chunk)


def write(segments, base: Path, fmt: str) -> None:
    out = base.with_suffix(f".{fmt}")
    if fmt == "txt":
        text = "".join(f"{seg.text}\n" for seg in segments)
    elif fmt == "json":
        data = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
        text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    elif fmt == "srt":
        text = "".join(
            f"{i}\n{timestamp(a, ',')} --> {timestamp(b, ',')}\n{t}\n\n"
            for i, (a, b, t) in enumerate(cues(segments), 1)
        )
    else:
        text = "WEBVTT\n\n" + "".join(
            f"{timestamp(a, '.')} --> {timestamp(b, '.')}\n{t}\n\n" for a, b, t in cues(segments)
        )
    out.write_text(text, encoding="utf-8")
    print(f"   {out}")


def main() -> None:
    fmt, models_dir, *files = sys.argv[1:]
    formats = FORMATS if fmt == "all" else (fmt,)
    if not set(formats) <= set(FORMATS):
        sys.exit(f"GigaAM пишет форматы {', '.join(FORMATS)} и all, а задан {fmt}")
    model = gigaam.load_model(MODEL, download_root=models_dir)
    # Без своего VAD библиотека скачает его в ~/.cache/gigaam, мимо каталога моделей.
    vad_model = gigaam.load_model("vad", download_root=models_dir)

    def vad(audio):
        return vad_model.speech_probs(audio).numpy()

    for f in files:
        print(f"-> {f}")
        result = model.transcribe_longform(f, word_timestamps=True, vad=vad)
        for one in formats:
            write(result["e2e"].segments, Path(f), one)


if __name__ == "__main__":
    main()
