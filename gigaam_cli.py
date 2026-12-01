"""Расшифровка записей моделью GigaAM-v4 в srt, vtt, txt или json.

Запуск: gigaam_cli.py <формат> <каталог моделей> файл1 [файл2 ...]
Результат ложится рядом с исходником под тем же именем.
"""

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import gigaam

MODEL = "v4_rnnt"
FORMATS = ("srt", "vtt", "txt", "json")
# Длинную реплику режем на субтитры по словам, чтобы строка помещалась на экран.
MAX_CUE_CHARS = 84
# OBS пишет общий звук на дорожку 1, микрофон на дорожку 2, звук системы на дорожку 3.
# Номера ниже считают аудиопотоки файла с нуля.
SPEAKER_TRACKS = {1: "Я", 2: "Собеседник"}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list = field(default_factory=list)
    speaker: str | None = None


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
            yield seg.start, seg.end, labeled(seg, seg.text)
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
            yield chunk[0].start, chunk[-1].end, labeled(seg, " ".join(w.text for w in chunk))


def labeled(seg, text: str) -> str:
    return f"{seg.speaker}: {text}" if seg.speaker else text


def write(segments, base: Path, fmt: str) -> None:
    out = base.with_suffix(f".{fmt}")
    if fmt == "txt":
        text = "".join(f"{labeled(seg, seg.text)}\n" for seg in segments)
    elif fmt == "json":
        data = [
            {"start": s.start, "end": s.end, **({"speaker": s.speaker} if s.speaker else {}), "text": s.text}
            for s in segments
        ]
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

    def recognize(path, speaker=None):
        result = model.transcribe_longform(path, word_timestamps=True, vad=vad)
        return [Segment(s.start, s.end, s.text, s.words or [], speaker) for s in result["e2e"].segments]

    for f in files:
        print(f"-> {f}")
        if audio_streams(f) > max(SPEAKER_TRACKS):
            segments = []
            with tempfile.TemporaryDirectory() as tmp:
                for index, speaker in SPEAKER_TRACKS.items():
                    track = Path(tmp, f"{index}.wav")
                    extract(f, index, track)
                    segments += recognize(str(track), speaker)
            segments = drop_echo(segments)
            segments.sort(key=lambda s: s.start)
        else:
            segments = recognize(f)
        for one in formats:
            write(segments, Path(f), one)


def words_of(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower().replace("ё", "е"))}


def drop_echo(segments: list[Segment]) -> list[Segment]:
    """Убирает реплики микрофона, которые повторяют звук системы из колонок.

    Реплика считается эхом, если она по времени лежит внутри реплики собеседника
    и все её слова встречаются у собеседника.
    """
    me, other = SPEAKER_TRACKS[1], SPEAKER_TRACKS[2]
    others = [s for s in segments if s.speaker == other]

    def echo(seg: Segment) -> bool:
        words = words_of(seg.text)
        for o in others:
            overlap = min(seg.end, o.end) - max(seg.start, o.start)
            if overlap >= 0.5 * (seg.end - seg.start) and words <= words_of(o.text):
                return True
        return False

    return [s for s in segments if s.speaker != me or not echo(s)]


def audio_streams(path: str) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return len(out.split())


def extract(path: str, index: int, out: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", f"0:a:{index}", "-ac", "1", "-ar", "16000", str(out)],
        check=True,
    )


if __name__ == "__main__":
    main()
