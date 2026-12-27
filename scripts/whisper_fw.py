#!/usr/bin/env python3
"""Whisper без Mac: движок faster-whisper для transcribe_voice.py.

Работает на Windows и Linux — на видеокарте NVIDIA, а без неё на процессоре.
Внешний сервис и обёртка transcribe.sh не нужны: модель загружается один раз
внутри процесса и живёт до конца прогона.

  pip install -r requirements-whisper.txt
  python scripts/transcribe_voice.py --all
  python scripts/whisper_fw.py запись.ogg          # проверить один файл

Настройки — переменными окружения:
  VK_WHISPER_MODEL    модель (по умолчанию large-v3)
  VK_WHISPER_DEVICE   auto | cuda | cpu
  VK_WHISPER_COMPUTE  тип вычислений; по умолчанию int8_float16 на видеокарте
                      (large-v3 занимает около 3 ГБ видеопамяти) и int8 на
                      процессоре
  VK_WHISPER_BATCH    сколько кусков записи считать разом (по умолчанию 8);
                      меньше — экономнее по памяти, но медленнее
"""
import os
import re
import sys
from pathlib import Path

MODEL = os.environ.get("VK_WHISPER_MODEL", "large-v3")
DEVICE = os.environ.get("VK_WHISPER_DEVICE", "auto")
COMPUTE = os.environ.get("VK_WHISPER_COMPUTE", "")
BATCH = int(os.environ.get("VK_WHISPER_BATCH", "8"))

# Заготовки из субтитров, на которых whisper учился: он выдумывает их на тишине
# и смехе. Сверяется сегмент ЦЕЛИКОМ, а не вхождение: «подписывайтесь на канал»
# внутри живой фразы — это речь, и вырезать её нельзя.
BOILERPLATE_SEGMENT = re.compile(
    r"\W*(?:(?:редактор\s+)?субтитр(?:ы|ов)\b.{0,60}|корректор\b.{0,40}|"
    r".{0,40}(?:dimatorzok|amara\.org).{0,20}|продолжение\s+следует|"
    r"подписывайтесь\s+на\s+(?:мой\s+|наш\s+)?канал|"
    r"спасибо\s+за\s+(?:просмотр|внимание)|ставьте\s+лайки)\W*",
    re.IGNORECASE)

# Подсказка иногда попадает в текст вместо речи, и слова в этом месте потеряны.
# Признак — столько слов подсказки подряд.
LEAK_WORDS = 5
# Меньше слов в секунду — повод перепроверить: обычная речь — около двух.
MIN_WORDS_PER_SEC = 0.6
MIN_CHECKED_SEC = 8

_model = None
_dll_dirs = []            # держим ссылки: без них Windows снимет каталоги


def is_boilerplate(segment: str) -> bool:
    return bool(BOILERPLATE_SEGMENT.fullmatch(segment.strip()))


def join_segments(segments: list) -> str:
    """Текст из сегментов: без пустых и без выдуманных субтитровых заготовок."""
    kept = (s.strip() for s in segments)
    return " ".join(s for s in kept if s and not is_boilerplate(s))


def _words(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def prompt_leaked(text: str, prompt: str) -> bool:
    """В расшифровке есть кусок самой подсказки."""
    hint, said = _words(prompt), _words(text)
    n = min(LEAK_WORDS, len(hint))
    if n < 3:                     # слишком короткая, чтобы судить
        return False
    grams = {tuple(hint[i:i + n]) for i in range(len(hint) - n + 1)}
    return any(tuple(said[i:i + n]) in grams for i in range(len(said) - n + 1))


def too_few_words(text: str, seconds: float) -> bool:
    return (seconds >= MIN_CHECKED_SEC
            and len(_words(text)) / seconds < MIN_WORDS_PER_SEC)


def _add_cuda_dlls() -> None:
    """CUDA-библиотеки из pip-пакетов nvidia-* на Windows сами не находятся."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        for d in (base / "nvidia").glob("*/bin"):
            _dll_dirs.append(os.add_dll_directory(str(d)))
            # ctranslate2 грузит их обычным LoadLibrary, который смотрит в PATH.
            os.environ["PATH"] = f"{d}{os.pathsep}{os.environ['PATH']}"


def pick_device(requested: str, cuda_count: int, compute: str = "") -> tuple:
    """(устройство, тип вычислений)."""
    device = requested
    if device == "auto":
        device = "cuda" if cuda_count else "cpu"
    return device, compute or ("int8_float16" if device == "cuda" else "int8")


def load():
    """Модель; первый вызов скачивает её (large-v3 — около 3 ГБ)."""
    global _model
    if _model is None:
        _add_cuda_dlls()
        import ctranslate2                           # noqa: PLC0415
        from faster_whisper import BatchedInferencePipeline, WhisperModel  # noqa: PLC0415
        device, compute = pick_device(
            DEVICE, ctranslate2.get_cuda_device_count(), COMPUTE)
        print(f"whisper: {MODEL}, {device}, {compute}", flush=True)
        # Пакетный режим режет запись по паузам и считает куски независимо:
        # ошибка не тянется дальше, и выходит примерно вдвое быстрее. Обратная
        # сторона: подсказка подаётся на каждый кусок, а не только на первые
        # 30 секунд, и чаще вытесняет речь — поэтому по умолчанию её нет.
        _model = BatchedInferencePipeline(
            WhisperModel(MODEL, device=device, compute_type=compute))
    return _model


def _decode(ogg: Path, prompt: str, language: str) -> tuple:
    """(текст, длительность в секундах)."""
    segments, info = load().transcribe(
        str(ogg), language=language, initial_prompt=prompt or None,
        # Те же выводы, что и для MLX (docs/transcription-settings.md):
        # temperature-fallback срывает whisper в повтор, поэтому ровно 0.
        temperature=0.0, beam_size=5, batch_size=BATCH,
        # Тишина вырезается до распознавания — на ней и рождаются заготовки.
        vad_filter=True)
    return join_segments([s.text for s in segments]), info.duration


def transcribe(ogg: Path, prompt: str = "", language: str = "ru") -> str:
    """Расшифровка одного файла. Пустая строка — речи в записи нет."""
    text, seconds = _decode(ogg, prompt, language)
    if not prompt:
        return text
    leaked = prompt_leaked(text, prompt)
    if leaked or too_few_words(text, seconds):
        # Без подсказки имена узнаются хуже, зато речь не теряется.
        again, _ = _decode(ogg, "", language)
        if leaked or len(_words(again)) > len(_words(text)):
            return again
    return text


def settings_version() -> str:
    """Метка для меты: чем именно сделан транскрипт."""
    return f"fw2-{Path(MODEL).name}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("укажи файл: python scripts/whisper_fw.py запись.ogg")
    print(transcribe(Path(sys.argv[1])))
