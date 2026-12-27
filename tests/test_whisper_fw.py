"""Движок faster-whisper: всё, что проверяется без модели и видеокарты."""
import db_import
import pytest
import transcribe_voice
import whisper_fw


@pytest.mark.parametrize("requested, gpus, compute, expected", [
    ("auto", 1, "", ("cuda", "int8_float16")),
    ("auto", 0, "", ("cpu", "int8")),
    ("cpu", 1, "", ("cpu", "int8")),
    ("cuda", 1, "float16", ("cuda", "float16")),
])
def test_pick_device(requested, gpus, compute, expected):
    assert whisper_fw.pick_device(requested, gpus, compute) == expected


@pytest.mark.parametrize("segment", [
    " Субтитры сделал DimaTorzok", "Продолжение следует...",
    "Спасибо за просмотр!", "Редактор субтитров А.Семкин Корректор А.Егорова",
    "Подписывайтесь на канал!",
])
def test_invented_segments_are_dropped(segment):
    assert whisper_fw.is_boilerplate(segment)


@pytest.mark.parametrize("segment", [
    "давай завтра созвонимся и всё обсудим",
    "ну он там говорит подписывайтесь на канал, а я ему такой",
    "я вчера смотрел фильм, а там субтитры отстают",
    "спасибо",
])
def test_real_speech_is_kept(segment):
    assert not whisper_fw.is_boilerplate(segment)


def test_join_segments():
    assert whisper_fw.join_segments(
        [" Привет. ", "", " Как дела?", " Продолжение следует..."]) == "Привет. Как дела?"
    assert whisper_fw.join_segments([]) == ""


@pytest.fixture
def fw(monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe_voice, "BACKEND", transcribe_voice.FASTER_WHISPER)
    monkeypatch.setattr(transcribe_voice, "TRANS_DIR", tmp_path)
    return monkeypatch


def test_silent_recording_counts_as_done(fw, tmp_path):
    fw.setattr(whisper_fw, "transcribe", lambda ogg, prompt: "")
    ok, text, _ = transcribe_voice.whisper(tmp_path / "a.ogg", "", "1-2", 3.0)
    assert ok and text == ""
    assert (tmp_path / "1-2.txt").exists()


def test_broken_file_fails_alone(fw, tmp_path):
    def broken(ogg, prompt):
        raise ValueError("Invalid data found when processing input")
    fw.setattr(whisper_fw, "transcribe", broken)
    ok, info, _ = transcribe_voice.whisper(tmp_path / "a.ogg", "", "1-2", 3.0)
    assert not ok and "Invalid data" in info
    assert not (tmp_path / "1-2.txt").exists()


def test_gpu_failure_stops_the_run(fw, tmp_path):
    def oom(ogg, prompt):
        raise RuntimeError("CUDA failed with error out of memory")
    fw.setattr(whisper_fw, "transcribe", oom)
    with pytest.raises(RuntimeError):
        transcribe_voice.whisper(tmp_path / "a.ogg", "", "1-2", 3.0)


def test_memory_guard_leaves_other_backends_alone(fw):
    def boom():
        raise AssertionError("macOS-команды не должны вызываться")
    fw.setattr(transcribe_voice, "free_mem_pct", boom)
    transcribe_voice.memory_guard("старт")


@pytest.mark.parametrize("key, peer", [
    ("123-10-20", 123), ("-123456789-10-20", -123456789), ("2000000001-5-5", 2000000001),
])
def test_batch_peer(key, peer):
    assert db_import.batch_peer(key) == peer


PROMPT = ("Голосовое из переписки ВКонтакте Аня с «Борис». Разговорная русская "
          "речь, сленг, бытовые темы. Реплики рядом: ну ты где | уже выхожу")


@pytest.mark.parametrize("text, leaked", [
    ("Разговорная русская речь, сленг, бытовые темы. И потом мы пошли домой.", True),
    ("Ну вот, и я ему говорю, что приеду в субботу.", False),
    ("Она говорит: разговорная речь важна.", False),
    ("", False),
])
def test_prompt_leaked(text, leaked):
    assert whisper_fw.prompt_leaked(text, PROMPT) is leaked


def test_too_few_words():
    assert whisper_fw.too_few_words("Ой, всё.", 40)
    assert whisper_fw.too_few_words("", 40)
    assert not whisper_fw.too_few_words("Ой, всё.", 3)       # короткую не судим
    assert not whisper_fw.too_few_words("слово " * 80, 40)


@pytest.mark.parametrize("hinted, plain, expected", [
    ("Разговорная русская речь, сленг, бытовые темы.", "Я уже еду.", "Я уже еду."),
    ("Ой.", "Ой, я забыла тебе сказать про завтра.", "Ой, я забыла тебе сказать про завтра."),
    ("Ой.", "", "Ой."),                                      # стало хуже — не берём
])
def test_flawed_text_is_redone_without_prompt(monkeypatch, hinted, plain, expected):
    monkeypatch.setattr(whisper_fw, "_decode",
                        lambda ogg, prompt, lang: (hinted if prompt else plain, 30.0))
    assert whisper_fw.transcribe("a.ogg", PROMPT) == expected


def test_good_text_is_not_redone(monkeypatch):
    calls = []

    def decode(ogg, prompt, lang):
        calls.append(prompt)
        return "слово " * 60, 30.0
    monkeypatch.setattr(whisper_fw, "_decode", decode)
    whisper_fw.transcribe("a.ogg", PROMPT)
    assert calls == [PROMPT]


def test_no_prompt_means_no_neighbour_messages():
    assert transcribe_voice.voice_prompt("", ["уже выхожу"]) == ""
    assert "уже выхожу" in transcribe_voice.voice_prompt("Голосовое.", ["уже выхожу"])
