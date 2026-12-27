"""Поиск всегда с вектором: флаги search.py и хук vector_guard.py.
Все имена, даты и тексты выдуманы."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest
import search
import vector_guard as guard

SESSION = "test-session"


@pytest.fixture(autouse=True)
def own_flag_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(guard.tempfile, "gettempdir", lambda: str(tmp_path))


# ---------- search.py: вектор отключается только явно ----------

def test_default_mode_uses_vector():
    assert search.parse_args(["вопрос"]).mode == "hybrid"


@pytest.mark.parametrize("argv", [
    ["вопрос", "--mode", "fts"],
    ["вопрос", "--no-vector", "--mode", "hybrid"],
    ["вопрос", "--no-vector", "--mode", "vector"],
])
def test_words_only_needs_one_clear_flag(argv):
    with pytest.raises(SystemExit) as e:
        search.parse_args(argv)
    assert e.value.code == 2


def test_no_vector_flag_switches_to_words():
    assert search.parse_args(["вопрос", "--no-vector"]).mode == "fts"
    assert search.parse_args(["вопрос", "--no-vector", "--mode", "fts"]).mode == "fts"


class FakeConn:
    """Отдаёт заранее заданные ответы по очереди."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def execute(self, *_):
        return self

    def fetchone(self):
        return self.answers.pop(0)


def problem(monkeypatch, *answers, embed=lambda q: "[1]"):
    monkeypatch.setattr(search, "embed_query", embed)
    return search.vector_problem(FakeConn(*answers), search.parse_args(["вопрос"]))


def test_vector_ready(monkeypatch):
    assert problem(monkeypatch, (True,), (10, 0)) == (search.MARK_ON, "")


def test_missing_vectors_are_counted_out_loud(monkeypatch):
    mark, text = problem(monkeypatch, (True,), (10, 3))
    assert mark == search.MARK_ON and "3 из 10" in text


def test_no_silent_fallback(monkeypatch):
    def down(_):
        raise OSError("connection refused")
    assert problem(monkeypatch, (True,), embed=down)[0] == ""
    assert problem(monkeypatch, (True,), (10, 10))[0] == ""
    assert problem(monkeypatch, (False,))[0] == search.MARK_NOT_BUILT


def test_empty_selection_is_not_a_vector_problem(monkeypatch):
    assert problem(monkeypatch, (True,), (0, 0)) == (search.MARK_ON, "")


# ---------- search.py: широкие вопросы ----------

def test_periods_stay_inside_bounds():
    assert search.periods(dt.date(2013, 5, 7), dt.date(2015, 2, 1), "year") == [
        ("2013", "2013-05-07", "2013-12-31"),
        ("2014", "2014-01-01", "2014-12-31"),
        ("2015", "2015-01-01", "2015-02-01")]
    assert search.periods(dt.date(2013, 12, 30), dt.date(2014, 1, 2), "month") == [
        ("2013-12", "2013-12-30", "2013-12-31"),
        ("2014-01", "2014-01-01", "2014-01-02")]


def row(peer, text, score=0.0):
    day = dt.datetime(2014, 1, 1)
    return (peer, "Борис", day, day, 1, text, score, 1, None, "messages")


def test_merge_lifts_what_both_wordings_found():
    a, b, c = row(1, "а"), row(2, "б"), row(3, "в")
    got = search.merge([[a, b], [c, b]], 3)
    assert got[0][0] == 2                    # второй в обеих выдачах — выше всех
    assert len(got) == 3 and len(got[0]) == len(a)


CHUNK = ("Переписка с Борис, 1 января 2014 года.\n"
         "Аня (я) (12:30): хочу однажды построить лодку\n"
         "и уплыть на ней далеко\n"
         "Борис (12:31): ну и зачем (12:00): тебе это\n"
         "Аня (я) (--:--): просто так")


def test_only_own_keeps_multiline_replies_and_drops_others():
    got = search.only_own(CHUNK, "Аня (я)")
    assert "построить лодку" in got and "уплыть" in got and "просто так" in got
    assert "зачем" not in got and got.startswith("Переписка с Борис")


def test_only_own_drops_chunks_with_nothing_said():
    assert search.only_own("Шапка.\nАня (12:30): ага\nБорис (12:31): длинный рассказ",
                           "Аня") == ""


def test_own_label_comes_from_chunks():
    assert search.own_label(FakeConn((CHUNK,))) == "Аня (я)"
    assert search.own_label(FakeConn(None)) is None


# ---------- vector_guard.py ----------

def bash(command, **extra):
    return {"hook_event_name": "PreToolUse", "session_id": SESSION,
            "tool_name": "Bash", "tool_input": {"command": command}, **extra}


def verdict(event):
    answer = guard.decide(event)
    return answer and answer["hookSpecificOutput"]["permissionDecision"]


PSQL = "docker exec vk-archive-db psql -U vk -d vk_archive -Atc "


@pytest.mark.parametrize("command", [
    PSQL + "\"SELECT id FROM messages WHERE text ~* 'лодк'\"",
    PSQL + "\"SELECT id FROM messages m WHERE m.text ILIKE '%лодк%'\"",
    PSQL + "\"SELECT 1 FROM messages WHERE lower(text) LIKE '%лодк%'\"",
    PSQL + "\"SELECT 1 FROM messages WHERE text ILIKE ANY(ARRAY['%лодк%'])\"",
    PSQL + "\"SELECT 1 FROM chunks WHERE tsv @@ to_tsquery('russian','лодка')\"",
    PSQL + "\"SELECT strpos(transcript,'лодка') FROM voice_transcripts\"",
    "ssh server 'docker exec vk-archive-db psql -c "
    "\"SELECT 1 FROM messages WHERE text ~ '\\''лодк'\\''\"'",
    PSQL + '"SELECT text FROM messages" | grep лодк',
    "grep -r лодк data/raw/messages",
    "Select-String -Path data\\processed\\exports\\1.txt -Pattern лодк",
])
def test_word_search_is_denied(command):
    assert verdict(bash(command)) == "deny"


@pytest.mark.parametrize("command", [
    PSQL + '"SELECT count(*) FROM messages"',
    PSQL + '"SELECT text FROM messages WHERE id IN (1, 2)"',
    PSQL + "\"SELECT text FROM messages WHERE sent_at::date = '2014-01-01'\"",
    PSQL + "\"SELECT m.id FROM messages m JOIN dialogs d USING (peer_id) "
           "WHERE d.name ILIKE '%борис%'\"",
    "docker exec vk-archive-db pg_isready -U vk -d vk_archive",
    "psql -h 127.0.0.1 -p 5433 -d vk_archive < db/schema.sql",
    ".venv/bin/python scripts/find_bad_transcripts.py",
    '.venv/bin/python scripts/search.py "лодка" --by year',
    "git log --oneline | grep messages",
    "grep -n messages ~/notes.txt scripts/db_import.py",
])
def test_other_work_is_not_touched(command):
    assert verdict(bash(command, cwd=str(guard.ROOT))) is None


def test_query_in_a_separate_file_is_read(tmp_path):
    (tmp_path / "q.sql").write_text(
        "SELECT id FROM messages WHERE text ~* 'лодк'", encoding="utf-8")
    (tmp_path / "ok.sql").write_text(
        "SELECT count(*) FROM messages", encoding="utf-8")
    where = tmp_path.as_posix()
    head = f'D="{where}"; ssh server "docker exec -i vk-archive-db psql" < '
    assert verdict(bash(head + '"$D/q.sql"')) == "deny"
    assert verdict(bash(head + '"$D/ok.sql"')) is None
    # Что внутри, узнать нельзя — считаем поиском.
    assert verdict(bash(head + '"$UNKNOWN_DIR/q.sql"')) == "deny"


def test_own_python_script_is_read(tmp_path):
    script = tmp_path / "mine.py"
    script.write_text("import psycopg\nq = \"SELECT 1 FROM messages "
                      "WHERE text ILIKE %s\"\n", encoding="utf-8")
    assert verdict(bash(f"python {script.as_posix()}")) == "deny"


def test_grep_tool_on_archive_is_denied():
    event = {**bash(""), "tool_name": "Grep"}
    assert verdict({**event, "tool_input": {
        "pattern": "лодк", "path": "C:\\vk\\data\\raw\\messages"}}) == "deny"
    assert verdict({**event, "tool_input": {
        "pattern": "messages", "path": "scripts"}}) is None


def searched(output, command='python scripts/search.py "лодка"', kind="PostToolUse"):
    key = "error" if kind == "PostToolUseFailure" else "tool_response"
    guard.decide({"hook_event_name": kind, "session_id": SESSION, "tool_name": "Bash",
                  "tool_input": {"command": command}, key: output})


SQL = PSQL + "\"SELECT id FROM messages WHERE text ~* 'лодк'\""


def test_vector_search_opens_the_way_until_next_question():
    assert verdict(bash(SQL)) == "deny"
    searched({"stdout": "[vector:on]\n«лодка» · режим hybrid", "stderr": ""})
    assert verdict(bash(SQL)) is None
    assert verdict({**bash(SQL), "session_id": "другой сеанс"}) == "deny"
    guard.decide({"hook_event_name": "UserPromptSubmit", "session_id": SESSION})
    assert verdict(bash(SQL)) == "deny"


def test_nothing_found_still_counts_as_vector_search():
    searched("Exit code 1\n[vector:on]\nничего не найдено", kind="PostToolUseFailure")
    assert verdict(bash(SQL)) is None


def test_failed_or_fake_search_does_not_open_the_way():
    searched("Exit code 3\nне удалось получить вектор", kind="PostToolUseFailure")
    searched("[vector:on]", command="echo '[vector:on]'")
    assert verdict(bash(SQL)) == "deny"


def test_words_only_search_asks_the_human():
    assert verdict(bash('python scripts/search.py "лодка" --no-vector')) == "ask"


def test_hook_runs_as_a_program():
    script = Path(guard.__file__)
    run = subprocess.run([sys.executable, "-I", str(script)], capture_output=True,
                         input=json.dumps(bash(SQL, session_id="никогда-не-искал"),
                                          ensure_ascii=False).encode("utf-8"), check=True)
    out = json.loads(run.stdout)["hookSpecificOutput"]
    assert out["permissionDecision"] == "deny" and "search.py" in out["permissionDecisionReason"]
    broken = subprocess.run([sys.executable, "-I", str(script)], capture_output=True,
                            input=b"not json", check=False)
    assert broken.returncode == 1 and not broken.stdout   # не 2: 2 запретил бы команду
