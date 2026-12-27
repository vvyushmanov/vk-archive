#!/usr/bin/env python3
"""Хук Claude Code: не даёт агенту искать по переписке в обход вектора.

Правило «сначала search.py» агент может забыть, поэтому его держит программа.
Подключён в .claude/settings.json на три события:

  UserPromptSubmit  новый вопрос человека — отметка о поиске снимается
  PostToolUse       search.py отработал с вектором — отметка ставится
  PreToolUse        поиск по словам прямо в базе или в файлах архива без
                    отметки отклоняется, с объяснением, что запустить

Подсчёты, чтение сообщений по id и дате, поиск диалога по имени проходят
всегда: содержание по словам они не ищут. `search.py --no-vector` хук не
запрещает, а переспрашивает у человека.

Это защита от забывчивости, а не от злого умысла: команду, собранную так,
чтобы её не узнали, хук не узнает. При собственной поломке он пропускает
команду и пишет об этом в stderr — иначе ошибка здесь остановила бы всю работу.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Файл с запросом больше этого — дамп базы, а не запрос.
MAX_FILE = 1_000_000

# search.py печатает метку первой строкой. not-built тоже открывает дорогу:
# пока векторов нет, идёт установка, и смотреть тексты приходится напрямую.
MARK = re.compile(r"\[vector:(?:on|off-by-request|not-built)\]")

DATABASE = re.compile(r"vk-archive-db|vk_archive|\bpsql\b|\bpsycopg|\b5433\b", re.I)
TEXT_TABLES = re.compile(
    r"\b(?:messages|voice_transcripts|chunks|photo_analysis|analyses)\b", re.I)
# Сравнение с образцом: слева столбец, справа строка, параметр или список.
MATCH = re.compile(
    r"""(?P<left>[\w.")]+)\s*
        (?:!?~~?\*?|(?:NOT\s+)?I?LIKE|(?:NOT\s+)?SIMILAR\s+TO)\s*
        (?:(?:ANY|ALL)\s*)?\(?\s*(?:ARRAY\s*\[\s*)?(?:E|\\+)?['"$:%]""",
    re.I | re.X)
WORD_SEARCH = re.compile(
    r"@@|\b(?:websearch_|plain|phrase)?to_tsquery\s*\("
    r"|\bregexp_(?:match(?:es)?|count|like|instr)\s*\(|\b(?:strpos|position)\s*\(", re.I)
# По этим столбцам ищут диалог или тип вложения, а не содержание.
NOT_CONTENT = {"name", "sender", "kind", "url", "att_type", "source", "emb_model",
               "relname", "table_name", "column_name", "tablename", "indexname"}
PIPE_SEARCH = re.compile(
    r"\|\s*(?:\w+=\S+\s+)*(?:[ef]?grep|rg|ag|awk|findstr|select-string|sls)\b", re.I)
FILE_SEARCH = re.compile(
    r"\b(?:[ef]?grep|rg|ag|awk|findstr|select-string|sls)\b[^|;&\n]*"
    r"data[\\/]+(?:raw[\\/]+messages|processed[\\/]+exports)", re.I)
ARCHIVE_DIR = re.compile(r"data[\\/]+(?:raw[\\/]+messages|processed[\\/]+exports)", re.I)
RUNS_SEARCH = re.compile(r"\bsearch\.py\b")
NO_VECTOR = re.compile(r"\bsearch\.py\b[^\n;|&]*\s--no-vector\b")

SQL_FILE = re.compile(r"""["']([^"'\n]+\.(?:sql|py))["']|([^\s"'<>|;&()]+\.(?:sql|py))\b""",
                      re.I)
ASSIGN = re.compile(r"""(?:^|[\s;&(])(?:export\s+|\$(?:env:)?)?(\w+)\s*=\s*
                        (?:"([^"\n]*)"|'([^'\n]*)'|([^\s;&|]+))""", re.X)
VAR = re.compile(r"\$\{?(?:env:)?(\w+)\}?")

DENY = (
    "Поиск по словам в обход вектора. Сначала найдите по смыслу:\n"
    '  scripts/search.py "вопрос" "другая формулировка"\n'
    "Для вопросов «за все годы» есть --by year, для своих реплик --own. Вывод не "
    "уводите в файл: по метке [vector:on] хук видит, что поиск был. После него "
    "прямой запрос к базе разрешён до следующего вопроса человека.\n"
    "Если search.py не может получить вектор, остановитесь и скажите об этом "
    "человеку. Переписывать команду, чтобы хук её не узнал, нельзя.")
ASK = ("Агент хочет искать только по словам, без вектора: часть ответов при этом "
       "не найдётся. Разрешайте, если вы сами об этом просили.")


def flag_file(session: str) -> Path:
    """Отметка своя у каждого сеанса: чужой поиск за этот не считается."""
    safe = re.sub(r"[^\w-]", "_", session or "none")
    return Path(tempfile.gettempdir()) / "vk-archive-vector-guard" / safe


def strings(value) -> list[str]:
    """Все строки из ответа или параметров инструмента, как бы они ни лежали."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [s for item in value for s in strings(item)]
    return []


def expand(text: str) -> str:
    """Подставить переменные, заданные в той же команде: D="…"; psql < "$D/q.sql"."""
    known = {m[1]: next((g for g in m.groups()[1:] if g is not None), "")
             for m in ASSIGN.finditer(text)}
    for _ in range(3):                         # переменная может ссылаться на другую
        text = VAR.sub(lambda m: known.get(m[1], os.environ.get(m[1], m[0])), text)
    return text


def local_path(raw: str, cwd: str) -> Path:
    drive = re.match(r"^/(?:mnt/)?([a-z])/(.*)", raw)
    if drive and os.name == "nt":
        raw = f"{drive[1]}:/{drive[2]}"
    return Path(cwd or ".") / Path(raw).expanduser()


def attached(command: str, cwd: str) -> tuple[list[str], bool]:
    """Тексты запросов и скриптов, на которые ссылается команда, и признак, что
    какой-то .sql прочитать не вышло. Скрипты самого репозитория не смотрим:
    им искать по тексту положено."""
    texts, unknown = [], False
    for quoted, bare in SQL_FILE.findall(command):
        raw = quoted or bare
        path = local_path(raw, cwd)
        try:
            real = path.resolve()
            if real.is_relative_to(ROOT / "scripts") or real.is_relative_to(ROOT / "db"):
                continue
            if real.stat().st_size <= MAX_FILE:
                texts.append(real.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            unknown = unknown or raw.lower().endswith(".sql")
    return texts, unknown


def searches_words(sql: str) -> bool:
    if not TEXT_TABLES.search(sql):
        return False
    if WORD_SEARCH.search(sql):
        return True
    return any(re.split(r"[.]", m["left"])[-1].strip('")').lower() not in NOT_CONTENT
               for m in MATCH.finditer(sql))


def bypasses(tool: str, tool_input: dict, cwd: str = "") -> bool:
    """Ищет ли этот вызов слова в переписке мимо search.py."""
    if tool == "Grep":
        return bool(ARCHIVE_DIR.search(" ".join(
            str(tool_input.get(k) or "") for k in ("path", "glob"))))
    raw = "\n".join(strings(tool_input))
    command = expand(raw)
    if FILE_SEARCH.search(command):
        return True
    texts, unknown = attached(command, cwd)
    # Каждый файл — отдельно: база может упоминаться в команде, а сам запрос
    # лежать в файле, или наоборот, всё целиком в скрипте на Python.
    direct = bool(DATABASE.search(command))
    if direct and (unknown or searches_words(command)):
        return True
    if direct and TEXT_TABLES.search("\n".join([command, *texts])) \
            and PIPE_SEARCH.search(command):
        return True
    return any(searches_words(t) and (direct or DATABASE.search(t)) for t in texts)


def decide(event: dict) -> dict | None:
    """Ответ хука на событие; None — не вмешиваться."""
    kind = event.get("hook_event_name")
    flag = flag_file(event.get("session_id", ""))
    if kind == "UserPromptSubmit":
        flag.unlink(missing_ok=True)
        return None
    tool, tool_input = event.get("tool_name", ""), event.get("tool_input") or {}
    if kind in ("PostToolUse", "PostToolUseFailure"):
        # «Ничего не найдено» — это код 1, то есть неудача, но вектор работал.
        said = strings(event.get("tool_response")) + strings(event.get("error"))
        if RUNS_SEARCH.search("\n".join(strings(tool_input))) \
                and any(MARK.search(s) for s in said):
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
        return None
    if kind != "PreToolUse":
        return None
    if NO_VECTOR.search("\n".join(strings(tool_input))):
        verdict, reason = "ask", ASK
    elif not flag.exists() and bypasses(tool, tool_input, event.get("cwd", "")):
        verdict, reason = "deny", DENY
    else:
        return None
    return {"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": verdict,
        "permissionDecisionReason": reason}}


def main() -> int:
    try:
        answer = decide(json.loads(sys.stdin.buffer.read().decode("utf-8")))
    except Exception as e:                           # noqa: BLE001
        print(f"vector_guard не сработал, команда пропущена: {e!r}", file=sys.stderr)
        return 1
    if answer:
        # ASCII: кодировка консоли Windows не должна испортить объяснение.
        print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
