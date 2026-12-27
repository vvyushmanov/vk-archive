#!/usr/bin/env python3
"""Поиск по архиву: полнотекстовый, векторный и гибридный.

Гибрид склеивает два списка по RRF (reciprocal rank fusion): каждый чанк
получает 1/(k+позиция) от каждого способа, баллы складываются. Это работает
без калибровки шкал — у ts_rank и косинуса они несопоставимы, а ранги
сравнивать можно.

  python3 scripts/search.py "переезд в другой город"
  python3 scripts/search.py "поиск работы" --from 2014 --to 2016
  python3 scripts/search.py "ссора" "обиделся на друга" --by year --top 3
                                        # широкий вопрос: лучшее за каждый год
  python3 scripts/search.py "мечтаю о" --own        # только свои реплики
  python3 scripts/search.py "билеты" --no-vector    # только по словам
  python3 scripts/search.py "билеты" --peer 123456789 --top 5 --full
  python3 scripts/search.py "расписание" --source photo   # только по картинкам

Ищутся чанки двух пород сразу: окна переписки и текст, распознанный на
фотографиях (см. build_photo_chunks.py). В выдаче фото помечены «(фото)».

Вектор участвует всегда. Если Ollama недоступна или векторов нет, поиск
останавливается с кодом 3, а не переходит молча на слова: выдача по словам
выглядит так же, и потерю половины ответов по ней не заметить. Отключается
вектор только явно, флагом --no-vector.

Первая строка выдачи — метка [vector:…]. По ней vector_guard.py узнаёт, что
поиск с вектором действительно был.
"""
import argparse
import datetime as dt
import functools
import json
import re
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DSN, OLLAMA_EMBED as OLLAMA       # noqa: E402

MODEL = "bge-m3"
DIM = 1024                        # столько ждёт схема: chunks.embedding vector(1024)
# Смягчает вклад верхних позиций: без k первый результат перевешивал бы
# всё остальное. 60 — общепринятое значение из работы про RRF.
RRF_K = 60
# Сколько кандидатов уходит кросс-энкодеру. Смысл пересортировки в том, чтобы
# достать правильный ответ с глубины: на замере промахи стояли на рангах
# 25, 31, 47 и 61, так что мельче сотни брать нечего.
RERANK_POOL = 100

# Метки латиницей: консоль Windows без PYTHONUTF8 портит кириллицу, а читает
# их программа.
MARK_ON = "[vector:on]"
MARK_OFF = "[vector:off-by-request]"
MARK_NOT_BUILT = "[vector:not-built]"
EXIT_NO_VECTOR = 3
# Начало реплики внутри чанка: «Аня (12:30): », так её пишет build_chunks.py.
SPEAKER = re.compile(r"^(?P<who>[^\n]{1,80}?) \((?:\d\d:\d\d|--:--)\): ")
# Чанк, где своих слов меньше, при --own не показываем: «ага» и «ахах» ничего
# не говорят, а место в выдаче занимают.
OWN_MIN_CHARS = 25


@functools.lru_cache(maxsize=256)       # с --by фраза ищется в каждом периоде
def embed_query(text: str) -> str:
    """Вектор запроса. Ответ проверяем, а не принимаем на веру: битый или
    нулевой эмбеддинг не сломает запрос — он останется синтаксически верным
    литералом нужной длины, поиск отработает и вернёт правдоподобную на вид
    выдачу, в которой ранжирование случайно. Заметить это по результату
    невозможно, поэтому падаем сразу."""
    payload = json.dumps({"model": MODEL, "input": [text]}).encode()
    req = urllib.request.Request(
        OLLAMA, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        vectors = json.load(r).get("embeddings") or []
    if len(vectors) != 1:
        raise RuntimeError(f"Ollama вернула {len(vectors)} векторов вместо одного")
    vec = vectors[0]
    if len(vec) != DIM:
        raise RuntimeError(f"размерность {len(vec)}, а схема ждёт {DIM}")
    if not any(vec):
        raise RuntimeError("Ollama вернула нулевой вектор — модель не в порядке")
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def bound_date(bound: str, upper: bool) -> dt.date:
    """YYYY / YYYY-MM / YYYY-MM-DD → дата. Верхняя граница всегда включающая:
    сдвигаем на начало следующего периода той же гранулярности. Для полной даты
    этого сдвига не было, и `--to 2016-05-10` молча теряло весь день 10 мая — а
    `--from` при той же записи день включает. Запрос за один день давал пустоту."""
    parts = [int(x) for x in bound.split("-")]
    d = dt.date(parts[0], parts[1] if len(parts) > 1 else 1,
                parts[2] if len(parts) > 2 else 1)
    if not upper:
        return d
    if len(parts) == 1:                    # --to 2016 → включая 2016 год
        return dt.date(d.year + 1, 1, 1)
    if len(parts) == 2:                    # --to 2016-05 → включая май
        return dt.date(d.year + d.month // 12, d.month % 12 + 1, 1)
    return d + dt.timedelta(days=1)        # --to 2016-05-10 → включая 10-е


def periods(first: dt.date, last: dt.date, by: str) -> list[tuple[str, str, str]]:
    """Разбить отрезок (обе даты включительно) на годы или месяцы: подпись и
    границы в виде, который понимают --from и --to. Крайние периоды обрезаны
    по отрезку, иначе --by year вышел бы за рамки заданных --from и --to."""
    out, cur = [], first
    while cur <= last:
        if by == "year":
            nxt, label = dt.date(cur.year + 1, 1, 1), f"{cur.year}"
        else:
            nxt = dt.date(cur.year + cur.month // 12, cur.month % 12 + 1, 1)
            label = f"{cur.year}-{cur.month:02d}"
        end = min(nxt - dt.timedelta(days=1), last)
        out.append((label, cur.isoformat(), end.isoformat()))
        cur = nxt
    return out


def build_filters(args) -> tuple[str, list]:
    where, params = ["TRUE"], []
    if args.peer:
        where.append("c.peer_id = ANY(%s)")
        params.append([int(p) for p in args.peer])
    # Чанки бывают двух пород: окна переписки и текст с фотографий. По
    # умолчанию ищем везде — фотография с распечаткой расписания отвечает на
    # вопрос ровно так же, как реплика. Флаг нужен для разбора: посмотреть,
    # что вообще нашлось на картинках, или наоборот убрать их из выдачи.
    if getattr(args, "source", None):
        where.append("c.source = ANY(%s)")
        params.append(list(args.source))
    if getattr(args, "own", False):
        where.append("(c.meta->>'has_own')::boolean IS TRUE")
    for bound, op in ((args.date_from, ">="), (args.date_to, "<")):
        if bound:
            where.append(f"c.ts_from {op} %s")
            params.append(bound_date(bound, upper=op == "<"))
    return " AND ".join(where), params


def search(conn, args) -> list:
    flt, flt_params = build_filters(args)
    pool = max(args.top * 5, 50)      # глубина каждого списка до слияния

    # ВАЖНО: на таком масштабе основной путь — точный перебор, а не HNSW.
    # Замер на корпусе порядка сотни тысяч чанков: перебор 378 мс, индекс при
    # ef_search=1000 — 440 мс при том же recall. Индекс с настройками
    # послабее быстрее, но начинает терять соседей: при ef_search=200
    # трудный запрос давал 6 попаданий из 10, при 500 — те же 6. Соседи в
    # плотных областях стоят вплотную (0.4973 против 0.5026), и обход графа
    # их проскакивает. Поэтому ORDER BY идёт по алиасу dist — так планировщик
    # выбирает перебор. Индекс оставлен на вырост: если корпус вырастет в
    # разы, перебор станет дороже и вернуться к нему можно одной правкой
    # (повторить выражение c.embedding <=> %s в ORDER BY вместо алиаса).
    conn.execute("SET LOCAL hnsw.ef_search = 1000")   # потолок параметра

    # Ранг считается ПОВЕРХ уже отобранного подзапросом, а не поверх индексного
    # скана. Если поставить row_number() прямо над сканом, план становится
    # Limit → WindowAgg → Index Scan: оконная функция тянет из индекса поток
    # целиком, а HNSW отдаёт по расстоянию только первые ef_search кандидатов
    # и дальше порядок теряет. Ранги проставлялись по испорченному потоку, и
    # чанк, честно стоящий вторым по косинусу, не попадал даже в топ-20.
    vec_cte = f"""
        vec AS (
          SELECT id, row_number() OVER (ORDER BY dist) AS rank
            FROM (SELECT c.id, c.embedding <=> %s::vector AS dist
                    FROM chunks c
                   WHERE c.embedding IS NOT NULL AND {flt}
                   ORDER BY dist
                   LIMIT {pool}) t
        )"""
    fts_cte = f"""
        fts AS (
          SELECT c.id,
                 row_number() OVER (
                   ORDER BY ts_rank_cd(c.tsv, q.query) DESC) AS rank
            FROM chunks c, websearch_to_tsquery('russian', %s) q(query)
           WHERE c.tsv @@ q.query AND {flt}
           ORDER BY ts_rank_cd(c.tsv, q.query) DESC
           LIMIT {pool}
        )"""

    params: list = []
    if args.mode in ("vector", "hybrid"):
        emb = embed_query(args.query)
        # Порядок здесь — это порядок плейсхолдеров в тексте запроса:
        # сначала вектор, потом фильтры. Перепутать легко, а падает оно
        # невнятным «malformed array literal» — вектор уезжает в peer_id.
        vec_params = [emb, *flt_params]
    if args.mode == "vector":
        ctes, join = vec_cte, "vec v"
        score = f"1.0 / ({RRF_K} + v.rank)"
        cols = "v.rank AS vrank, NULL::bigint AS frank"
        params += vec_params
    elif args.mode == "fts":
        ctes, join = fts_cte, "fts f"
        score = f"1.0 / ({RRF_K} + f.rank)"
        cols = "NULL::bigint AS vrank, f.rank AS frank"
        params += [args.query, *flt_params]
    else:
        ctes = vec_cte + "," + fts_cte
        join = "vec v FULL OUTER JOIN fts f USING (id)"
        score = (f"COALESCE(1.0 / ({RRF_K} + v.rank), 0) + "
                 f"COALESCE(1.0 / ({RRF_K} + f.rank), 0)")
        cols = "v.rank AS vrank, f.rank AS frank"
        params += [*vec_params, args.query, *flt_params]

    ident = "COALESCE(v.id, f.id)" if args.mode == "hybrid" else (
        "v.id" if args.mode == "vector" else "f.id")
    sql = f"""
        WITH {ctes}
        SELECT c.peer_id, d.name, c.ts_from, c.ts_to, c.n_messages,
               c.text, {score} AS score, {cols}, c.source
          FROM {join}
          JOIN chunks c ON c.id = {ident}
          JOIN dialogs d USING (peer_id)
         ORDER BY score DESC
         LIMIT %s"""
    params.append(args.top)
    return conn.execute(sql, params).fetchall()


def run_search(conn, args, rerank: bool | None = None) -> list:
    """Поиск, при `--rerank` — с пересортировкой кросс-энкодером.

    Кросс-энкодер не ищет, а только переупорядочивает: сначала обычный поиск
    отдаёт сотню кандидатов, потом модель читает каждую пару «запрос + чанк» и
    расставляет их заново. Балл в выдаче при этом меняет природу — вместо суммы
    RRF там сырой логит кросс-энкодера, сравнимый только внутри запроса.

    Политика: **человеку — по флагу, автоматике — всегда**. Пересортировка даёт
    MRR 0.592 против 0.451, но стоит 4 секунды вместо половины; живой человек
    эту разницу чувствует, а конвейеру (второй ярус, дайджесты) её ждать не
    жалко. Поэтому вызывающему коду доступен явный `rerank=True` — не нужно
    подделывать поле в args, чтобы включить пересортировку.

    Пересортировку применять целиком, без страховки: слияние ранга
    кросс-энкодера с исходным рангом поиска по RRF проверено при k = 60, 10 и 3
    и оказалось хуже (0.513–0.529 против 0.592), порог по уверенности модели
    дал +0.002. Подробности — docs/db-schema.md."""
    if rerank is None:
        rerank = getattr(args, "rerank", False)
    if not rerank:
        return search(conn, args)

    pool = max(getattr(args, "rerank_pool", None) or RERANK_POOL, args.top)
    rows = search(conn, SimpleNamespace(**{**vars(args), "top": pool}))
    if not rows:
        return rows

    from rerank import scores                        # noqa: PLC0415
    sc = scores(args.query, [r[5] for r in rows])
    order = sorted(range(len(rows)), key=lambda i: sc[i], reverse=True)
    return [(*rows[i][:6], sc[i], *rows[i][7:]) for i in order][:args.top]


def no_chunks_hint(conn) -> str:
    """Подсказка, если искать пока негде. Без неё первый поиск сразу после
    импорта отвечает «ничего не найдено», и это похоже на правду."""
    if conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0]:
        return ""
    return ("искать пока негде: чанки не нарезаны. Сначала\n"
            "  python3 scripts/build_chunks.py --all --write\n"
            "для поиска по смыслу затем ещё scripts/embed_chunks.py --all")


def merge(lists: list[list], top: int) -> list:
    """Слить выдачи по нескольким формулировкам одного вопроса — тем же RRF.
    Ранги vec/fts остаются от той формулировки, где чанк стоял выше."""
    best: dict[tuple, tuple] = {}
    total: dict[tuple, float] = {}
    for rows in lists:
        for rank, row in enumerate(rows, 1):
            key = (row[0], row[2], row[3], row[9], row[5])
            gain = 1.0 / (RRF_K + rank)
            total[key] = total.get(key, 0.0) + gain
            if key not in best or gain > best[key][0]:
                best[key] = (gain, row)
    order = sorted(total, key=total.get, reverse=True)[:top]
    return [(*best[k][1][:6], total[k], *best[k][1][7:]) for k in order]


def own_label(conn) -> str | None:
    """Как хозяин архива подписан в чанках. Берём из самих чанков, а не из
    VK_OWN_NAME: переменную после нарезки легко забыть выставить, и --own
    молча не нашёл бы ни одной своей реплики."""
    row = conn.execute("""
        SELECT c.text FROM chunks c
          JOIN messages m ON m.peer_id = c.peer_id AND m.vk_msg_id = c.msg_from
         WHERE m.is_own AND c.source = 'messages' LIMIT 1""").fetchone()
    lines = row[0].split("\n") if row else []
    found = SPEAKER.match(lines[1]) if len(lines) > 1 else None
    return found["who"] if found else None


def only_own(text: str, label: str) -> str:
    """Оставить в чанке шапку и реплики хозяина. Строка без подписи — это
    продолжение предыдущей реплики, она остаётся с ней."""
    head, *lines = text.split("\n")
    kept, mine = [], False
    for line in lines:
        found = SPEAKER.match(line)
        if found:
            mine = found["who"] == label
        if mine:
            kept.append(line)
    size = sum(len(SPEAKER.sub("", line)) for line in kept)
    return "\n".join([head, *kept]) if size >= OWN_MIN_CHARS else ""


def find(conn, args, label: str | None = None) -> list:
    """Все формулировки за один отрезок времени, слитые в одну выдачу."""
    if len(args.queries) == 1 and not label:
        return run_search(conn, SimpleNamespace(
            **{**vars(args), "query": args.queries[0]}))
    # Слияние меняет порядок, а при --own часть чанков отсеется уже после
    # поиска, поэтому берём с запасом.
    depth = args.top * 4
    rows = merge([run_search(conn, SimpleNamespace(
        **{**vars(args), "query": q, "top": depth})) for q in args.queries], depth)
    if label:
        rows = [(*r[:5], own, *r[6:]) for r in rows if (own := only_own(r[5], label))]
    return rows[:args.top]


def vector_problem(conn, args) -> tuple[str, str]:
    """Можно ли искать с вектором: (метка, что не так). Пустая метка — нельзя.

    Чанк без вектора или с вектором другой модели из смысловой половины
    выпадает молча, поэтому пропуски считаем до поиска и называем числом."""
    if not conn.execute("SELECT EXISTS (SELECT 1 FROM chunks "
                        "WHERE embedding IS NOT NULL)").fetchone()[0]:
        return MARK_NOT_BUILT, ("векторов ещё нет. Посчитайте их:\n"
                                "  python3 scripts/embed_chunks.py --all")
    try:
        for q in args.queries:
            embed_query(q)
    except (OSError, RuntimeError, ValueError) as e:
        return "", (f"не удалось получить вектор запроса: {e}\n"
                    "Проверьте, что Ollama запущена и модель скачана: "
                    f"ollama pull {MODEL}")
    flt, params = build_filters(args)
    total, gap = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE c.embedding IS NULL "
        f"OR c.emb_model IS DISTINCT FROM %s) FROM chunks c WHERE {flt}",
        [MODEL, *params]).fetchone()
    if total and gap == total:
        return "", (f"у всех {total} чанков в этой выборке нет вектора {MODEL}. "
                    "Досчитайте: python3 scripts/embed_chunks.py --all")
    if gap:
        return MARK_ON, (f"ВНИМАНИЕ: у {gap} из {total} чанков нет вектора {MODEL}, "
                         "по смыслу они не найдутся. "
                         "Досчитайте: python3 scripts/embed_chunks.py --all")
    return MARK_ON, ""


def show(rows: list, args) -> None:
    for i, (_peer, name, ts_from, _ts_to, n_msgs, text, score,
            vrank, frank, source) in enumerate(rows, 1):
        when = ts_from.strftime("%d.%m.%Y %H:%M") if ts_from else "—"
        ranks = (f"vec #{vrank}" if vrank else "vec —") + \
                ("  " + (f"fts #{frank}" if frank else "fts —"))
        what = "фото" if source == "photo" else f"{n_msgs} реплик"
        print(f"[{i}] {score:.4f}  {ranks}  {when}  {name}  ({what})")
        body = text if args.full else text[:400] + ("…" if len(text) > 400 else "")
        print("    " + body.replace("\n", "\n    ") + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="+", metavar="запрос",
                    help="можно несколько формулировок, каждую в кавычках: "
                         "выдача сольётся в одну")
    ap.add_argument("--mode", choices=["hybrid", "vector", "fts"])
    ap.add_argument("--no-vector", action="store_true", dest="no_vector",
                    help="искать только по словам. Только если об этом прямо "
                         "попросил человек")
    ap.add_argument("--top", type=int, default=10,
                    help="сколько показать; с --by — за каждый период")
    ap.add_argument("--by", choices=["year", "month"],
                    help="для вопросов «за все годы»: лучшее за каждый период")
    ap.add_argument("--own", action="store_true",
                    help="показать только реплики хозяина архива")
    ap.add_argument("--peer", action="append")
    ap.add_argument("--from", dest="date_from", help="YYYY / YYYY-MM / YYYY-MM-DD")
    ap.add_argument("--to", dest="date_to")
    ap.add_argument("--full", action="store_true", help="целиком, а не отрывком")
    ap.add_argument("--source", action="append", choices=["messages", "photo"],
                    help="искать только в переписке или только по фото")
    ap.add_argument("--rerank", action="store_true",
                    help="пересортировать выдачу кросс-энкодером (медленнее)")
    ap.add_argument("--rerank-pool", type=int, default=RERANK_POOL,
                    dest="rerank_pool", help="сколько кандидатов пересортировать")
    args = ap.parse_args(argv)
    if args.no_vector and args.mode in ("hybrid", "vector"):
        ap.error(f"--no-vector и --mode {args.mode} противоречат друг другу")
    if args.mode == "fts" and not args.no_vector:
        ap.error("--mode fts ищет без вектора. Если это нужно намеренно, "
                 "добавьте --no-vector")
    args.mode = "fts" if args.no_vector else args.mode or "hybrid"
    return args


def main() -> int:
    args = parse_args()
    with psycopg.connect(DSN) as conn:
        hint = no_chunks_hint(conn)
        if hint:
            print(MARK_NOT_BUILT)
            print(hint, file=sys.stderr)
            return 2
        if args.no_vector:
            print(f"{MARK_OFF} БЕЗ ВЕКТОРА: только совпадения слов, "
                  "по смыслу ничего не искали")
        else:
            mark, problem = vector_problem(conn, args)
            if mark != MARK_ON:
                if mark:
                    print(mark)
                print(f"{problem}\nНа поиск по словам сам не перехожу.",
                      file=sys.stderr)
                return EXIT_NO_VECTOR
            print(f"{mark} {problem}".rstrip())

        label = None
        if args.own:
            label = own_label(conn)
            if not label:
                print("не понял, как в чанках подписан хозяин архива",
                      file=sys.stderr)
                return 2

        groups = [("", args)]
        if args.by:
            flt, params = build_filters(args)
            first, last = conn.execute(
                "SELECT min(c.ts_from)::date, max(c.ts_from)::date "
                f"FROM chunks c WHERE {flt}", params).fetchone()
            spans = periods(first, last, args.by) if first else []
            groups = [(name, argparse.Namespace(
                          **{**vars(args), "date_from": lo, "date_to": hi}))
                      for name, lo, hi in spans]
        found = [(name, rows) for name, a in groups
                 if (rows := find(conn, a, label))]

    if not found:
        print("ничего не найдено. Диалоги, где хозяин архива почти не писал, "
              "в поиск не попадают")
        return 1
    mode = args.mode + (f" + реранк топ-{args.rerank_pool}" if args.rerank else "")
    asked = " + ".join(f"«{q}»" for q in args.queries)
    print(f"{asked} · режим {mode} · {sum(len(r) for _, r in found)} результатов\n")
    for name, rows in found:
        if name:
            print(f"===== {name} =====")
        show(rows, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
