"""The §8A corpus's one read of prod (LLM_DESIGN §8A; the owner, 2026-10-18:
"YOU look at prod to get the numbers, ONCE, then test"). SELECTs only, in a
READ ONLY session with a statement time limit, every lookup by an index this
script checks is there first, into files under --out (directories 0700,
files 0600) on this host, never published: it is real users' data.
corpus_build.py rebuilds the bot's requests from them offline.

    corpus_extract.py --defaults-file F --out DIR [--days 30] [--moments 10000] [--seed 0] [--resume]

The defaults file is a MariaDB client file naming the prod database. Read:
- llm_stats over the window (idx_created_at), a day a statement. Each row is
  a completion; its created_at is the request's start (FoxLLMResponse.
  SaveStatsAsync: RequestStartTime), stored to the second. Retries of one
  request (a rejected reply, the next model of the chain) share that start,
  and so may two requests of a round a second apart: one moment per (user,
  start), with every completion's gen_id (corpus_build.py tells the
  requests apart by their reply rows). --moments of them are drawn
  uniformly (in proportion to traffic).
- For each drawn user: llm_user_settings, users, telegram_users (primary
  keys); llm_conversations' live rows (deleted = 0, as the bot reads them:
  when a deleted row was deleted is not stored) and llm_function_calls, by
  (user_id, created_at): the span of the user's moments, an hour past it
  (the last moment's reply, which the rebuild's cutoff needs), and the
  2,000 before it (the bot's LIMIT); images by (user_id, date_added) with
  images_tg_info (primary key): the span's (and the hour past), and the 50
  newest usable before it; llm_rounds' successes, by (user_id, outcome,
  started_at), for a user not premium at every moment (the free trial's
  counts). The span reads name the index (FORCE INDEX, the one SHOW INDEX
  found).
- llm_personalities, whole (a handful of rows).
A span whose statement runs past the limit is read again in halves, at most
three times halved; a user whose reads still do is left out and named in
meta.json's "skipped" (a --resume tries them again), the rest read. Queries
are paced (--pace seconds a user). --resume goes on from an interrupted read
(its moments.jsonl, the user files already written; no meta.json yet), or
reads again the users a finished one left out, without reading llm_stats
again (the small lookups, personalities and the users' rows by key, are read
again: personalities.json as it is then). Image files are not read here
(corpus_images.py)."""
import argparse
import datetime
import json
import os
import pathlib
import random
import sys
import time

import pymysql

ap = argparse.ArgumentParser()
ap.add_argument("--defaults-file", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--days", type=int, default=30)
ap.add_argument("--moments", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pace", type=float, default=0.05, help="seconds between users")
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()

out = pathlib.Path(args.out)
if out.exists() and not out.is_dir():
    sys.exit(f"{out} is not a directory")
if args.resume:
    # (an interrupted read, no meta.json yet; or a finished one that left users out, named in it)
    finished = out / "meta.json"
    left_out = json.loads(finished.read_text(encoding="utf-8")).get("skipped") if finished.exists() else None
    if not (out / "moments.jsonl").exists() or (finished.exists() and not left_out):
        sys.exit(f"{out}: nothing to resume (no moments.jsonl, or the read finished whole: meta.json, none left out)")
elif out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty: one read, into an empty directory (or --resume an interrupted one)")
out.mkdir(parents=True, exist_ok=True)
os.chmod(out, 0o700)
(out / "users").mkdir(exist_ok=True)
os.chmod(out / "users", 0o700)

STATEMENT_SECONDS = 20
db = pymysql.connect(read_default_file=args.defaults_file, charset="utf8mb4",
                     cursorclass=pymysql.cursors.DictCursor, autocommit=True)
with db.cursor() as c:
    c.execute("SET SESSION TRANSACTION READ ONLY")
    c.execute(f"SET SESSION max_statement_time = {STATEMENT_SECONDS}")
    c.execute("SELECT DATABASE() AS db, @@session.tx_read_only AS ro")
    row = c.fetchone()
    print(f"database {row['db']}, read only {row['ro']}, statements limited to {STATEMENT_SECONDS} s", flush=True)
    if not row["ro"]:
        sys.exit("the session is not read only")

# Every lookup below by one of these (the leading columns of an index).
NEEDED = {
    "llm_stats": [("created_at",), ("user_id", "created_at")],
    "llm_conversations": [("user_id", "created_at")],
    "llm_function_calls": [("user_id", "created_at")],
    "images": [("user_id", "date_added"), ("id",)],
    "images_tg_info": [("id",)],
    "llm_user_settings": [("user_id",)],
    "users": [("id",)],
    "telegram_users": [("id",)],
    "llm_rounds": [("user_id", "outcome", "started_at")],
    "llm_personalities": [("name",)],
}
INDEX = {}   # (table, leading columns) -> the index's name
for table, wanted in NEEDED.items():
    with db.cursor() as c:
        c.execute(f"SHOW INDEX FROM `{table}`")
        indexes = {}
        for r in c.fetchall():
            indexes.setdefault(r["Key_name"], []).append((r["Seq_in_index"], r["Column_name"]))
    have = {name: tuple(col for _, col in sorted(cols)) for name, cols in indexes.items()}
    for w in wanted:
        names = [name for name, cols in have.items() if cols[:len(w)] == w]
        if not names:
            sys.exit(f"{table}: no index leading with {w} (have {have}): not reading it")
        INDEX[(table, w)] = names[0]
print("indexes as expected", flush=True)

TIMEOUT = 1969   # ER_STATEMENT_TIMEOUT
TICK = datetime.timedelta(microseconds=100)   # the columns' datetime(4) step


def rows(sql, params=()):
    with db.cursor() as c:
        c.execute(sql, params)
        return list(c.fetchall())


def span_rows(sql, uid, lo, hi, depth=0):
    """sql's rows for created/added times in [lo, hi) (sql ends "... >= %s AND ... < %s"), the span halved
    (at a step of the column's) and read again if a statement runs past the limit, three times at most;
    each row once (by id)."""
    try:
        return rows(sql, (uid, lo, hi))
    except pymysql.err.OperationalError as e:
        if e.args[0] != TIMEOUT or depth >= 3:
            raise
        mid = lo + ((hi - lo) / 2) // TICK * TICK
        print(f"  a span of user {uid} took past {STATEMENT_SECONDS} s: read in halves", flush=True)
        seen, joined = set(), []
        for r in span_rows(sql, uid, lo, mid, depth + 1) + span_rows(sql, uid, mid, hi, depth + 1):
            if r["id"] not in seen:
                seen.add(r["id"])
                joined.append(r)
        return joined


def plain(v):
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if hasattr(v, "is_integer"):   # Decimal
        return float(v)
    return v


def dump(path, obj):
    """Written whole or not at all (a temporary file renamed), mode 0600."""
    tmp = path.with_name(path.name + ".part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=plain, ensure_ascii=False))
    os.replace(tmp, path)


def when(s):
    return datetime.datetime.fromisoformat(s)


if args.resume:
    drawn = [json.loads(line) for line in open(out / "moments.jsonl", encoding="utf-8")]
    for m in drawn:
        m["created_at"] = when(m["created_at"])
    print(f"resuming: {len(drawn)} moments", flush=True)
else:
    # The window, in UTC (the bot's stored times, FoxClock.Now); never the server's clock.
    end = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None, microsecond=0)
    start = end - datetime.timedelta(days=args.days)
    t0 = time.time()
    found = []
    day = start
    while day < end:
        nxt = min(end, day + datetime.timedelta(days=1))
        found += rows("SELECT gen_id, user_id, created_at, input_tokens, output_tokens, reasoning_tokens, model,"
                      " provider, round_uuid, latency, generation_time FROM llm_stats"
                      " WHERE created_at >= %s AND created_at < %s", (day, nxt))
        day = nxt
    completions = len(found)
    grouped = {}
    for m in sorted(found, key=lambda m: (m["user_id"], m["created_at"], m["gen_id"] or "")):
        g = grouped.setdefault((m["user_id"], m["created_at"]), dict(m, gen_ids=[]))
        g["gen_ids"].append(m["gen_id"])
    moments = list(grouped.values())
    print(f"{completions} completions from {start} to {end} UTC, {len(moments)} request starts ({time.time() - t0:.0f} s)",
          flush=True)
    rng = random.Random(args.seed)
    drawn = sorted(rng.sample(moments, min(args.moments, len(moments))),
                   key=lambda m: (m["created_at"], m["user_id"]))
    tmp = out / "moments.jsonl.part"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for m in drawn:
            f.write(json.dumps(m, default=plain) + "\n")
    os.replace(tmp, out / "moments.jsonl")
    dump(out / "window.json", {"window_utc": [start, end], "days": args.days, "seed": args.seed,
                               "completions": completions, "request_starts": len(moments)})
by_user = {}
for m in drawn:
    by_user.setdefault(m["user_id"], []).append(m["created_at"])
print(f"{len(drawn)} moments drawn, {len(by_user)} users", flush=True)

dump(out / "personalities.json", rows("SELECT name, system_prompt FROM llm_personalities"))


def by_ids(sql, ids, key):
    found = {}
    ids = list(ids)
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        for r in rows(sql.format(",".join(["%s"] * len(part))), part):
            found[r[key]] = r
    return found


settings = by_ids("SELECT user_id, selected_persona, llm_model_id, history_start_date, enabled FROM llm_user_settings"
                  " WHERE user_id IN ({})", by_user, "user_id")
users = by_ids("SELECT id, type, access_level, telegram_id, username, language, date_premium_expires,"
               " lifetime_subscription FROM users WHERE id IN ({})", by_user, "id")
telegram = by_ids("SELECT id, username, firstname, lastname FROM telegram_users WHERE id IN ({})",
                  {u["telegram_id"] for u in users.values() if u.get("telegram_id")}, "id")

CONV = ("SELECT id, role, content, token_count, created_at, tool_calls, reasoning_details, model_name, gen_id"
        f" FROM llm_conversations FORCE INDEX (`{INDEX[('llm_conversations', ('user_id', 'created_at'))]}`)"
        " WHERE user_id = %s AND deleted = 0")
CALLS = ("SELECT id, call_id, function_name, parameters, return_results, created_at"
         f" FROM llm_function_calls FORCE INDEX (`{INDEX[('llm_function_calls', ('user_id', 'created_at'))]}`)"
         " WHERE user_id = %s")
IMAGES = ("SELECT i.id, i.type, i.media_type, i.image_file, i.width, i.height, i.sha1hash, i.date_added, i.hidden,"
          f" i.flagged, ti.telegram_chatid FROM images i FORCE INDEX (`{INDEX[('images', ('user_id', 'date_added'))]}`)"
          " LEFT JOIN images_tg_info ti ON ti.id = i.id WHERE i.user_id = %s AND i.type IN ('INPUT', 'OUTPUT')")
MARGIN = datetime.timedelta(hours=1)


def read_user(uid, times, lo, hi, premium, user):
    """A drawn user's rows (the module docstring), as one record."""
    return {
        "user_id": uid,
        "moments": times,
        "settings": settings.get(uid),
        "user": user or None,
        "telegram": telegram.get(user.get("telegram_id")) if user else None,
        "conversations": span_rows(CONV + " AND created_at >= %s AND created_at < %s", uid, lo, hi + MARGIN)
                         + rows(CONV + " AND created_at < %s ORDER BY created_at DESC LIMIT 2000", (uid, lo)),
        "function_calls": span_rows(CALLS + " AND created_at >= %s AND created_at < %s", uid, lo, hi + MARGIN)
                          + rows(CALLS + " AND created_at < %s ORDER BY created_at DESC LIMIT 2000", (uid, lo)),
        "images": span_rows(IMAGES + " AND i.date_added >= %s AND i.date_added < %s", uid, lo, hi + MARGIN)
                  + rows(IMAGES + " AND i.hidden = 0 AND i.flagged = 0 AND ti.telegram_chatid IS NULL"
                                  " AND i.date_added < %s ORDER BY i.date_added DESC LIMIT 50", (uid, lo)),
        # (the trial's successes; premium users, unlimited, need none)
        "rounds": [] if premium else rows("SELECT started_at, finished_at FROM llm_rounds WHERE user_id = %s"
                                          " AND outcome = 'success' AND started_at <= %s", (uid, hi)),
    }


t0 = time.time()
done = 0
skipped = []
for n, (uid, times) in enumerate(sorted(by_user.items())):
    path = out / "users" / f"{uid}.json"
    if path.exists():
        continue
    lo, hi = min(times), max(times)
    user = users.get(uid) or {}
    # (premium at every moment of the user's: FoxUser.GetAccessLevel)
    premium = (user.get("access_level") in ("PREMIUM", "ADMIN")
               or (user.get("access_level") == "BASIC"
                   and (user.get("lifetime_subscription") or (user.get("date_premium_expires") or datetime.datetime.min) >= hi)))
    try:
        record = read_user(uid, times, lo, hi, premium, user)
    except pymysql.err.OperationalError as e:
        if e.args[0] != TIMEOUT:
            raise
        # (a user whose reads take past the limit even halved: left out, named, the read goes on; a
        # --resume tries them again)
        skipped.append(uid)
        print(f"  user {uid}: a read took past {STATEMENT_SECONDS} s even halved: left out", flush=True)
        time.sleep(args.pace)
        continue
    dump(path, record)
    done += 1
    if done % 100 == 0:
        print(f"  {n + 1} of {len(by_user)} users ({time.time() - t0:.0f} s)", flush=True)
    time.sleep(args.pace)
window = out / "window.json"   # (absent if a read stopped between it and moments.jsonl)
meta = json.loads(window.read_text(encoding="utf-8")) if window.exists() else {"window_utc": None}
for key in ("days", "seed"):   # (a window.json of before these were kept, or none: unknown, said)
    if key not in meta:
        meta[key] = None
        print(f"  meta.json: the first read's {key} is not known", flush=True)
meta.update({"moments": len(drawn), "users": len(by_user), "skipped": skipped,   # (days, seed: the first read's)
             "read_utc": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)})
dump(out / "meta.json", meta)   # (last: the read is whole)
print(f"done: {len(by_user)} users ({done} read now, {len(skipped)} left out) in {time.time() - t0:.0f} s, into {out}",
      flush=True)
