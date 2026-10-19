"""The §8A corpus's one read of prod (LLM_DESIGN §8A; the owner, 2026-10-18:
"YOU look at prod to get the numbers, ONCE, then test"). SELECTs only, in a
READ ONLY session with a statement time limit, every lookup by an index this
script checks is there first, into files under --out (mode 0700) on this host,
never published: it is real users' data. corpus_build.py rebuilds the bot's
requests from them offline.

    corpus_extract.py --defaults-file F --out DIR [--days 30] [--moments 10000] [--seed 0]

The defaults file is a MariaDB client file naming the prod database. Read:
- llm_stats over the window (idx_created_at), a day a statement: every
  completion that did not fail is a request moment; --moments of them are
  drawn uniformly (in proportion to traffic).
- For each drawn user: llm_user_settings, users, telegram_users (primary
  keys); llm_conversations and llm_function_calls ((user_id, created_at)),
  the rows in the span of the user's moments and the 4,000 before it (the
  bot reads up to 2,000 live rows; deleted ones are read too, for the
  as-of-T rebuild); images ((user_id, date_added)) with images_tg_info
  (primary key), the span's and the 50 before; llm_rounds' successes
  ((user_id, outcome, started_at)) for a user who is not premium (the free
  trial's counts).
- llm_personalities, whole (a handful of rows).
Image files are not read here (corpus_images.py)."""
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
args = ap.parse_args()

out = pathlib.Path(args.out)
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty: one read, into an empty directory")
out.mkdir(parents=True, exist_ok=True)
os.chmod(out, 0o700)
(out / "users").mkdir(exist_ok=True)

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
for table, wanted in NEEDED.items():
    with db.cursor() as c:
        c.execute(f"SHOW INDEX FROM `{table}`")
        indexes = {}
        for r in c.fetchall():
            indexes.setdefault(r["Key_name"], []).append((r["Seq_in_index"], r["Column_name"]))
    have = [tuple(col for _, col in sorted(cols)) for cols in indexes.values()]
    for w in wanted:
        if not any(h[:len(w)] == w for h in have):
            sys.exit(f"{table}: no index leading with {w} (have {have}): not reading it")
print("indexes as expected", flush=True)


def rows(sql, params=()):
    with db.cursor() as c:
        c.execute(sql, params)
        return list(c.fetchall())


def plain(v):
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if hasattr(v, "is_integer"):   # Decimal
        return float(v)
    return v


def dump(path, obj):
    path.write_text(json.dumps(obj, default=plain, ensure_ascii=False), encoding="utf-8")


# The window, in UTC (the bot's stored times, FoxClock.Now); never the server's clock.
end = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None, microsecond=0)
start = end - datetime.timedelta(days=args.days)
t0 = time.time()
moments = []
day = start
while day < end:
    nxt = min(end, day + datetime.timedelta(days=1))
    moments += rows("SELECT gen_id, user_id, created_at, input_tokens, output_tokens, reasoning_tokens, model, provider,"
                    " round_uuid, latency, generation_time FROM llm_stats"
                    " WHERE created_at >= %s AND created_at < %s AND error_str IS NULL",
                    (day, nxt))
    day = nxt
print(f"{len(moments)} completions from {start} to {end} UTC ({time.time() - t0:.0f} s)", flush=True)
rng = random.Random(args.seed)
drawn = sorted(rng.sample(moments, min(args.moments, len(moments))), key=lambda m: (m["created_at"], m["gen_id"]))
with open(out / "moments.jsonl", "w", encoding="utf-8") as f:
    for m in drawn:
        f.write(json.dumps(m, default=plain) + "\n")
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

CONV = ("SELECT id, role, content, token_count, created_at, tool_calls, reasoning_details, model_name, deleted"
        " FROM llm_conversations WHERE user_id = %s")
CALLS = "SELECT id, call_id, function_name, parameters, return_results, created_at FROM llm_function_calls WHERE user_id = %s"
IMAGES = ("SELECT i.id, i.type, i.media_type, i.image_file, i.width, i.height, i.sha1hash, i.date_added, i.hidden,"
          " i.flagged, ti.telegram_chatid FROM images i LEFT JOIN images_tg_info ti ON ti.id = i.id"
          " WHERE i.user_id = %s AND i.type IN ('INPUT', 'OUTPUT')")
t0 = time.time()
for n, (uid, times) in enumerate(sorted(by_user.items())):
    lo, hi = min(times), max(times)
    user = users.get(uid) or {}
    # (premium at every moment of the user's: FoxUser.GetAccessLevel)
    premium = (user.get("access_level") in ("PREMIUM", "ADMIN")
               or (user.get("access_level") == "BASIC"
                   and (user.get("lifetime_subscription") or (user.get("date_premium_expires") or datetime.datetime.min) >= hi)))
    record = {
        "user_id": uid,
        "moments": times,
        "settings": settings.get(uid),
        "user": user or None,
        "telegram": telegram.get(user.get("telegram_id")) if user else None,
        "conversations": rows(CONV + " AND created_at >= %s AND created_at <= %s", (uid, lo, hi))
                         + rows(CONV + " AND created_at < %s ORDER BY created_at DESC LIMIT 4000", (uid, lo)),
        "function_calls": rows(CALLS + " AND created_at >= %s AND created_at <= %s", (uid, lo, hi))
                          + rows(CALLS + " AND created_at < %s ORDER BY created_at DESC LIMIT 4000", (uid, lo)),
        "images": rows(IMAGES + " AND i.date_added >= %s AND i.date_added <= %s", (uid, lo, hi))
                  + rows(IMAGES + " AND i.date_added < %s ORDER BY i.date_added DESC LIMIT 50", (uid, lo)),
        # (the trial's successes; premium users, unlimited, need none)
        "rounds": [] if premium else rows("SELECT started_at FROM llm_rounds WHERE user_id = %s AND outcome = 'success'"
                                          " AND started_at <= %s", (uid, hi)),
    }
    dump(out / "users" / f"{uid}.json", record)
    if (n + 1) % 100 == 0:
        print(f"  {n + 1} of {len(by_user)} users ({time.time() - t0:.0f} s)", flush=True)
dump(out / "meta.json", {"window_utc": [start, end], "days": args.days, "completions": len(moments),
                         "moments": len(drawn), "users": len(by_user), "seed": args.seed,
                         "read_utc": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)})
print(f"done: {len(by_user)} users in {time.time() - t0:.0f} s, into {out}", flush=True)
