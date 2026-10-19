"""The §8A corpus's images: the files of the images corpus_build.py would
attach (the 4 newest usable before each moment), read by their stored path
from the bot's data directory on its host, each kept only as the JPEG the bot
sends (FoxImage.GetImageAsJpeg(60, 1280): the longer side at most 1,280,
quality 60, no metadata), <image id>.jpg, mode 0600, under --out (0700) on
this host; the original is never kept. Read-only on the bot's host: tar
reading named files, in paced batches.

    corpus_images.py --raw DIR --out DIR [--host 10.0.2.30] [--data /home/makefoxbot/bot/data] [--batch 100]
                     [--pace 1.0]

Images already in --out are skipped (a run can be taken up again)."""
import argparse
import datetime
import io
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tarfile
import time

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--host", default="10.0.2.30", help='the bot\'s host, by ssh; "local": this one')
ap.add_argument("--data", default="/home/makefoxbot/bot/data")
ap.add_argument("--batch", type=int, default=100)
ap.add_argument("--pace", type=float, default=1.0, help="seconds between batches")
args = ap.parse_args()

raw, out = pathlib.Path(args.raw), pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
os.chmod(out, 0o700)


def when(s):
    return datetime.datetime.fromisoformat(s)


# The images the build may attach: for each moment, the 4 newest usable ones dated before it plus the
# second (corpus_build.py narrows further: the history start, the reply's time; a few more read than used).
wanted = {}
for line in open(raw / "moments.jsonl", encoding="utf-8"):
    mo = json.loads(line)
    rec = json.loads((raw / "users" / f"{mo['user_id']}.json").read_text(encoding="utf-8"))
    cut = when(mo["created_at"]) + datetime.timedelta(seconds=1)
    pics = [i for i in rec["images"] if when(i["date_added"]) < cut and i["hidden"] == 0 and i["flagged"] == 0
            and i["type"] in ("INPUT", "OUTPUT") and i["telegram_chatid"] is None and i.get("image_file")]
    pics.sort(key=lambda i: (when(i["date_added"]), i["id"]), reverse=True)
    for i in pics[:4]:
        if not (i.get("media_type") or "").upper().startswith("VIDEO"):
            wanted[i["id"]] = i["image_file"]
todo = [(iid, f) for iid, f in sorted(wanted.items()) if not (out / f"{iid}.jpg").exists()]
print(f"{len(wanted)} images wanted, {len(todo)} to read", flush=True)


def bot_jpeg(data):
    """GetImageAsJpeg(60, 1280), near enough: RGB, the longer side at most 1,280 (aspect kept), quality 60."""
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        if max(im.size) > 1280:
            scale = 1280 / max(im.size)
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=60)
        return buf.getvalue()


done = failed = 0
for b in range(0, len(todo), args.batch):
    part = todo[b:b + args.batch]
    by_name = {f.lstrip("/"): iid for iid, f in part}
    # (tar reads the named files and writes them to its output; --ignore-failed-read: a missing one is
    # said on its error stream, the rest still come)
    cmd = (f"cd {shlex.quote(args.data)} && tar --ignore-failed-read -cf - -T - 2>/dev/null")
    names = "\n".join(by_name).encode() + b"\n"
    where = ["bash", "-c", cmd] if args.host == "local" else ["ssh", args.host, cmd]   # ("local": this host's files)
    proc = subprocess.run(where, input=names, capture_output=True, timeout=600)
    if proc.returncode not in (0, 2):   # (2: some files could not be read)
        sys.exit(f"tar on {args.host} failed ({proc.returncode})")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        for member in tar:
            iid = by_name.get(member.name)
            if iid is None or not member.isfile():
                continue
            try:
                jpeg = bot_jpeg(tar.extractfile(member).read())
            except Exception as e:   # (an unreadable picture: the bot skips it too)
                print(f"  image {iid}: not usable ({type(e).__name__})", flush=True)
                failed += 1
                continue
            tmp = out / f"{iid}.jpg.part"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(jpeg)
            os.replace(tmp, out / f"{iid}.jpg")
            done += 1
    missing = sum(1 for iid, _ in part if not (out / f"{iid}.jpg").exists())
    print(f"  {b + len(part)} of {len(todo)} read ({done} kept, {failed} unusable, {missing} of this batch missing)",
          flush=True)
    time.sleep(args.pace)
print(f"done: {done} kept, {failed} unusable, into {out}")
