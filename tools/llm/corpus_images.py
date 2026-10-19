"""The §8A corpus's images: the files of the images corpus_build.py would
attach (the 4 newest usable before each of its requests' cuts), read by their
stored path from the bot's data directory on its host, each kept only as the
JPEG the bot sends (FoxImage.GetImageAsJpeg(60, 1280)), <image id>.jpg, mode
0600, under --out (0700) on this host; the original is never kept. Read-only
on the bot's host: tar at the lowest CPU and I/O priority reading the named
files (taken verbatim, NUL-separated, each "./"-prefixed: no name can be an
option; none with an empty, "." or ".." part, and none read as a directory:
--no-recursion; a symlinked file is archived as the link, not read, and
said; a hard-linked one read in full, --hard-dereference), in paced
batches. That reads stay in the data directory
assumes it has no symlinked directories (the bot writes plain directories;
not checked here: walking it would read the whole library's metadata).

    corpus_images.py --raw DIR --out DIR [--host 10.0.2.30] [--data /home/makefoxbot/bot/data] [--batch 100]
                     [--pace 1.0]

Images already in --out are skipped (a run can be taken up again). "--host
local" reads this host's files (a dry run)."""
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

Image.MAX_IMAGE_PIXELS = None   # (ImageSharp has no such limit: the bot converts them)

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
SECOND = datetime.timedelta(seconds=1)


def when(s):
    return datetime.datetime.fromisoformat(s)


def safe(name):
    """A stored path as tar is given it, or None: relative to the data directory, never upward, no
    newline or NUL."""
    name = name.lstrip("/")
    parts = name.split("/")
    # (a file's path: no empty, "." or ".." part, so no directory, no trailing slash, nothing upward)
    if not name or "\n" in name or "\0" in name or any(p in ("", ".", "..") for p in parts):
        return None
    return "./" + name


# The images the build may attach: for each moment, the 4 newest usable ones before each cut its requests
# may have (the second after the request's start; each reply row's time, which can be earlier), so that
# what the build keeps is among them (its history start only narrows further).
wanted = {}
records = {}   # (a user's record read once: users have many moments)
rec = None
for line in open(raw / "moments.jsonl", encoding="utf-8"):
    mo = json.loads(line)
    if mo["user_id"] not in records:
        records[mo["user_id"]] = json.loads((raw / "users" / f"{mo['user_id']}.json").read_text(encoding="utf-8"))
    rec = records[mo["user_id"]]
    T = when(mo["created_at"])
    gen_ids = {g for g in (mo.get("gen_ids") or [mo.get("gen_id")]) if g}
    cuts = {T + SECOND} | {min(T + SECOND, when(r["created_at"])) for r in rec["conversations"]
                           if r["role"] == "assistant" and r.get("gen_id") in gen_ids}
    usable = [i for i in rec["images"] if i["hidden"] == 0 and i["flagged"] == 0 and i["type"] in ("INPUT", "OUTPUT")
              and i["telegram_chatid"] is None]
    for cut in cuts:
        pics = sorted((i for i in usable if when(i["date_added"]) < cut),
                      key=lambda i: (when(i["date_added"]), i["id"]), reverse=True)
        for i in pics[:4]:
            if not (i.get("media_type") or "").upper().startswith("VIDEO") and i.get("image_file"):
                wanted[i["id"]] = i["image_file"]
del records, rec   # (the records parsed take a few times their 330 MB on disk: not kept past here)
todo = [(iid, f) for iid, f in sorted(wanted.items()) if not (out / f"{iid}.jpg").exists()]
unsafe = [iid for iid, f in todo if safe(f) is None]
todo = [(iid, f) for iid, f in todo if safe(f) is not None]
print(f"{len(wanted)} images wanted, {len(todo)} to read" + (f", {len(unsafe)} with a path not read: {unsafe}"
                                                            if unsafe else ""), flush=True)


def bot_jpeg(data):
    """GetImageAsJpeg(60, 1280): RGB (16-bit pictures scaled down, not clipped), the longer side at most
    1,280 (CalculateLimitedDimensions, truncated; bicubic, ImageSharp's default), quality 60, RGB colour
    (JpegEncodingColor.Rgb: no chroma subsampling), no metadata."""
    with Image.open(io.BytesIO(data)) as im:
        if im.mode.startswith("I;16"):   # (a 16-bit picture: scaled to 8 bits; a 32-bit "I" one as Pillow takes it)
            im = im.convert("I").point(lambda v: v / 256).convert("L")
        im = im.convert("RGB")
        if max(im.size) > 1280:
            scale = 1280 / max(im.size)
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=60, keep_rgb=True, subsampling=0)
        return buf.getvalue()


done = failed = links = 0
for b in range(0, len(todo), args.batch):
    part = todo[b:b + args.batch]
    by_name = {}
    for iid, f in part:   # (two images may share a file)
        by_name.setdefault(safe(f), []).append(iid)
    cmd = (f"cd {shlex.quote(args.data)} && nice -n 19 ionice -c 3 "
           "tar --ignore-failed-read --no-recursion --hard-dereference --verbatim-files-from --null -cf - -T -")
    names = b"".join(n.encode() + b"\0" for n in by_name)
    where = (["bash", "-c", cmd] if args.host == "local"
             else ["ssh", "-o", "BatchMode=yes", args.host, cmd])
    try:
        proc = subprocess.run(where, input=names, capture_output=True, timeout=600)
    except subprocess.TimeoutExpired:
        sys.exit(f"reading a batch from {args.host} took past 10 minutes; stopped (a run takes it up again)")
    err = proc.stderr.decode("utf-8", "replace").strip()
    if proc.returncode not in (0, 2) or not proc.stdout:   # (2: some file could not be read)
        sys.exit(f"tar on {args.host} failed ({proc.returncode}): {err[-500:]}")
    # (--ignore-failed-read: a file not there is a warning and exit 0; said whatever the exit, tar's
    # closing "Exiting with failure status" line not counted)
    warnings = [w for w in err.splitlines() if w.strip() and "Exiting with failure status" not in w]
    if warnings:
        print(f"  tar: {len(warnings)} warning(s), e.g. {warnings[0][:200]}", flush=True)
    try:
        tar = tarfile.open(fileobj=io.BytesIO(proc.stdout))
    except tarfile.ReadError as e:
        sys.exit(f"tar's output from {args.host} unreadable ({e}): {err[-500:]}")
    with tar:
        for member in tar:
            # (each name handled once: a second member of one name counts nothing twice)
            ids = by_name.pop(member.name if member.name.startswith("./") else "./" + member.name, None)
            if not ids:
                continue
            if not member.isfile():   # (a symlink, archived as itself: its target not read)
                print(f"  image {', '.join(map(str, ids))}: its file is a {'symlink' if member.issym() else 'non-file'},"
                      " not read", flush=True)
                links += len(ids)
                continue
            try:
                jpeg = bot_jpeg(tar.extractfile(member).read())
            except Exception as e:   # (an unreadable picture: the bot skips it too)
                print(f"  image {', '.join(map(str, ids))}: not usable ({type(e).__name__})", flush=True)
                failed += len(ids)
                continue
            for iid in ids:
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
print(f"done: {done} kept, {failed} unusable, {links} symlinks or non-files, {len(unsafe)} with a path not read,"
      f" {len(todo) - done - failed - links} not on the host, into {out}")
