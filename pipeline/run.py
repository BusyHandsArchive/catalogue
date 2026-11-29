"""BusyHands dataset pipeline. Runs on a schedule in GitHub Actions (.github/workflows/pipeline.yml).

1. track    every uploaded clip (in review or approved) gets MediaPipe hand tracking: 21 points per hand,
            every frame. Landmarks go to the private `tracks` bucket and the numbers (hands visible, fps,
            size) go on the clip row, so reviewers see them in the admin dashboard.
2. publish  approved, tracked clips go to the Hugging Face dataset, one commit per clip: the video with its
            sound and metadata (phone GPS, device) stripped, the landmarks as parquet, and metadata.jsonl.
3. remove   anything in the dataset that is no longer approved (rejected later, deleted, account closed)
            is taken out in its own commit.
4. catalogue  catalogue/clips.jsonl and catalogue/stats.json in this repo, committed by the workflow.

env   SUPABASE_SERVICE_ROLE_KEY  required
      HF_TOKEN                   needed for steps 2-3 (without it the run tracks only)
      HF_REPO                    default BusyHandsArchive/busyhands
usage python pipeline/run.py [--dry-run DIR] [--limit N] [--check]
      --dry-run DIR  tracking runs for real; the dataset is written to DIR instead of Hugging Face
      --check        print whether there is any work (for the workflow to skip installs), no heavy imports
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SUPABASE_URL = "https://aobiezxxlvfdtitjtipe.supabase.co"
HF_REPO = os.environ.get("HF_REPO", "BusyHandsArchive/busyhands")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = HERE / ".cache" / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
LICENSE_URL = "https://github.com/BusyHandsArchive/catalogue/blob/main/LICENSE-BH-CL-1.0.md"
MAX_SIDE = 1280  # frames are scaled to this long side for tracking; landmarks are normalised so size doesn't matter


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- Supabase (plain urllib, no deps)

def _headers(extra=None):
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not key:
        sys.exit("SUPABASE_SERVICE_ROLE_KEY is not set")
    h = {"apikey": key}
    if key.startswith("eyJ"):  # older JWT service keys also go in Authorization; sb_secret_ keys only in apikey
        h["Authorization"] = f"Bearer {key}"
    h.update(extra or {})
    return h


def _call(method, url, body=None, headers=None, raw=False):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=_headers(headers))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = r.read()
                return out if raw else (json.loads(out) if out else None)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code >= 500 and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"{method} {url.split('?')[0]} -> {e.code} {msg}") from None
        except urllib.error.URLError:
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise


def db(path, method="GET", body=None):
    return _call(method, f"{SUPABASE_URL}/rest/v1/{path}", body,
                 {"Content-Type": "application/json", "Prefer": "return=representation"})


def download(bucket, key, dest):
    data = _call("GET", f"{SUPABASE_URL}/storage/v1/object/{bucket}/{urllib.parse.quote(key)}", raw=True)
    Path(dest).write_bytes(data)
    return dest


def upload(bucket, key, path, ctype="application/octet-stream"):
    _call("POST", f"{SUPABASE_URL}/storage/v1/object/{bucket}/{urllib.parse.quote(key)}", Path(path).read_bytes(),
          {"Content-Type": ctype, "x-upsert": "true"})


def update_clip(cid, fields):
    db(f"clips?id=eq.{cid}", "PATCH", fields)


# ---------------------------------------------------------------- work lists

UNTRACKED = "clips?select=*&status=in.(review,approved)&tracked_at=is.null&track_error=is.null&storage_key=not.is.null&order=created_at.asc"
APPROVED = "clips?select=*&status=eq.approved&tracked_at=not.is.null&order=reviewed_at.asc"


def has_work():
    if db(UNTRACKED + "&limit=1"):
        return True
    if db("clips?select=id&status=eq.approved&tracked_at=not.is.null&published_at=is.null&limit=1"):
        return True
    return bool(db("clips?select=id&status=neq.approved&published_at=not.is.null&limit=1"))


# ---------------------------------------------------------------- video helpers

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    s = info["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    rot = int(s.get("tags", {}).get("rotate", rot))
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, den = (s.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    if not 1 <= fps <= 240:
        num, den = (s.get("r_frame_rate") or "30/1").split("/")
        fps = float(num) / float(den)
    dur = float(s.get("duration") or info.get("format", {}).get("duration") or 0)
    return {"w": w, "h": h, "fps": round(fps, 3), "seconds": round(dur, 2), "codec": s.get("codec_name", "")}


def frames(path, meta):
    """Yield RGB frames (numpy) at the clip's frame rate, upright, long side <= MAX_SIDE."""
    import numpy as np
    k = min(1.0, MAX_SIDE / max(meta["w"], meta["h"]))
    w, h = int(meta["w"] * k) // 2 * 2, int(meta["h"] * k) // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", f"scale={w}:{h}", "-fps_mode", "cfr", "-r", str(meta["fps"]),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def clean_video(src, dest, codec):
    """Video only: no sound, no metadata (phone GPS location, device, dates). Stream copy when possible."""
    base = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart"]
    tag = ["-tag:v", "hvc1"] if codec == "hevc" else []
    if subprocess.run(base + ["-c:v", "copy"] + tag + [str(dest)]).returncode != 0:
        subprocess.run(base + ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", str(dest)], check=True)
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(dest)],
                          capture_output=True, text=True).stdout
    if re.search(r"location|ISO6709|com\.apple", tags, re.I):
        raise RuntimeError("location metadata survived cleaning")


# ---------------------------------------------------------------- 1. tracking

def ensure_model():
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        log("downloading hand model")
        urllib.request.urlretrieve(MODEL_URL, MODEL)


def track(clip, video, out_parquet):
    """MediaPipe HandLandmarker over every frame. One parquet row per frame, up to two hands.

    Columns: clip_id, frame, t (s), and for hand_0 / hand_1: label (MediaPipe's Left/Right, which assumes a
    mirrored selfie image), score, image (21 x [x, y, z], x/y normalised 0-1 to the upright frame) and
    world (21 x [x, y, z] in metres, centred on the hand). Hands are ordered Left then Right.
    """
    import mediapipe as mp
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    meta = probe(video)
    opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=RunningMode.VIDEO,
                                 num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                                 min_tracking_confidence=0.5)
    cols = {k: [] for k in ("frame", "t")}
    for s in (0, 1):
        for k in ("label", "score", "image", "world"):
            cols[f"hand_{s}_{k}"] = []
    n = any_hand = both = 0
    with HandLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames(video, meta)):
            t = i / meta["fps"]
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=f), int(round(t * 1000)))
            hands = []
            for img, world, hd in zip(r.hand_landmarks, r.hand_world_landmarks, r.handedness):
                hands.append((hd[0].category_name, float(hd[0].score),
                              [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in img],
                              [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in world]))
            hands.sort(key=lambda h: (h[0] != "Left", -h[1]))
            cols["frame"].append(i)
            cols["t"].append(round(t, 4))
            for s in (0, 1):
                h = hands[s] if s < len(hands) else (None, None, None, None)
                for k, v in zip(("label", "score", "image", "world"), h):
                    cols[f"hand_{s}_{k}"].append(v)
            n += 1
            any_hand += bool(hands)
            both += len(hands) >= 2
    if n == 0:
        raise RuntimeError("no frames could be read from the video")
    pts = pa.list_(pa.list_(pa.float32(), 3), 21)
    schema = pa.schema([("clip_id", pa.string()), ("frame", pa.int32()), ("t", pa.float32())] +
                       [f for s in (0, 1) for f in (pa.field(f"hand_{s}_label", pa.string()), pa.field(f"hand_{s}_score", pa.float32()),
                                                    pa.field(f"hand_{s}_image", pts), pa.field(f"hand_{s}_world", pts))])
    cols = {"clip_id": [clip["id"]] * n, **cols}
    pq.write_table(pa.table(cols, schema=schema), out_parquet, compression="zstd")
    return {
        "fps": meta["fps"], "width": meta["w"], "height": meta["h"], "frame_count": n,
        "seconds": round(n / meta["fps"], 1),
        "hands_ratio": round(any_hand / n, 4), "two_hands_ratio": round(both / n, 4),
        "tracking_quality": round(100 * any_hand / n),
    }


def run_tracking(work, limit):
    todo = db(UNTRACKED + f"&limit={limit}")
    log(f"tracking: {len(todo)} clip(s) waiting")
    if todo:
        ensure_model()
    for c in todo:
        t0 = time.time()
        ext = Path(c["storage_key"]).suffix or ".mp4"
        video = work / f"{c['id']}{ext}"
        out = work / f"{c['id']}.parquet"
        try:
            download("clips", c["storage_key"], video)
            stats = track(c, video, out)
            upload("tracks", f"{c['id']}.parquet", out)
            update_clip(c["id"], {**stats, "tracked_at": now()})
            log(f"  tracked {c['id'][:8]} {c['task']!r}: {stats['frame_count']} frames, hands in {stats['hands_ratio']:.0%}, {time.time() - t0:.0f}s")
        except Exception as e:  # recorded on the clip so it is not retried forever; clear track_error to retry
            update_clip(c["id"], {"track_error": str(e)[:480]})
            log(f"  FAILED {c['id'][:8]}: {e}")


# ---------------------------------------------------------------- 2-3. dataset

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "task"


class HubRepo:
    def __init__(self, repo_id, token):
        from huggingface_hub import HfApi
        self.api, self.id = HfApi(token=token), repo_id
        self.api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
        try:
            self.api.update_repo_settings(repo_id, repo_type="dataset", gated="auto")
        except Exception as e:
            log("  could not set gated access (set it on the dataset's Settings page):", e)

    def files(self):
        return self.api.list_repo_files(self.id, repo_type="dataset")

    def read(self, path):
        from huggingface_hub import hf_hub_download
        try:
            return Path(hf_hub_download(self.id, path, repo_type="dataset", token=self.api.token)).read_text(encoding="utf-8")
        except Exception:
            return None

    def commit(self, adds, deletes, message):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=src if isinstance(src, bytes) else str(src)) for p, src in adds]
        ops += [CommitOperationDelete(p) for p in deletes]
        info = self.api.create_commit(self.id, repo_type="dataset", operations=ops, commit_message=message)
        return info.oid


class LocalRepo:
    """--dry-run: the same layout written to a folder, commits appended to COMMITS.log."""

    def __init__(self, path):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)

    def files(self):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file() and p.name != "COMMITS.log"]

    def read(self, path):
        p = self.root / path
        return p.read_text(encoding="utf-8") if p.exists() else None

    def commit(self, adds, deletes, message):
        for path, src in adds:
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src) if isinstance(src, bytes) else shutil.copyfile(src, dest)
        for path in deletes:
            (self.root / path).unlink(missing_ok=True)
        oid = f"local-{int(time.time() * 1000)}"
        with open(self.root / "COMMITS.log", "a", encoding="utf-8") as f:
            f.write(f"{now()}  {oid}  {message}  (+{len(adds)} -{len(deletes)})\n")
        return oid


def row(c, names, published_at):
    s = slug(c["task"])
    return {
        "clip_id": c["id"], "task": c["task"], "task_slug": s,
        "contributor": names.get(c["user_id"]) or "BusyHands contributor",
        "video": f"videos/{s}/{c['id']}.mp4", "landmarks": f"landmarks/{s}/{c['id']}.parquet",
        "seconds": float(c["seconds"]) if c.get("seconds") is not None else None,
        "fps": c.get("fps"), "width": c.get("width"), "height": c.get("height"), "frames": c.get("frame_count"),
        "hands_visible": c.get("hands_ratio"), "two_hands_visible": c.get("two_hands_ratio"),
        "published": (published_at or now())[:10], "license": "BH-CL-1.0",
    }


def card(rows):
    tasks = {}
    for r in rows:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    hours = sum(r["seconds"] or 0 for r in rows) / 3600
    task_lines = "\n".join(f"| {t} | {n} |" for t, n in sorted(tasks.items(), key=lambda x: -x[1])) or "| (none yet) | 0 |"
    size = "n<1K" if len(rows) < 1000 else "1K<n<10K" if len(rows) < 10000 else "10K<n<100K"
    return f"""---
license: other
license_name: bh-cl-1.0
license_link: {LICENSE_URL}
pretty_name: BusyHands
size_categories:
- {size}
task_categories:
- robotics
- video-classification
tags:
- hands
- hand-tracking
- manipulation
- household-tasks
- mediapipe
configs:
- config_name: clips
  data_files: metadata.jsonl
  default: true
- config_name: landmarks
  data_files: landmarks/**/*.parquet
extra_gated_prompt: "BusyHands is free to use, including commercially, under the BH-CL-1.0 licence. Credit to BusyHands and to each contributor is a condition of the licence."
extra_gated_button_content: "I accept BH-CL-1.0"
---

# BusyHands

Real people's hands doing everyday chores, filmed on phones, so robots can learn them.
Every clip was reviewed by a person before it was published, and every frame has hand tracking.

**{len(rows)} clips · {hours:.1f} hours · {len(tasks)} tasks.** New clips are added as they're approved,
one commit per clip, so the history of the dataset is open.

| Task | Clips |
|---|---|
{task_lines}

## What's in it

- `videos/<task>/<clip_id>.mp4`: the clip, picture only. Sound and phone metadata (location, device) are removed.
- `landmarks/<task>/<clip_id>.parquet`: one row per video frame, up to two hands, from MediaPipe Hand Landmarker.
  `hand_N_image` is 21 points of `[x, y, z]` with x and y from 0 to 1 across the upright frame;
  `hand_N_world` is the same 21 points in metres around the hand. `hand_N_label` is MediaPipe's Left/Right,
  which assumes a mirrored selfie image, so swap it for footage from a rear camera. Empty when no hand is found.
- `metadata.jsonl`: one row per clip: task, contributor, length, frame rate, size, and how often hands were visible.

```python
from datasets import load_dataset
clips = load_dataset("{HF_REPO}", "clips", split="train")
hands = load_dataset("{HF_REPO}", "landmarks", split="train")
```

## Licence and credit

BH-CL-1.0 ([full text]({LICENSE_URL})). You can train, evaluate and research with it, including commercially.
Credit BusyHands and the contributors (`contributor` column) wherever you use it. Contributors keep ownership of their videos.

Film a chore and get your name on it: [busyhands.io](https://www.busyhands.io)
"""


def run_dataset(repo, work, limit, write_db):
    approved = {c["id"]: c for c in db(APPROVED + "&limit=5000")}
    uids = sorted({c["user_id"] for c in approved.values()})
    names = {}
    for i in range(0, len(uids), 100):
        for p in db(f"profiles?select=id,username,display_name&id=in.({','.join(uids[i:i + 100])})"):
            names[p["id"]] = p.get("display_name") or p.get("username")

    files = repo.files()
    in_repo = {}
    for f in files:
        m = re.match(r"(videos|landmarks)/[^/]+/([0-9a-f-]{36})\.(mp4|parquet)$", f)
        if m:
            in_repo.setdefault(m.group(2), []).append(f)
    published = {}  # id -> published date, from the current metadata
    for line in (repo.read("metadata.jsonl") or "").splitlines():
        if line.strip():
            r = json.loads(line)
            published[r["clip_id"]] = r.get("published")

    def expected(c):
        r = row(c, names, None)
        return {r["video"], r["landmarks"]}

    # 3. remove: not approved any more, or moved (task renamed)
    stale = [cid for cid in in_repo if cid not in approved]
    moved = [cid for cid in in_repo if cid in approved and set(in_repo[cid]) != expected(approved[cid])]
    if stale or moved:
        deletes = [f for cid in stale + moved for f in in_repo[cid]]
        keep = [cid for cid in published if cid in approved and cid not in moved and cid in in_repo]
        meta = "".join(json.dumps(row(approved[k], names, published.get(k))) + "\n" for k in keep)
        oid = repo.commit([("metadata.jsonl", meta.encode())], deletes,
                          f"Remove {len(stale) + len(moved)} clip(s) that are no longer approved" if stale else "Move renamed clips")
        log(f"dataset: removed {len(stale)} stale, {len(moved)} moved ({oid[:12]})")
        for cid in stale + moved:
            in_repo.pop(cid, None)
            published.pop(cid, None)
        if write_db:
            gone = db(f"clips?select=id&published_at=not.is.null&status=neq.approved&limit=1000")
            for c in gone + [{"id": x} for x in moved]:
                update_clip(c["id"], {"published_at": None, "dataset_path": None, "hf_commit": None})

    # 2. publish, one commit per clip
    todo = [c for cid, c in approved.items() if cid not in in_repo][:limit]
    log(f"dataset: {len(in_repo)} published, {len(todo)} to add")
    for c in todo:
        cid = c["id"]
        r = row(c, names, None)
        try:
            ext = Path(c["storage_key"]).suffix or ".mp4"
            src = work / f"{cid}{ext}"
            if not src.exists():
                download("clips", c["storage_key"], src)
            lm = work / f"{cid}.parquet"
            if not lm.exists():
                download("tracks", f"{cid}.parquet", lm)
            vid = work / f"{cid}.clean.mp4"
            clean_video(src, vid, probe(src)["codec"])
            published[cid] = r["published"]
            meta = "".join(json.dumps(row(approved[k], names, published[k])) + "\n"
                           for k in published if k in approved and (k in in_repo or k == cid))
            rows = [json.loads(x) for x in meta.splitlines()]
            oid = repo.commit([(r["video"], vid), (r["landmarks"], lm), ("metadata.jsonl", meta.encode()), ("README.md", card(rows).encode())], [],
                              f"Add {c['task']}: {cid[:8]} by {r['contributor']}")
            in_repo[cid] = [r["video"], r["landmarks"]]
            if write_db:
                update_clip(cid, {"published_at": now(), "dataset_path": r["video"], "hf_commit": oid})
            log(f"  published {cid[:8]} {c['task']!r} ({oid[:12]})")
        except Exception as e:
            published.pop(cid, None)
            log(f"  FAILED to publish {cid[:8]}: {e}")

    rows = [row(approved[k], names, published.get(k)) for k in published if k in approved and k in in_repo]
    if rows and (repo.read("README.md") or "") != card(rows):
        repo.commit([("README.md", card(rows).encode())], [], "Update dataset card")
    return rows


def write_catalogue(rows, dest):
    dest.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["published"], r["clip_id"]))
    base = f"https://huggingface.co/datasets/{HF_REPO}/blob/main/"
    with open(dest / "clips.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({**r, "video_url": base + r["video"]}) + "\n")
    tasks = {}
    for r in rows:
        tasks[r["task"]] = tasks.get(r["task"], 0) + 1
    stats = {"clips": len(rows), "hours": round(sum(r["seconds"] or 0 for r in rows) / 3600, 2),
             "contributors": len({r["contributor"] for r in rows}), "tasks": dict(sorted(tasks.items(), key=lambda x: -x[1])),
             "dataset": f"https://huggingface.co/datasets/{HF_REPO}"}
    (dest / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
    log(f"catalogue: {len(rows)} clip(s) written to {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", metavar="DIR")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        print("work=" + ("yes" if has_work() else "no"))
        return
    with tempfile.TemporaryDirectory(prefix="bh-") as tmp:
        work = Path(tmp)
        run_tracking(work, a.limit)
        if a.dry_run:
            rows = run_dataset(LocalRepo(a.dry_run), work, a.limit, write_db=False)
            write_catalogue(rows, Path(a.dry_run) / "_catalogue")
        elif os.environ.get("HF_TOKEN"):
            rows = run_dataset(HubRepo(HF_REPO, os.environ["HF_TOKEN"]), work, a.limit, write_db=True)
            write_catalogue(rows, ROOT / "catalogue")
        else:
            log("HF_TOKEN is not set: tracked only, nothing published")


if __name__ == "__main__":
    main()
