#!/usr/bin/env python3
"""Download and unpack the NaviDrive data release from Google Drive.

Every archive in MANIFEST.json unpacks on its own into the data root:
  annotations/                                  route index, SD map, meta-action labels, CFN-Aug token list
  navsim_logs/synthetic_laneshift_v10/          CFN-Aug synthetic logs
  sensor_blobs/synthetic_laneshift_v10/         CFN-Aug rendered images (cam3 = CAM_F0/L0/R0, cam5 = the other 5)
  safety_gt/{navtrain,cfn_aug}_{metric_cache,blob}/   safety-score ground truth
Use the OpenScene dataset root as --root so navsim_logs/ and sensor_blobs/ sit next to the official splits.

  python download_navidrive_data.py --root $OPENSCENE_DATA_ROOT                       # everything except cam5
  python download_navidrive_data.py --root $OPENSCENE_DATA_ROOT --groups all
  python download_navidrive_data.py --root $OPENSCENE_DATA_ROOT --groups annotations,safety_gt_navtrain

Finished archives are recorded in <root>/.navidrive_download/, so rerunning resumes where it stopped.
Only the Python standard library is needed (certifi's CA bundle is used too when it is installed).
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import ssl
import tarfile
import time
import urllib.error
import urllib.request

URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
DEFAULT_GROUPS = ["annotations", "cfn_aug_logs", "cfn_aug_cam3", "safety_gt_navtrain", "safety_gt_cfn_aug"]
CHUNK = 8 << 20


def _ssl_context():
    """System CA certificates, plus certifi's bundle when it is installed (some conda Pythons ship without CAs)."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return ctx


SSL_CONTEXT = _ssl_context()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h


def download(entry, part, tries):
    """Download one file into `part`, resuming with an HTTP Range request when the server allows it."""
    for attempt in range(1, tries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have == entry["bytes"]:
            return
        if have > entry["bytes"]:
            os.remove(part)
            have = 0
        req = urllib.request.Request(URL.format(id=entry["drive_id"]), headers={"User-Agent": "navidrive-download"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120, context=SSL_CONTEXT) as r:
                if r.headers.get_content_type() == "text/html":
                    raise RuntimeError("Google Drive returned a web page instead of the file (download quota or "
                                       f"permission). Retry later or open https://drive.google.com/file/d/{entry['drive_id']}/view")
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as f:
                    for b in iter(lambda: r.read(CHUNK), b""):
                        f.write(b)
            if os.path.getsize(part) == entry["bytes"]:
                return
        except (urllib.error.URLError, OSError, RuntimeError) as e:
            print(f"  {entry['name']}: attempt {attempt}/{tries} failed: {e}", file=sys.stderr)
            if attempt == tries:
                raise
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"{entry['name']}: size {os.path.getsize(part)} != {entry['bytes']}")


def fetch(entry, root, dl_dir, keep, tries):
    marker = os.path.join(root, ".navidrive_download", entry["name"] + ".done")
    if os.path.exists(marker):
        return entry["name"], "skipped"
    part = os.path.join(dl_dir, entry["name"] + ".part")
    download(entry, part, tries)
    if sha256_of(part).hexdigest() != entry["sha256"]:
        os.remove(part)
        raise RuntimeError(f"{entry['name']}: sha256 mismatch, removed; rerun to download again")
    with tarfile.open(part) as t:
        # Some CFN Aug image archives hold symlinks where a sample reuses the original log images; their real files
        # come in the cfn_aug_*_links archives, so links are skipped (never followed or created).
        members = [m for m in t if not (m.issym() or m.islnk())]
        try:
            t.extractall(root, members=members, filter="data")
        except TypeError:  # Python without tarfile extraction filters
            t.extractall(root, members=members)
    if keep:
        os.replace(part, os.path.join(dl_dir, entry["name"]))
    else:
        os.remove(part)
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    open(marker, "w").write(entry["sha256"] + "\n")
    return entry["name"], "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="data root to unpack into (the OpenScene dataset root)")
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANIFEST.json"))
    ap.add_argument("--groups", default=",".join(DEFAULT_GROUPS), help="comma list of groups, or 'all'")
    ap.add_argument("--download-dir", default=None, help="where archives are stored while downloading (default <root>)")
    ap.add_argument("--keep-archives", action="store_true", help="keep each .tar after unpacking")
    ap.add_argument("--jobs", type=int, default=2, help="archives downloaded at the same time")
    ap.add_argument("--tries", type=int, default=8)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    groups = manifest["groups"]
    want = list(groups) if args.groups == "all" else args.groups.split(",")
    unknown = [g for g in want if g not in groups]
    if unknown:
        sys.exit(f"unknown groups {unknown}; available: {', '.join(groups)}")
    files = [f for f in manifest["files"] if f["group"] in want]
    total = sum(f["bytes"] for f in files)
    print(f"{len(files)} archives, {total / 1e9:.1f} GB: " + ", ".join(want))

    os.makedirs(args.root, exist_ok=True)
    dl_dir = args.download_dir or args.root
    os.makedirs(dl_dir, exist_ok=True)
    failed = []
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(fetch, f, args.root, dl_dir, args.keep_archives, args.tries): f["name"] for f in files}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                name, status = fut.result()
                print(f"[{i}/{len(files)}] {name} {status}")
            except Exception as e:
                failed.append(futs[fut])
                print(f"[{i}/{len(files)}] {futs[fut]} FAILED: {e}", file=sys.stderr)
    if failed:
        sys.exit(f"{len(failed)} archives failed; rerun the same command to retry them")
    print("all requested archives are in", args.root)


if __name__ == "__main__":
    main()
