#!/usr/bin/env python3
"""Pin a local checkpoint or verify it and publish a symlink-only export view.

Exit status: 0 success, 1 missing files only, 2 invalid input or view,
3 an existing file does not match its pin. Only status 1 permits a download.
"""
import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "model/checkpoint.json"


class PinMismatch(ValueError):
    """A download must not overwrite an unexpected checkpoint file."""


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key!r}")
        result[key] = value
    return result


def check_name(name):
    # Names also cross a line-oriented shell interface and become download arguments.
    if (not name.isprintable() or name.startswith("-") or any(c in name for c in "\\:*?[")
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"unsafe checkpoint file name: {name!r}")


def load_manifest():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ValueError(f"{MANIFEST}: expected a files object")
    repo, revision = data.get("repository"), data.get("revision")
    if not isinstance(repo, str) or not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo, re.ASCII):
        raise ValueError(f"{MANIFEST}: expected repository ORG/MODEL")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(f"{MANIFEST}: expected a 40-digit hexadecimal revision")
    files = data["files"]
    for name, pin in files.items():
        check_name(name)
        if any(str(parent) in files for parent in Path(name).parents):
            raise ValueError(f"{name}: parent is also a pinned file")
        if (not isinstance(pin, list) or len(pin) != 2 or type(pin[0]) is not int or pin[0] < 0
                or not isinstance(pin[1], str) or not re.fullmatch(r"[0-9a-f]{64}", pin[1])):
            raise ValueError(f"{name}: expected [byte count, SHA-256]")
    return data


def entries(root):
    """Walk real directories only. Unlike a glob, do not ignore read errors."""
    for path in root.iterdir():
        directory = stat.S_ISDIR(path.lstat().st_mode)
        yield path, directory
        if directory:
            yield from entries(path)


def fingerprint(snapshot, name, expected=None):
    path = snapshot / name
    if path.parent.resolve() != path.parent:
        raise ValueError(f"{path}: symlink in snapshot directory path")
    # Hub snapshots link individual files into the same repository's blob store. With
    # huggingface_hub's shared blobs, that blob links on to hub/blobs/<xx>/<sha256>.
    target = path.resolve()
    hub = snapshot.parent.name == "snapshots"
    if not (target.is_relative_to(snapshot) or hub and (
            target.parent == snapshot.parents[1] / "blobs" or target.parents[1] == snapshot.parents[2] / "blobs")):
        raise ValueError(f"{path}: link outside the checkpoint")
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{path}: expected a regular file")
    if expected is not None and before.st_size != expected[0]:
        raise PinMismatch(f"{path}: size mismatch, expected {expected[0]} bytes")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    after = path.stat()
    if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
        raise PinMismatch(f"{path}: changed during verification")
    if expected is not None and digest != expected[1]:
        raise PinMismatch(f"{path}: SHA-256 mismatch, got {digest}")
    return [before.st_size, digest]


def pin(snapshot, data):
    if MANIFEST.parent.is_symlink() or MANIFEST.is_symlink() or MANIFEST.is_relative_to(snapshot):
        raise ValueError(f"{MANIFEST}: unsafe manifest location")
    files = {}
    for path, directory in entries(snapshot):
        if not directory:
            name = str(path.relative_to(snapshot))
            check_name(name)
            files[name] = fingerprint(snapshot, name)
    if not files:
        raise ValueError(f"{snapshot}: no checkpoint files to pin")
    data["files"] = dict(sorted(files.items()))
    with tempfile.TemporaryDirectory(dir=MANIFEST.parent) as tmp:
        staged = Path(tmp) / MANIFEST.name
        staged.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        staged.replace(MANIFEST)


def publish(snapshot, view, files):
    links = {Path(name): Path(os.path.relpath(snapshot / name, (view / name).parent)) for name in files}
    if view.exists():
        directories = {parent for name in links for parent in name.parents}
        for path, directory in entries(view):
            name = path.relative_to(view)
            if directory and name in directories:
                continue
            if not path.is_symlink() or path.readlink() != links.pop(name, None):
                raise ValueError(f"{path}: unexpected checkpoint view entry")
        if links:
            raise ValueError(f"{view}: incomplete checkpoint view; choose a fresh view path")
        return
    view.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=view.parent) as tmp:
        staged = Path(tmp)
        for name, target in links.items():
            link = staged / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
        staged.rename(view)


def verify(snapshot, view, files):
    if not files:
        raise ValueError(f"{MANIFEST}: no files pinned; run tools/checkpoint.py pin SNAPSHOT")
    if (".." in view.parts or view.is_symlink()
            or any(p.is_symlink() and p not in snapshot.parents for p in view.parents)):
        raise ValueError(f"{view}: unsafe view path outside the shared cache")
    snapshot = snapshot.resolve()
    view = view.resolve()
    in_hub = snapshot.parent.name == "snapshots" and snapshot.parents[1].name.startswith("models--")
    protected = snapshot.parents[1] if in_hub else snapshot
    if view.is_relative_to(protected) or snapshot.is_relative_to(view):
        raise ValueError(f"{view}: checkpoint view must be outside the snapshot and its Hub repository")
    missing = []
    for name, expected in files.items():
        try:
            fingerprint(snapshot, name, expected)
        except FileNotFoundError:
            missing.append(name)
    if missing:
        print(f"{snapshot}: missing checkpoint files: {', '.join(missing)}", file=sys.stderr)
        return 1
    publish(snapshot, view, files)
    print(f"Checkpoint verified: {view}")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(usage="%(prog)s (--print-pin | --list-files | pin SNAPSHOT | verify SNAPSHOT VIEW)",
                                     description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-pin", action="store_true")
    mode.add_argument("--list-files", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    try:
        data = load_manifest()
        if args.print_pin and not args.paths:
            print(data["repository"], data["revision"], sep="\n")
        elif args.list_files and not args.paths:
            for name in data["files"]:
                print(name)
        elif args.print_pin or args.list_files:
            parser.error("unexpected path arguments")
        elif len(args.paths) == 2 and args.paths[0] == "pin":
            pin(Path(args.paths[1]).resolve(), data)
        elif len(args.paths) == 3 and args.paths[0] == "verify":
            return verify(Path(args.paths[1]).absolute(), Path(args.paths[2]).absolute(), data["files"])
        else:
            parser.error("expected pin SNAPSHOT or verify SNAPSHOT VIEW")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Checkpoint: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, PinMismatch) else 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
