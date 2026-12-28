"""Check that every shipped patch applies to the pinned sources of every release.

FLARE_VERSION selects a release from model/stack.json. The launcher builds its
exporter and runtime from that release plus these patches, so a patch that no
longer applies is the one way a release stops being usable. CPU only.

Pass existing Git repositories that contain the pinned commits to avoid fetching:
  scripts/check-patches.py --hyperflare DIR --recipes DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stack  # noqa: E402
from toolchain import verify_input  # noqa: E402


def git(tree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)


def checkout(origin: Path, revision: str, source: str | None, name: str) -> None:
    """Create a bare object store holding one pinned commit, from a local repository or the network."""
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    if source:
        # An existing checkout: borrow its objects instead of copying or fetching them.
        objects = subprocess.run(["git", "-C", source, "rev-parse", "--git-path", "objects"],
                                 check=True, capture_output=True, text=True).stdout.strip()
        alternates = origin / "objects/info/alternates"
        alternates.write_text(str((Path(source) / objects).resolve()) + "\n")
    else:
        url = f"https://github.com/{stack.get()['sources'][name]}.git"
        subprocess.run(["git", "-C", str(origin), "fetch", "-q", "--no-tags", "--depth=1", url, revision],
                       check=True)
    if git(origin, "cat-file", "-e", f"{revision}^{{commit}}").returncode:
        raise SystemExit(f"{name}: pinned commit {revision} is not available")


def apply_stack(origin: Path, revision: str, tree: Path, patches: list[str]) -> str | None:
    """Apply patches in order to a fresh checkout. Return the first failure, or None."""
    subprocess.run(["git", "-C", str(origin), "worktree", "add", "-q", "--detach", str(tree), revision], check=True)
    for patch in patches:
        result = git(tree, "apply", str(ROOT / patch))
        if result.returncode:
            return f"{patch}: {(result.stderr.strip().splitlines() or ['git apply failed'])[0]}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hyperflare", help="local Git repository that contains the pinned Hyperflare commits")
    parser.add_argument("--recipes", help="local Git repository that contains the pinned recipe commits")
    args = parser.parse_args()
    failures = []
    for name, digest in stack.inputs().items():
        try:
            verify_input(name, digest)
        except (OSError, RuntimeError) as exc:
            failures.append(str(exc))
    if failures:
        raise SystemExit('\n'.join(failures))
    manifest = stack.get()
    exporter = manifest["exporter"]
    runtime = manifest["runtime"]["patches"]
    lab = manifest.get("lab", {})
    stacks = 0
    applied = set()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for release, (hyperflare, recipes) in stack.releases().items():
            hf_origin, rec_origin = root / f"hyperflare-{release}.git", root / f"recipes-{release}.git"
            checkout(hf_origin, hyperflare, args.hyperflare, "engine")
            checkout(rec_origin, recipes, args.recipes, "recipes")
            cases = [("ignition", hf_origin, hyperflare, exporter["engine_patches"]),
                     ("runtime", hf_origin, hyperflare, runtime)]
            cases += [(f"runtime + {name}", hf_origin, hyperflare, runtime + patches)
                      for name, patches in lab.get("runtime", {}).items()]
            cases += [(f"exporter {variant}", rec_origin, recipes, patches)
                      for variant, patches in exporter["variants"].items()]
            cases += [(f"recipe lab {name}", rec_origin, recipes, patches)
                      for name, patches in lab.get("recipes", {}).items()]
            for index, (label, origin, revision, patches) in enumerate(cases):
                error = apply_stack(origin, revision, root / f"tree-{release}-{index}", patches)
                stacks += 1
                applied.update(patches)
                print(f"{'ok  ' if error is None else 'FAIL'} Hyperflare {release}: {label} ({len(patches)} patches)"
                      + (f": {error}" if error else ""))
                if error:
                    failures.append(f"Hyperflare {release}: {label}: {error}")
    shipped = {p.relative_to(ROOT).as_posix() for directory in ("patches", "model/patches")
               for p in (ROOT / directory).rglob("*.patch")}
    for name in sorted(shipped - applied):
        failures.append(f"{name}: shipped but not part of any checked stack")
    print(f"{stacks} stacks, {len(shipped)} shipped patches, {len(failures)} failures")
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
