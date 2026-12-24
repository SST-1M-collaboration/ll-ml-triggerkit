"""Build the documentation of every released version and of the working tree, with a menu to go from one to the other. Run by .github/workflows/documentation.yml.

    python docs/build_versions.py OUT        (the packages of docs/requirements.txt and the others listed in docs/conf.py)

    OUT/                the last release (so the addresses without a version keep working)
    OUT/0.4.0/, ...     one folder per tag vX.Y.Z, from FIRST on
    OUT/main/           the working tree: what is not released yet

A release is built from the files of its tag, unchanged; the menu (versions.js) is added to its pages from here, so it also works in the releases made before it existed.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

FIRST = (0, 4, 0)               # the versions before are not built
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def releases():
    """The versions of the tags vX.Y.Z from FIRST on, the last one first."""
    tags = subprocess.run(["git", "tag"], cwd=REPO, check=True, capture_output=True, text=True).stdout.split()
    found = [tuple(map(int, m.groups())) for m in (re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", t) for t in tags) if m]
    return [".".join(map(str, v)) for v in sorted(found, reverse=True) if v >= FIRST]


def build(source, target):
    """The HTML of the documentation of ``source`` (a copy of the repository) in ``target``. The menu is a script asked for on the command line: the conf.py of a tag does not know it."""
    env = {**os.environ, "PYTHONPATH": os.path.join(source, "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([sys.executable, "-m", "sphinx", "-b", "html", "-D", "html_js_files=versions.js", "-d", target + ".doctrees", os.path.join(source, "docs"), target],
                         env=env, capture_output=True, text=True)
    shutil.rmtree(target + ".doctrees", ignore_errors=True)
    if run.returncode:
        raise SystemExit(f"{target}: the build failed\n{run.stdout[-2000:]}\n{run.stderr[-4000:]}")
    print(f"{os.path.basename(target)}: {run.stdout.strip().splitlines()[-3]}", flush=True)


def add_menu(folder, root, current, versions):
    """Write the script of the menu. ``root``: the way from ``folder`` to OUT; ``current``: the version shown in ``folder``."""
    script = open(os.path.join(REPO, "docs", "versions.js"), encoding="utf-8").read()
    data = json.dumps({"root": root, "current": current, "versions": versions})
    with open(os.path.join(folder, "_static", "versions.js"), "w", encoding="utf-8") as handle:
        handle.write(script.replace("/*DATA*/", data))


def main(out):
    out, versions = os.path.abspath(out), releases()
    if not versions:
        raise SystemExit("no tag from v" + ".".join(map(str, FIRST)) + " on: fetch the tags (git fetch --tags; fetch-depth: 0 in the workflow)")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists already")
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(REPO, os.path.join(tmp, "html", "main"))]
        for v in versions:
            source = os.path.join(tmp, "source", v)
            os.makedirs(source)
            archive = subprocess.run(["git", "archive", f"v{v}", "docs", "src", "examples"], cwd=REPO, check=True, capture_output=True).stdout
            subprocess.run(["tar", "x", "-C", source], input=archive, check=True)
            jobs.append((source, os.path.join(tmp, "html", v)))
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(lambda job: build(*job), jobs))
        shutil.copytree(os.path.join(tmp, "html", versions[0]), out)
        for name in ["main"] + versions:
            shutil.copytree(os.path.join(tmp, "html", name), os.path.join(out, name))
    menu = [{"name": f"{v} (latest release)" if v == versions[0] else v, "folder": v} for v in versions] + [{"name": "main (not released)", "folder": "main"}]
    add_menu(out, "", versions[0], menu)
    for name in ["main"] + versions:
        add_menu(os.path.join(out, name), "../", name, menu)
    print("versions:", ", ".join(["main"] + versions), "- shown first:", versions[0])


if __name__ == "__main__":
    main(sys.argv[1])
