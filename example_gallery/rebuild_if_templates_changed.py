#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rebuild the example gallery when drawing templates change.

Intended for the local git pre-commit hook. The hook checks staged files; if a
template/module/gallery source changed, this script rebuilds the gallery and
stages the generated HTML, manifest, and preview assets.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GALLERY_DIR = ROOT / "example_gallery"

WATCH_PREFIXES = (
    "drawing_yh/",
    "example_gallery/build_gallery.py",
    "example_gallery/rebuild_if_templates_changed.py",
)
WATCH_SUFFIXES = (".py", ".css", ".csv")

OUTPUT_PREFIXES = (
    "example_gallery/generated/",
    "example_gallery/assets/",
    "example_gallery/pages/",
)
OUTPUT_FILES = (
    "example_gallery/index.html",
    "example_gallery/gallery_manifest.csv",
)


def run_git(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def staged_files() -> list[str]:
    out = run_git(["diff", "--cached", "--name-only", "--diff-filter=ACMRT"]).stdout
    return [line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()]


def should_rebuild(files: list[str]) -> bool:
    for path in files:
        if not path.endswith(WATCH_SUFFIXES):
            continue
        if path.startswith(OUTPUT_PREFIXES) or path in OUTPUT_FILES:
            continue
        if any(path.startswith(prefix) for prefix in WATCH_PREFIXES):
            return True
    return False


def stage_gallery_outputs() -> None:
    paths = [str(GALLERY_DIR / "index.html"), str(GALLERY_DIR / "gallery_manifest.csv")]
    for folder in ["generated", "assets", "pages"]:
        paths.append(str(GALLERY_DIR / folder))
    subprocess.run(["git", "-C", str(ROOT), "add", "--", *paths], check=True)


def main() -> int:
    files = staged_files()
    if not should_rebuild(files):
        print("gallery hook: no template/gallery source change; skip rebuild")
        return 0

    print("gallery hook: template/gallery source changed; rebuilding example gallery")
    # build_gallery.py 需要能 import drawing_yh: 显式带 PYTHONPATH=仓库根
    # (2026-09-14 实证: 从 git hook 的 cwd 端起 subprocess 时, sys.path 不含仓库根,
    #  build_gallery 直接 ModuleNotFoundError 让 commit 失败)
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(GALLERY_DIR / "build_gallery.py")], check=True,
                   cwd=str(ROOT), env=env)
    stage_gallery_outputs()
    print("gallery hook: rebuilt and staged example_gallery outputs")

    # 覆盖率硬门禁：模板函数新增但没登记 Example -> 阻止 commit（2026-12-10）
    checker = GALLERY_DIR / "check_coverage.py"
    if checker.exists():
        rc = subprocess.call([sys.executable, str(checker), "--quiet"],
                             cwd=str(ROOT), env=env)
        if rc != 0:
            print("\ngallery hook: ✗ 有模板未登记进示例网页，commit 已阻断。")
            print("  跑 `python example_gallery/check_coverage.py` 看清单，补齐 "
                  "generate_<name>() + Example(...) 后再提交；")
            print("  若该名字确非模板（工具/辅助），把它加进 "
                  "check_coverage.py 的 NON_TEMPLATE。")
            return 1
        print("gallery hook: ✓ 模板覆盖率检查通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
