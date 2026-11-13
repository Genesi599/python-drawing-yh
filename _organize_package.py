# -*- coding: utf-8 -*-
"""整理 python-drawing-yh 包 v2：把用户项目文件/测试数据移出 drawing_yh/。

分档策略（比 v1 更直接）：
- **保留** drawing_yh/ 内：__init__.py + 核心模板模块（violin_function.py 等）
- **移走** drawing_yh/ 内：.xlsx 测试数据、.png 预览、Draft*/test*/main.py 脚本、
  整个用户项目子目录（HanMingMing、HMM 等）
- 名字冲突：按相对路径建子目录

运行：python -X utf8 _organize_package.py
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

REPO = pathlib.Path(r"C:\Users\yh109\Documents\GitHub\python-drawing-yh")
PKG = REPO / "drawing_yh"
ARCHIVE = REPO / "user_project_archive"  # 用户项目文件归档区（不进包）

# 这些 .py 文件名是核心模块，保留在包内
CORE_MODULE_PAT = {"__init__.py"}
# 这些 .py 前缀是核心模板（模板函数库）
CORE_PREFIX = ("violin_function", "violin_adata", "main")  # main.py 后面再人工判
# 这些是明确的用户项目目录，整体移走
USER_PROJECT_DIRS = ["HanMingMing"]


def is_core(f: pathlib.Path) -> bool:
    """判断 drawing_yh/ 下的文件是否属于核心包。"""
    rel = f.relative_to(PKG)
    parts = rel.parts
    name = f.name

    # __init__.py 一律保留
    if name == "__init__.py":
        return True
    # icon/ 全保留
    if parts[0] == "icon":
        return True
    # .py 核心模板（非 Draft/test/tmp）
    if f.suffix == ".py":
        if name.startswith(("Draft", "test", "tmp", "_", "check")):
            return False
        return True
    # 非源码一律移走（.xlsx .png .svg .csv 等）
    return False


def move(f: pathlib.Path) -> None:
    """把文件移到 user_project_archive/（保持相对路径结构）。"""
    rel = f.relative_to(PKG)
    dst = ARCHIVE / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    r = subprocess.run(["git", "mv", str(f), str(dst)], cwd=REPO,
                       capture_output=True, text=True)
    if r.returncode != 0:
        shutil.move(str(f), str(dst))


def main() -> int:
    # 1. 移走用户项目目录（整体）
    for d in USER_PROJECT_DIRS:
        for pd in PKG.rglob(d):
            if pd.is_dir():
                print(f"[项目目录] {pd.relative_to(PKG)}")
                move(pd)

    # 2. 逐文件分档
    to_move: list[pathlib.Path] = []
    kept_py: list[pathlib.Path] = []
    kept_icon = 0

    for f in sorted(PKG.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        if is_core(f):
            if f.suffix == ".py":
                kept_py.append(f)
            else:
                kept_icon += 1
        else:
            to_move.append(f)

    # 3. 执行移走
    size_moved = 0
    for f in to_move:
        size_moved += f.stat().st_size
        move(f)
    print(f"[移走] {len(to_move)} 文件 ({size_moved/1024/1024:.1f} MB)")

    # 4. 删 __pycache__
    for d in list(PKG.rglob("__pycache__")):
        if d.is_dir():
            shutil.rmtree(d)

    # 5. 统计
    all_files = [f for f in PKG.rglob("*") if f.is_file()]
    all_size = sum(f.stat().st_size for f in all_files)
    py_files = [f for f in all_files if f.suffix == ".py"]

    print(f"\n{'='*50}")
    print(f"整理后 drawing_yh/ 包体积：")
    print(f"  .py 源码: {len(py_files)} 文件")
    print(f"  icon/ 图标: {kept_icon} 文件")
    print(f"  全部: {len(all_files)} 文件, {all_size/1024/1024:.1f} MB")
    print(f"\n移走的文件在: {ARCHIVE}")

    # 6. 验证 import 仍能工作
    r = subprocess.run(["python", "-c", "import drawing_yh; print('import OK')"],
                       cwd=REPO, capture_output=True, text=True, timeout=30)
    print(f"\nimport 验证: {'✅ ' + r.stdout.strip() if r.returncode == 0 else '❌ ' + r.stderr[:200]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
