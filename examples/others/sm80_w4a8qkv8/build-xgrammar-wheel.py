# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the companion XGrammar wheel using existing CMake/FFI/wheel tools.

Use the source archive shipped with this release (including DLPack headers).
No dependencies are downloaded or installed. Run with the target .venv Python.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import tomllib
from wheel.wheelfile import WheelFile

VERSION = "0.2.8.dev0+qwenxml.3e3500e"
COMMIT = "3e3500e9e8e4908575d0693f0e5812b73dd2dc93"
SOURCE_SHA256 = "03a5498f7669458a7e59f7518c06ac23be62b776b59460251760f325fe54122a"


def run(command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_archive", type=Path)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("This release is validated for Linux x86_64 only")
    digest = hashlib.sha256(args.source_archive.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Source archive does not match the pinned release")
    root = args.build_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.source_archive) as archive:
        archive.extractall(root, filter="data")
    source = root / "xgrammar-qwen-boundary"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    # Keep compiler activation flags out of the redistributable ELF RPATH.
    env.pop("LDFLAGS", None)
    compiler = shutil.which(args.cxx)
    if compiler is None:
        raise FileNotFoundError(args.cxx)
    run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            root / "cmake",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-DCMAKE_CXX_COMPILER={compiler}",
            "-DCMAKE_AR=/usr/bin/gcc-ar",
            f"-DCMAKE_CXX_FLAGS=-B{Path(compiler).parent}/",
            "-DCMAKE_RANLIB=/usr/bin/gcc-ranlib",
            "-DCMAKE_SKIP_RPATH=ON",
            "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--as-needed",
            "-DXGRAMMAR_BUILD_CXX_TESTS=OFF",
            "-DXGRAMMAR_ENABLE_CPPTRACE=OFF",
        ],
        env=env,
    )
    run(["cmake", "--build", root / "cmake", "--parallel", args.jobs], env=env)
    package = source / "python/xgrammar"
    library = package / "libxgrammar_bindings.so"
    run(
        [
            sys.executable,
            "-m",
            "tvm_ffi.stub.cli",
            source / "python",
            "--dlls",
            library,
            "--init-lib",
            "xgrammar_bindings",
            "--init-pypkg",
            "xgrammar",
            "--init-prefix",
            "xgrammar.",
        ],
        env=env,
    )
    run(["patchelf", "--set-rpath", "$ORIGIN/../tvm_ffi/lib", library], env=env)
    (package / "_version.py").write_text(
        f'__version__ = version = "{VERSION}"\n'
        f'__version_tuple__ = version_tuple = (0, 2, 8, "dev0", "qwenxml.3e3500e")\n'
        f'__commit_id__ = commit_id = "{COMMIT}"\n'
    )
    stage = root / "wheel"
    shutil.copytree(
        package,
        stage / "xgrammar",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    info = stage / f"xgrammar-{VERSION}.dist-info"
    info.mkdir()
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    fields = [
        "Metadata-Version: 2.3",
        "Name: xgrammar",
        f"Version: {VERSION}",
        f"Summary: {project['description']} (pinned Qwen XML boundary fix)",
        f"Requires-Python: {project['requires-python']}",
        "License: Apache-2.0",
        "Project-URL: Upstream fix, https://github.com/mlc-ai/xgrammar/pull/989",
    ]
    fields.extend(f"Requires-Dist: {r}" for r in project["dependencies"])
    (info / "METADATA").write_text("\n".join(fields) + "\n\n")
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tags = f"{tag}-{tag}-linux_x86_64"
    (info / "WHEEL").write_text(
        "Wheel-Version: 1.0\nGenerator: sm80-pinned-cmake\n"
        f"Root-Is-Purelib: false\nTag: {tags}\n"
    )
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(source / name, info / name)
    provenance = {
        "version": VERSION,
        "source_commit": COMMIT,
        "source_sha256": digest,
        "dlpack_commit": "bbd2f4d32427e548797929af08cfe2a9cbb3cf12",
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "compiler": subprocess.check_output([compiler, "--version"], text=True),
        "python": sys.version,
        "upstream_status": "PR candidate, not stable release",
    }
    (info / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    wheel = output / f"xgrammar-{VERSION}-{tags}.whl"
    if wheel.exists():
        raise FileExistsError(wheel)
    with WheelFile(wheel, "w") as target:
        target.write_files(stage)
    provenance.update(
        wheel=str(wheel), sha256=hashlib.sha256(wheel.read_bytes()).hexdigest()
    )
    (root / "result.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
