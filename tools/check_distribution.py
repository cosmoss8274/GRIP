"""Check the GRIP wheel and source distribution against the current checkout."""

import argparse
from email.parser import BytesHeaderParser
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import tomllib

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "LICENSE",
    "README.md",
    "MANIFEST.in",
    "pyproject.toml",
    "requirements-test.txt",
    "docs/*.md",
    "docs/assets/grip-logo.png",
    "examples/core.py",
    "tests/**/*.py",
    "tools/*.py",
    "src/grip_models/**/*.py",
)


def check_files(files, expected, generated):
    missing = expected.keys() - files.keys()
    extra = files.keys() - expected.keys() - generated
    if missing or extra:
        raise ValueError(f"Missing files {sorted(missing)}, unexpected files {sorted(extra)}")
    for name, source in expected.items():
        if files[name] != source.read_bytes():
            raise ValueError(f"Contents differ from checkout for {name}")


def check_metadata(data, version):
    headers = BytesHeaderParser().parsebytes(data)
    expected = {"Name": "grip-models", "Version": version, "License-Expression": "MIT"}
    for field, value in expected.items():
        if headers.get_all(field) != [value]:
            raise ValueError(f"Expected {field} {value} in package metadata")


def check_distribution(directory):
    wheels = list(directory.glob("*.whl"))
    sources = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("Expected one wheel and one source distribution")
    wheel, source = wheels[0], sources[0]
    with (ROOT / "pyproject.toml").open("rb") as config:
        version = tomllib.load(config)["project"]["version"]
    base = f"grip_models-{version}"
    if wheel.name != f"{base}-py3-none-any.whl" or source.name != f"{base}.tar.gz":
        raise ValueError("Distribution names or versions do not match")

    with ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        if len(files) != len(archive.namelist()):
            raise ValueError("Duplicate wheel entry")
    info = f"{base}.dist-info"
    required = {f"{info}/{name}" for name in ("METADATA", "RECORD", "WHEEL")}
    if not required.issubset(files):
        raise ValueError(f"Missing wheel metadata {sorted(required - files.keys())}")
    check_metadata(files[f"{info}/METADATA"], version)
    src = ROOT / "src"
    modules = {p.relative_to(src).as_posix(): p for p in src.glob("grip_models/**/*.py")}
    modules[f"{info}/licenses/LICENSE"] = ROOT / "LICENSE"
    check_files(files, modules, required | {f"{info}/top_level.txt"})

    files = {}
    with open_tar(source, "r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            name = member.name.removeprefix(f"{base}/")
            if not member.isfile() or name == member.name or name in files:
                raise ValueError(f"Invalid source entry {member.name}")
            files[name] = archive.extractfile(member).read()
    if "PKG-INFO" not in files:
        raise ValueError("Missing source metadata")
    check_metadata(files["PKG-INFO"], version)
    expected = {
        path.relative_to(ROOT).as_posix(): path
        for pattern in SOURCE_FILES
        for path in ROOT.glob(pattern)
    }
    egg_info = {"PKG-INFO", "SOURCES.txt", "dependency_links.txt", "requires.txt", "top_level.txt"}
    generated = {"PKG-INFO", "setup.cfg"} | {
        f"src/grip_models.egg-info/{name}" for name in egg_info
    }
    check_files(files, expected, generated)
    print(f"Verified {wheel.name} and {source.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "dist")
    check_distribution(parser.parse_args().directory)
