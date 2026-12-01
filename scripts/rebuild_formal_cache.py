"""Rebuild the formal cache from original CAMELS-US inputs in an isolated workspace."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
BUILDER = "scripts/build_formal_dataset.py"
SPLIT_DIR = Path("splits/formal_pub_527")
SPLIT_MANIFEST = SPLIT_DIR / "split_manifest.json"
RAW_MANIFEST = Path("data/manifests/source_files.csv")
ARCHIVAL_README_SHA256 = "67bad32ed74c63b7ead092f225263d816d4af5fe1ea17216b35f1e847ca895fb"
BUILD_INPUTS = (
    BUILDER,
    "configs/formal.json",
    "configs/formal_seed_revision.json",
    "data_contract/feature_manifest.csv",
    "data_contract/formal_531_audit/basin_audit.csv",
    "data_contract/formal_531_audit/source_hashes.json",
    RAW_MANIFEST.as_posix(),
    SPLIT_MANIFEST.as_posix(),
    "src/dataset.py",
    "src/evaluate.py",
    "src/formal.py",
    "src/model.py",
    "src/preprocessing.py",
    "src/project.py",
    "src/train.py",
    "src/training.py",
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def copy_checked(stage, relative, expected):
    source = ROOT / relative
    if digest(source) != expected:
        raise ValueError(f"Source checksum differs: {relative}")
    target = stage / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def bind_raw_paths(manifest, camels_root):
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        columns = reader.fieldnames
    for row in rows:
        relative = PurePosixPath(row["path"]).relative_to("data/raw")
        resolved = (camels_root / relative).resolve()
        if not resolved.is_relative_to(camels_root):
            raise ValueError(f"Source manifest path escapes CAMELS root: {row['path']}")
        row["path"] = str(resolved)
    with manifest.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rebuild(stage, camels_root):
    publication = json.loads((ROOT / "provenance/files.sha256.json").read_text(encoding="utf-8"))
    for relative in BUILD_INPUTS:
        copy_checked(stage, relative, publication[relative])
    bind_raw_paths(stage / RAW_MANIFEST, camels_root)

    split_path = stage / SPLIT_MANIFEST
    archived = split_path.read_bytes()
    split = json.loads(archived)
    output_hashes = split["output_hashes"]
    if output_hashes.pop("README.md", None) != ARCHIVAL_README_SHA256:
        raise ValueError("Historical split documentation differs from the release record")
    for relative, expected in output_hashes.items():
        copy_checked(stage, SPLIT_DIR / relative.replace("\\", "/"), expected)

    # The historical README is not a scientific input and was not published.
    write_json(split_path, split)
    projected_sha256 = digest(split_path)
    command = [sys.executable, "-B", BUILDER]
    subprocess.run(command, cwd=stage, check=True)

    # Restore the archived manifest so the completed cache can use the frozen loader.
    split_path.write_bytes(archived)
    archive_sha256 = digest(split_path)
    meta_path = stage / "data/formal/metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    source_hashes = metadata["source_hashes"]
    if source_hashes[SPLIT_MANIFEST.as_posix()] != projected_sha256:
        raise ValueError("Cache build did not record the staged split manifest")
    source_hashes[SPLIT_MANIFEST.as_posix()] = archive_sha256
    write_json(meta_path, metadata)
    subprocess.run(command, cwd=stage, check=True)

    write_json(
        stage / "raw-cache-build.json",
        {
            "archived_split_manifest_sha256": archive_sha256,
            "build_split_manifest_sha256": projected_sha256,
            "omitted_historical_split_output": {"README.md": ARCHIVAL_README_SHA256},
            "verified_split_outputs": len(output_hashes),
            "builder_sha256": digest(stage / BUILDER),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camels-root", required=True, type=Path, help="directory containing camels_data/")
    parser.add_argument("--out", default=Path("work/raw-cache"), type=Path, help="new directory under work/")
    args = parser.parse_args()
    camels_root = args.camels_root.resolve()
    output = (ROOT / args.out).resolve()
    if not (camels_root / "camels_data").is_dir():
        parser.error("--camels-root must contain camels_data/")
    if output == WORK or not output.is_relative_to(WORK):
        parser.error("--out must be under work/")
    if output.exists():
        parser.error(f"--out already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".raw-cache-{uuid4().hex}"
    stage.mkdir()
    try:
        rebuild(stage, camels_root)
        if output.exists():
            parser.error(f"--out already exists: {output}")
        stage.rename(output)
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)
    print(f"Rebuilt and verified cache: {output / 'data/formal'}")


if __name__ == "__main__":
    main()
