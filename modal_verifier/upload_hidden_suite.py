"""Operator-only CLI to upload private_hidden/ tests to the Modal Volume."""

from __future__ import annotations

import argparse
from pathlib import Path

import modal

from modal_verifier.app import HIDDEN_VOLUME_NAME


def upload_hidden_suite(hidden_dir: Path, manifest_path: Path) -> None:
    if not hidden_dir.exists():
        raise FileNotFoundError(f"Hidden test directory does not exist: {hidden_dir}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file does not exist: {manifest_path}")

    vol = modal.Volume.from_name(HIDDEN_VOLUME_NAME, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(manifest_path), "/manifest.json")
        for test_file in sorted(hidden_dir.rglob("test_hidden.py")):
            rel = test_file.relative_to(hidden_dir).as_posix()
            batch.put_file(str(test_file), f"/{rel}")
    print(f"Uploaded hidden suite from {hidden_dir} to Modal Volume '{HIDDEN_VOLUME_NAME}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload private_hidden/ suite to Modal Volume")
    parser.add_argument("--hidden-dir", type=Path, default=Path("private_hidden"))
    parser.add_argument("--manifest", type=Path, default=Path("tasks/public_dev/manifest.json"))
    args = parser.parse_args()
    upload_hidden_suite(args.hidden_dir.resolve(), args.manifest.resolve())


if __name__ == "__main__":
    main()
