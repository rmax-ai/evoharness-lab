"""Canonical serialization and non-overwriting experiment bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evoharness.models import BundleManifest, StrictModel


class ArtifactError(ValueError):
    """Stable artifact I/O or integrity failure."""


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def canonical_json(value: StrictModel | dict[str, Any]) -> bytes:
    if isinstance(value, StrictModel):
        value = value.model_dump(mode="json")
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def canonical_jsonl(records: list[StrictModel]) -> bytes:
    lines = [
        json.dumps(record.model_dump(mode="json"), sort_keys=True)
        for record in records
    ]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def write_immutable_bundle(output: Path, files: dict[str, bytes]) -> None:
    """Create files once, or verify byte-identical reruns without overwriting."""

    output.mkdir(parents=True, exist_ok=True)
    if not output.is_dir():
        raise ArtifactError("artifact.output_not_directory")

    for name, content in sorted(files.items()):
        if Path(name).name != name:
            raise ArtifactError("artifact.invalid_name")
        target = output / name
        try:
            with target.open("xb") as handle:
                handle.write(content)
        except FileExistsError:
            try:
                existing = target.read_bytes()
            except OSError as exc:
                raise ArtifactError("artifact.unreadable") from exc
            if existing != content:
                raise ArtifactError("artifact.immutable_conflict") from None
        except OSError as exc:
            raise ArtifactError("artifact.write_failed") from exc


def read_verified_bundle(
    directory: Path,
    expected_kind: str,
) -> tuple[BundleManifest, bytes, dict[str, bytes]]:
    """Validate a bundle's manifest and every declared artifact hash."""

    manifest_path = directory / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise ArtifactError("artifact.manifest_unavailable") from exc

    try:
        manifest = BundleManifest.model_validate_json(manifest_bytes)
    except ValidationError as exc:
        raise ArtifactError("artifact.manifest_invalid") from exc

    if manifest.bundle_kind != expected_kind:
        raise ArtifactError("artifact.wrong_bundle_kind")

    verified: dict[str, bytes] = {}
    for name, expected_hash in manifest.artifact_hashes.items():
        if Path(name).name != name or name == "manifest.json":
            raise ArtifactError("artifact.invalid_name")
        try:
            content = (directory / name).read_bytes()
        except OSError as exc:
            raise ArtifactError("artifact.file_unavailable") from exc
        if sha256_bytes(content) != expected_hash:
            raise ArtifactError("artifact.hash_mismatch")
        verified[name] = content

    return manifest, manifest_bytes, verified
