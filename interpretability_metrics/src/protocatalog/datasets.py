"""Registry of versioned dataset installations and optional manifest identity."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from protocatalog import CatalogError, resolve_catalog_root, sha256_file
from protometrics.schema import Artifact, Text


class DatasetRegistration(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    dataset_id: Text
    name: Text
    version: Text
    adapter: Text
    root: Text
    manifest: Optional[Artifact] = None
    tags: dict[str, str] = Field(default_factory=dict)
    created_at_utc: Text


def register_dataset(*, name, version, adapter, path, manifest=None, tags=None, root=None):
    root = Path(root) if root is not None else resolve_catalog_root()
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise CatalogError("Dataset path must be an existing directory")
    artifact = None
    if manifest is not None:
        manifest_path = Path(manifest).expanduser().resolve()
        digest, size = sha256_file(manifest_path)
        artifact = Artifact(path=str(manifest_path), bytes=size, sha256=digest)
    record = DatasetRegistration(
        dataset_id=str(uuid.uuid4()),
        name=name,
        version=version,
        adapter=adapter,
        root=str(path),
        manifest=artifact,
        tags=tags or {},
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    ).model_dump()
    try:
        with sqlite3.connect(root / "datasets.sqlite3") as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS datasets "
                "(dataset_id TEXT PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL, record TEXT NOT NULL, "
                "UNIQUE(name,version))"
            )
            connection.execute(
                "INSERT INTO datasets VALUES (?,?,?,?)",
                (record["dataset_id"], name, version, json.dumps(record, allow_nan=False)),
            )
    except sqlite3.IntegrityError as error:
        raise CatalogError(f"Dataset name and version already registered: {name}/{version}") from error
    return record


def list_datasets(root=None):
    root = Path(root) if root is not None else resolve_catalog_root()
    database = root / "datasets.sqlite3"
    if not database.is_file():
        return []
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return [
            DatasetRegistration.model_validate_json(row[0]).model_dump()
            for row in connection.execute("SELECT record FROM datasets ORDER BY name, version")
        ]


def find_dataset(reference, root=None, *, verify=False):
    records = [
        record
        for record in list_datasets(root)
        if record["dataset_id"] == reference or f'{record["name"]}/{record["version"]}' == reference
    ]
    if len(records) != 1:
        raise CatalogError(f"Registered dataset not found or ambiguous: {reference}")
    record = records[0]
    if verify:
        if not Path(record["root"]).is_dir():
            raise CatalogError("Registered dataset directory is unavailable")
        artifact = record["manifest"]
        if artifact:
            try:
                digest, size = sha256_file(artifact["path"])
            except OSError as error:
                raise CatalogError("Registered dataset manifest is unavailable") from error
            if (digest, size) != (artifact["sha256"], artifact["bytes"]):
                raise CatalogError("Registered dataset manifest changed")
    return record
