"""Shared native record_summary.json schema checks."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "src" / "native" / "summary_schema.json"


def test_native_summary_schema_matches_version_sources():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["schema_version"] == "edgesyncdaq.session.v2"

    common = (ROOT / "src" / "native" / "cpp" / "include" / "edgesyncdaq" / "common.hpp").read_text(
        encoding="utf-8"
    )
    assert f'kSchemaVersion = "{schema["schema_version"]}"' in common

    rust_writer = (ROOT / "src" / "native" / "rust" / "src" / "writer.rs").read_text(
        encoding="utf-8"
    )
    assert f'SCHEMA_VERSION: &str = "{schema["schema_version"]}"' in rust_writer

    manifest = (ROOT / "src" / "edgesyncdaq" / "core" / "manifest.py").read_text(
        encoding="utf-8"
    )
    assert f'MANIFEST_SCHEMA_VERSION = "{schema["schema_version"]}"' in manifest

    assert len(schema["top_level"]) == len(set(schema["top_level"]))
    for section, keys in schema["sections"].items():
        assert section
        assert keys
        assert len(keys) == len(set(keys))
