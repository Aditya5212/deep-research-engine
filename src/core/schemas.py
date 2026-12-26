"""Lightweight versioned JSON Schema registry for Kafka event contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_SCHEMA_VERSION = "1.0"


class UnsupportedSchemaVersionError(ValueError):
    """Raised when an event declares a schema_version that is not registered."""


class SchemaCompatibilityError(ValueError):
    """Raised when a candidate schema breaks backward compatibility."""


@dataclass(frozen=True)
class _RegisteredContract:
    subject: str
    version: str
    model_cls: type[BaseModel]
    json_schema: dict[str, Any]
    schema_id: str
    description: str


class SchemaRegistration(BaseModel):
    """Serializable metadata + JSON Schema for a registered event contract."""

    subject: str
    version: str
    schema_id: str
    description: str = ""
    json_schema: dict[str, Any] = Field(default_factory=dict)


def _compute_schema_id(json_schema: dict[str, Any]) -> str:
    """Compute a deterministic short SHA-256 fingerprint for a JSON Schema."""
    canonical = json.dumps(json_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def _parse_version_key(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version.split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


class EventSchemaRegistry:
    """Registry of versioned Pydantic event schemas with contract validation.

    Acts as an embedded Schema Registry (no external Confluent container needed):
    - Generates canonical JSON Schema documents directly from Pydantic models.
    - Stamps deterministic ``schema_id`` fingerprints for drift detection.
    - Validates producer and consumer payloads against declared ``schema_version``.
    - Checks backward compatibility across versions (no newly required fields or
      removed required fields).
    """

    def __init__(self, default_version: str = DEFAULT_SCHEMA_VERSION) -> None:
        self.default_version = default_version
        self._contracts: dict[str, dict[str, _RegisteredContract]] = {}

    def register(
        self,
        subject: str,
        version: str,
        model_cls: type[BaseModel],
        *,
        description: str = "",
        check_compatibility: bool = False,
    ) -> SchemaRegistration:
        """Register a Pydantic model as the contract for ``(subject, version)``."""
        json_schema = model_cls.model_json_schema()
        if check_compatibility and subject in self._contracts:
            issues = self.check_backward_compatibility(subject, json_schema)
            if issues:
                raise SchemaCompatibilityError(
                    f"Schema {subject} v{version} is not backward-compatible: " + "; ".join(issues)
                )
        entry = _RegisteredContract(
            subject=subject,
            version=version,
            model_cls=model_cls,
            json_schema=json_schema,
            schema_id=_compute_schema_id(json_schema),
            description=description,
        )
        self._contracts.setdefault(subject, {})[version] = entry
        return self._to_public(entry)

    @staticmethod
    def _to_public(entry: _RegisteredContract) -> SchemaRegistration:
        return SchemaRegistration(
            subject=entry.subject,
            version=entry.version,
            schema_id=entry.schema_id,
            description=entry.description,
            json_schema=entry.json_schema,
        )

    def list_subjects(self) -> list[str]:
        return sorted(self._contracts.keys())

    def list_versions(self, subject: str) -> list[str]:
        versions = self._contracts.get(subject)
        if not versions:
            return []
        return sorted(versions.keys(), key=_parse_version_key)

    def get(self, subject: str, version: str | None = None) -> SchemaRegistration | None:
        versions = self._contracts.get(subject)
        if not versions:
            return None
        target = version or self.list_versions(subject)[-1]
        entry = versions.get(target)
        return self._to_public(entry) if entry is not None else None

    def validate(self, subject: str, payload: dict[str, Any]) -> BaseModel:
        """Validate a JSON object payload against the contract matching ``schema_version``.

        Unversioned legacy payloads fall back to ``default_version`` (``"1.0"``).
        Unknown versions raise ``UnsupportedSchemaVersionError``.
        """
        versions = self._contracts.get(subject)
        if not versions:
            raise UnsupportedSchemaVersionError(f"No schema registered for subject {subject!r}")
        raw_version = payload.get("schema_version")
        if raw_version is None or raw_version == "":
            version = self.default_version
        elif isinstance(raw_version, str):
            version = raw_version
        else:
            raise UnsupportedSchemaVersionError(
                f"Invalid schema_version type for {subject!r}: expected str, got {type(raw_version).__name__}"
            )
        entry = versions.get(version)
        if entry is None:
            supported = ", ".join(self.list_versions(subject))
            raise UnsupportedSchemaVersionError(
                f"Unsupported schema_version {version!r} for subject {subject!r} "
                f"(supported: {supported})"
            )
        return entry.model_cls.model_validate(payload)

    def check_backward_compatibility(
        self,
        subject: str,
        candidate_schema: dict[str, Any],
    ) -> list[str]:
        """Return a list of backward-compatibility violations against the latest version."""
        versions = self.list_versions(subject)
        if not versions:
            return []
        latest = self._contracts[subject][versions[-1]].json_schema
        issues: list[str] = []

        old_required = set(latest.get("required") or [])
        new_required = set(candidate_schema.get("required") or [])
        old_props = latest.get("properties") or {}
        new_props = candidate_schema.get("properties") or {}

        removed_required = sorted(old_required - new_required)
        if removed_required:
            issues.append(f"removed required fields: {removed_required}")

        added_required = sorted(new_required - old_required)
        if added_required:
            issues.append(f"added new required fields without defaults: {added_required}")

        removed_props = sorted(set(old_props.keys()) - set(new_props.keys()))
        if removed_props:
            issues.append(f"removed existing fields: {removed_props}")

        for prop_name, old_spec in old_props.items():
            if prop_name in new_props:
                old_type = old_spec.get("type")
                new_type = new_props[prop_name].get("type")
                if old_type and new_type and old_type != new_type:
                    issues.append(
                        f"changed type of field {prop_name!r} from {old_type!r} to {new_type!r}"
                    )
        return issues

    def export_manifest(self) -> dict[str, Any]:
        """Return a serializable manifest of all registered subjects and versions."""
        subjects: dict[str, Any] = {}
        for subject in self.list_subjects():
            version_list = self.list_versions(subject)
            latest_version = version_list[-1]
            subjects[subject] = {
                "latest_version": latest_version,
                "versions": [
                    self._to_public(self._contracts[subject][v]).model_dump()
                    for v in version_list
                ],
            }
        return {
            "default_version": self.default_version,
            "subject_count": len(subjects),
            "subjects": subjects,
        }

    def summary(self) -> dict[str, str]:
        """Return a compact mapping of subject -> latest version."""
        return {
            subject: self.list_versions(subject)[-1]
            for subject in self.list_subjects()
        }


schema_registry = EventSchemaRegistry()
