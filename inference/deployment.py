"""Validate registered weights without importing models or locking ordinary source."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

import iris_paths
from tools import IRISError
from .results import canonical, file_hash, read_json, resource_path


from .automorph import CORE_GROUPS, WEIGHT_COUNTS


def _invalid_inventory(message: str, **details) -> IRISError:
    return IRISError("MODEL_INVENTORY_INVALID", message, stage="preflight", details=details)


def _digest(value, *, item: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise _invalid_inventory("Registered weights need a valid SHA256 digest.", item=item)
    return value.lower()


def _size(value, *, item: str) -> int:
    if type(value) is not int or value <= 0:
        raise _invalid_inventory("Registered weight size must be a positive integer.", item=item)
    return value


def _weight_path(value, group: str) -> tuple[Path, str]:
    """Check both the supplied project-relative path and its resolved destination."""
    if not isinstance(value, str) or not value:
        raise _invalid_inventory("A registered weight needs a project-relative path.", group=group)
    relative = PurePosixPath(value.replace("\\", "/"))
    if (relative.is_absolute() or PureWindowsPath(value).anchor or ":" in value
            or ".." in relative.parts or relative.parts[:2] != ("weights", group)):
        raise _invalid_inventory("Weight paths must stay in their intended project weight group.",
                                 path=value, group=group)
    try:
        path = resource_path(relative.as_posix())
        group_root = resource_path("weights/" + group)
    except (OSError, ValueError, IRISError) as cause:
        raise _invalid_inventory("The registered weight path is outside its project weight group.",
                                 path=value, group=group) from cause
    if group_root not in path.parents:
        raise _invalid_inventory("The registered weight resolves outside its intended weight group.",
                                 path=value, group=group)
    root = canonical(iris_paths.project_path("."))
    return path, path.relative_to(root).as_posix()


def validate_deployment(config: dict, *, verify_weights: bool = False,
                        all_modes: bool = False) -> dict:
    """Return the manifest plus configured DR paths and truthful verification evidence.

    Daily runs check selected file sizes and always hash the small DR head.
    ``verify_weights`` hashes every selected weight. ``all_modes`` selects the
    complete inventory independently of the configured core/full analysis mode.
    Historical training identity remains separate from actual file verification.
    """
    if type(verify_weights) is not bool or type(all_modes) is not bool:
        raise _invalid_inventory("Weight verification options must be booleans.")
    if not isinstance(config, dict) or config.get("mode") not in {"core", "full"}:
        raise _invalid_inventory("Weight validation requires a core or full analysis mode.")
    try:
        manifest = read_json(resource_path(config["deployment_manifest"]))
    except (KeyError, TypeError, OSError, ValueError, IRISError) as cause:
        raise _invalid_inventory("The deployment manifest could not be read.",
                                 path=config.get("deployment_manifest")) from cause
    if manifest.get("schema_version") != 2:
        raise _invalid_inventory("Unsupported deployment manifest; expected schema version 2.")
    dr = manifest.get("dr")
    configured_dr = config.get("dr")
    if not isinstance(dr, dict) or not isinstance(configured_dr, dict):
        raise _invalid_inventory("The deployment manifest and configuration must define DR weights.")
    entries = manifest.get("automorph_weights")
    if not isinstance(entries, list):
        raise _invalid_inventory("The AutoMorph inventory must be a list of registered checkpoints.")

    scope = "full" if all_modes else config["mode"]
    groups = set(WEIGHT_COUNTS) if scope == "full" else CORE_GROUPS
    selected = []
    seen = set()
    resolved_dr = {}

    def register(value, group, role, expected_digest, expected_bytes, *, selected_scope):
        path, relative = _weight_path(value, group)
        identity = relative.casefold()
        if identity in seen:
            raise _invalid_inventory("The weight inventory contains a duplicate checkpoint path.", path=relative)
        seen.add(identity)
        digest = _digest(expected_digest, item=relative)
        size = _size(expected_bytes, item=relative)
        if selected_scope:
            selected.append((path, relative, group, role, digest, size))
        return relative

    for role in ("encoder", "head"):
        resolved_dr[role] = register(configured_dr.get(role), "DR", role,
                                     dr.get(role + "_sha256"), dr.get(role + "_bytes"),
                                     selected_scope=True)

    counts = {group: 0 for group in groups}
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("group"), str)
                or entry["group"] not in WEIGHT_COUNTS):
            raise _invalid_inventory("The inventory contains an unknown AutoMorph weight group.", entry=entry)
        group = entry["group"]
        relative = entry.get("path")
        if not isinstance(relative, str):
            raise _invalid_inventory("An AutoMorph checkpoint path must be a string.", group=group)
        register("weights/" + relative, group, "checkpoint", entry.get("sha256"),
                 entry.get("bytes"), selected_scope=group in groups)
        if group in counts:
            counts[group] += 1
    expected_counts = {group: WEIGHT_COUNTS[group] for group in groups}
    if counts != expected_counts:
        raise _invalid_inventory("The deployment manifest has an incorrect AutoMorph checkpoint count.",
                                 scope=scope, expected_counts=expected_counts, actual_counts=counts)

    evidence = []
    for path, relative, group, role, digest, expected_bytes in selected:
        try:
            if not path.is_file():
                raise FileNotFoundError("The registered checkpoint is missing or is not a regular file.")
            actual_bytes = path.stat().st_size
            if actual_bytes != expected_bytes:
                raise IRISError("MODEL_WEIGHTS_INVALID", "A registered checkpoint has an unexpected file size.",
                                stage="preflight", details={"path": relative, "group": group,
                                "expected_bytes": expected_bytes, "actual_bytes": actual_bytes})
            actual_digest = file_hash(path) if verify_weights or role == "head" else None
        except IRISError:
            raise
        except OSError as cause:
            raise IRISError("MODEL_WEIGHTS_INVALID", "A registered checkpoint could not be read.",
                            stage="preflight", details={"path": relative, "group": group}) from cause
        if actual_digest is not None and actual_digest != digest:
            raise IRISError("MODEL_WEIGHTS_INVALID", "A registered checkpoint failed SHA256 verification.",
                            stage="preflight", details={"path": relative, "group": group,
                            "expected_sha256": digest, "actual_sha256": actual_digest})
        evidence.append({"path": relative, "group": group, "role": role,
                         "expected_sha256": digest, "actual_sha256": actual_digest,
                         "status": "verified" if actual_digest is not None else "not_checked",
                         "bytes": actual_bytes})

    result = deepcopy(manifest)
    result["dr"].update(resolved_dr)
    for entry in evidence:
        if entry["group"] == "DR":
            result["dr"][entry["role"] + "_sha256"] = entry["expected_sha256"]
    result["integrity"] = {"source_integrity": "not_checked",
                           "weight_integrity": "verified" if verify_weights else "partial",
                           "scope": scope, "weights": evidence}
    return result
