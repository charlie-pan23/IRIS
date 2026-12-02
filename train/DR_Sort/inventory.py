"""Read renamed inventories and split whole identity groups without leakage."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from .common import CLASSES, PARTITIONS, file_hash, resolve_path


def load_inventory(cfg):
    manifest_path = resolve_path(cfg["data"]["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("classes") != CLASSES:
        raise ValueError("The manifest must explicitly map nodr..pdr to grades 0..4")
    dataset_root = manifest_path.parent
    rows, ids, paths = [], set(), set()
    index_hashes, index_paths, excluded = {}, {}, []
    excluded_ids = set(cfg["data"]["exclude_ids"])
    for domain, spec in cfg["data"]["datasets"].items():
        if spec["fraction"] == 0:
            continue
        if domain not in manifest.get("sample_files", {}):
            raise ValueError(f"Selected dataset is missing from manifest: {domain}")
        index_path = (dataset_root / manifest["sample_files"][domain]).resolve()
        if not index_path.is_relative_to(dataset_root):
            raise ValueError("A sample index escapes the declared dataset root")
        index_hashes[domain] = file_hash(index_path)
        index_paths[domain] = str(index_path)
        entries = json.loads(index_path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, list):
            raise ValueError(f"Expected an array of samples: {index_path}")
        for entry in entries:
            row = dict(entry)
            if row.get("domain") != domain or type(row.get("label")) is not int or CLASSES.get(row.get("class_name")) != row["label"]:
                raise ValueError(f"Invalid class metadata: {row.get('id')}")
            image = (dataset_root / row["image_path"]).resolve()
            if not image.is_relative_to(dataset_root / "images" / domain):
                raise ValueError(f"Image escapes its selected domain: {row['id']}")
            if image.stem != row["id"] or image.parent.name != row["class_name"]:
                raise ValueError(f"Image filename or grade directory mismatch: {row['id']}")
            if row["id"] in ids or str(image).casefold() in paths:
                raise ValueError(f"Repeated ID or image path: {row['id']}")
            ids.add(row["id"])
            paths.add(str(image).casefold())
            if row["id"] in excluded_ids:
                excluded.append(row["id"])
                continue
            row["_image_path"] = str(image)
            rows.append(row)
    rows.sort(key=lambda row: (list(cfg["data"]["datasets"]).index(row["domain"]), row["label"], row["id"]))
    if not rows:
        raise ValueError("The selected inventory is empty")
    info = {"manifest_path": str(manifest_path), "manifest_sha256": file_hash(manifest_path),
            "dataset_root": str(dataset_root), "classes": CLASSES,
            "sample_index_sha256": index_hashes, "sample_index_paths": index_paths,
            "counts": dict(Counter(row["domain"] for row in rows)),
            "total_images": len(rows), "excluded_ids": excluded,
            "excluded_ids_outside_selected_inventory": sorted(excluded_ids - ids),
            "unknown_patient_identity_count": sum(not row.get("patient_group_id") for row in rows)}
    return rows, info


def _counts(rows):
    counts = Counter(row["label"] for row in rows)
    return [counts[i] for i in range(5)]


def _rounded(weights, total):
    values = [value * total / sum(weights) for value in weights]
    result = [math.floor(value) for value in values]
    for i in sorted(range(len(weights)), key=lambda i: (-(values[i] - result[i]), i))[:total - sum(result)]:
        result[i] += 1
    return result


def _take(groups, target):
    """Approximately stratify preordered whole groups, including mixed-grade patients."""
    if target <= 0:
        return [], list(groups)
    if target >= sum(map(len, groups)):
        return list(groups), []
    desired = _rounded(_counts([row for group in groups for row in group]), target)
    current, total = [0] * 5, 0
    selected, remaining = [], []
    for group in groups:
        hist = _counts(group)
        before = sum(abs(desired[i] - current[i]) for i in range(5))
        after = sum(abs(desired[i] - current[i] - hist[i]) for i in range(5))
        if total + len(group) <= target and after < before:
            selected.append(group)
            total += len(group)
            current = [current[i] + hist[i] for i in range(5)]
        else:
            remaining.append(group)
    while remaining and total < target:
        candidates = []
        for index, group in enumerate(remaining):
            if abs(total + len(group) - target) >= abs(total - target):
                continue
            hist = _counts(group)
            error = sum(abs(desired[i] - current[i] - hist[i]) for i in range(5))
            candidates.append((error, index))
        if not candidates:
            break
        _, index = min(candidates)
        group = remaining.pop(index)
        selected.append(group)
        total += len(group)
        hist = _counts(group)
        current = [current[i] + hist[i] for i in range(5)]
    return selected, remaining


def _prefix(groups, target):
    """Take a literal ordered prefix, rounding the boundary to a whole group."""
    selected, total = [], 0
    for group in groups:
        if total >= target:
            break
        if total + len(group) > target:
            if abs(total + len(group) - target) <= abs(total - target):
                selected.append(group)
            break
        selected.append(group)
        total += len(group)
    return selected, list(groups[len(selected):])


def build_partitions(rows, cfg):
    """Assign each known patient/source/content component to one partition only."""
    rows = [dict(row, _feature_index=row.get("_feature_index", i)) for i, row in enumerate(rows)]
    parent = {row["id"]: row["id"] for row in rows}
    if len(parent) != len(rows):
        raise ValueError("Repeated IDs before partitioning")

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for row in rows:
        if not row.get("image_sha256"):
            raise ValueError(f"Image content hash is required for splitting: {row['id']}")
        for field in ("patient_group_id", "source_image_id", "image_sha256"):
            value = row.get(field)
            if not value:
                continue
            key = (field, value)
            if key in owners:
                a, b = find(row["id"]), find(owners[key])
                parent[max(a, b)] = min(a, b)
            else:
                owners[key] = row["id"]
    specs = cfg["data"]["datasets"]
    domain_order = list(specs)
    priority = sorted(domain_order, key=lambda name: (specs[name]["role"] != "ood_test", domain_order.index(name)))
    rank = {name: i for i, name in enumerate(priority)}
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["image_sha256"]].append(row)
    retained, exclusions = [], []
    for digest, group in by_hash.items():
        if len({row["label"] for row in group}) > 1:
            exclusions.extend({"id": row["id"], "reason": "identical_image_conflicting_labels", "image_sha256": digest} for row in group)
        else:
            group.sort(key=lambda row: (rank[row["domain"]], row["id"]))
            retained.append(group[0])
            exclusions.extend({"id": row["id"], "reason": "identical_image_same_label_duplicate", "kept_id": group[0]["id"], "image_sha256": digest} for row in group[1:])
    components = defaultdict(list)
    for row in retained:
        row["split_group_id"] = find(row["id"])
        components[row["split_group_id"]].append(row)
    by_domain = defaultdict(list)
    for component in components.values():
        owner = min({row["domain"] for row in component}, key=rank.__getitem__)
        keep = [row for row in component if row["domain"] == owner]
        by_domain[owner].append(keep)
        exclusions.extend({"id": row["id"], "reason": "known_identity_shared_with_prioritized_domain", "owner_domain": owner, "group_id": row["split_group_id"]}
                          for row in component if row["domain"] != owner)
    partitions = {name: [] for name in PARTITIONS}
    details = {}
    for domain, spec in specs.items():
        if spec["fraction"] == 0:
            continue
        groups = sorted(by_domain[domain], key=lambda group: min(row["id"] for row in group))
        if spec["sampling"] == "random":
            seed = int.from_bytes(hashlib.sha256(f"{cfg['seed']}:{domain}".encode()).digest()[:8], "big")
            random.Random(seed).shuffle(groups)
        elif spec["sampling"] == "reverse":
            groups.reverse()
        eligible = sum(map(len, groups))
        target = math.floor(eligible * spec["fraction"] + 0.5)
        pool, unused = (_take(groups, target) if spec["sampling"] == "random" else _prefix(groups, target))
        local = {name: [] for name in PARTITIONS}
        local["unused"] = [row for group in unused for row in group]
        if spec["role"] == "ood_test":
            local["ood_test"] = [row for group in pool for row in group]
        else:
            names = ("train", "val", "test")
            requested = _rounded([spec["split"][name] for name in names], sum(map(len, pool)))
            positive = [i for i, name in enumerate(names) if spec["split"][name] > 0]
            remainder = pool
            for i in positive:
                chosen, remainder = (remainder, []) if i == positive[-1] else _take(remainder, requested[i])
                local[names[i]] = [row for group in chosen for row in group]
        for name in PARTITIONS:
            partitions[name].extend(local[name])
        details[domain] = {"settings": spec, "eligible_after_deduplication": eligible,
                           "counts": {name: len(local[name]) for name in PARTITIONS},
                           "class_counts": {name: _counts(local[name]) for name in PARTITIONS}}
    seen = {field: {} for field in ("id", "patient_group_id", "source_image_id", "image_sha256", "split_group_id")}
    for name, selected in partitions.items():
        for row in selected:
            for field, mapping in seen.items():
                value = row.get(field)
                if value and value in mapping and mapping[value] != name:
                    raise ValueError(f"Cross-partition leakage: {field}={value}")
                if value:
                    mapping[value] = name
    document = {"schema_version": 1, "seed": cfg["seed"], "class_to_label": CLASSES,
                "counts": {name: len(selected) for name, selected in partitions.items()},
                "datasets": details, "partition_ids": {name: [row["id"] for row in selected] for name, selected in partitions.items()},
                "exclusions": exclusions, "identity_priority": priority,
                "checks": {"sample_ids_disjoint": True, "known_patient_groups_disjoint": True,
                           "known_source_images_disjoint": True, "exact_image_hashes_disjoint": True},
                "unknown_patient_identity_counts": {name: sum(not row.get("patient_group_id") for row in selected) for name, selected in partitions.items()},
                "limitations": "Unknown patient identity and visually similar but nonidentical images may still be correlated; group ratios are approximate."}
    return partitions, document
