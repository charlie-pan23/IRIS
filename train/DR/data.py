"""Build deterministic, group-disjoint splits from the renamed dataset index."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .config import PARTITIONS, PROJECT_ROOT, project_path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(seed: int, domain: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{domain}".encode()).digest()[:8], "big")


def encode_ids(ids, mode: str) -> dict:
    """Store ordered selections as exact consecutive ranges, including holes."""
    ids = sorted(ids)
    if mode == "random":
        return {"encoding": "ids", "count": len(ids), "ids": ids}
    ranges = []
    for sample_id in ids:
        match = re.fullmatch(r"(.+_)(\d+)", sample_id)
        if not match:
            raise ValueError(f"Range encoding requires renamed numeric IDs: {sample_id}")
        prefix, digits = match.groups()
        number = int(digits)
        if ranges:
            previous = re.fullmatch(r"(.+_)(\d+)", ranges[-1]["last"])
            if (previous.group(1) == prefix and len(previous.group(2)) == len(digits)
                    and number == int(previous.group(2)) + 1):
                ranges[-1]["last"] = sample_id
                ranges[-1]["count"] += 1
                continue
        ranges.append({"first": sample_id, "last": sample_id, "count": 1})
    return {"encoding": "ranges", "count": len(ids), "ranges": ranges}


def decode_ids(selection: dict) -> list[str]:
    if selection["encoding"] == "ids":
        result = list(selection["ids"])
    elif selection["encoding"] == "ranges":
        result = []
        for item in selection["ranges"]:
            start = re.fullmatch(r"(.+_)(\d+)", item["first"])
            end = re.fullmatch(r"(.+_)(\d+)", item["last"])
            if not start or not end or start.group(1) != end.group(1):
                raise ValueError("Invalid ID range.")
            first, last = int(start.group(2)), int(end.group(2))
            if last - first + 1 != item["count"] or last < first:
                raise ValueError("ID range count does not match its endpoints.")
            width = len(start.group(2))
            result.extend(f"{start.group(1)}{i:0{width}d}" for i in range(first, last + 1))
    else:
        raise ValueError("Unknown selection encoding.")
    if len(result) != selection["count"] or len(set(result)) != len(result):
        raise ValueError("Selection count or uniqueness check failed.")
    return result


def load_inventory(cfg: dict, root: Path = PROJECT_ROOT, snapshot: Path | None = None):
    manifest_path = snapshot / "manifest.json" if snapshot else project_path(cfg["data"]["manifest"], root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    dataset_root = project_path(cfg["data"]["manifest"], root).parent
    class_map = manifest["classes"]
    if sorted(class_map.values()) != list(range(5)):
        raise ValueError("The manifest must define exactly five unique grades, 0 through 4.")
    records = {}
    sources = {"manifest.json": manifest_path}
    ids, paths = set(), set()
    for domain, spec in cfg["data"]["datasets"].items():
        if spec["fraction"] == 0:
            continue
        if domain not in manifest["sample_files"]:
            raise ValueError(f"Dataset is missing from the manifest: {domain}")
        relative = Path(manifest["sample_files"][domain])
        path = manifest_path.parent / relative
        if not path.resolve().is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("A sample index points outside the inventory directory.")
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError(f"The sample index must be an array: {path}")
        sources[relative.as_posix()] = path
        for row in rows:
            if (row["domain"] != domain or row["class_name"] not in class_map
                    or class_map[row["class_name"]] != row["label"]):
                raise ValueError(f"Inconsistent sample metadata: {row.get('id')}")
            sample_id = row["id"]
            image = (dataset_root / row["image_path"]).resolve()
            if not image.is_relative_to(dataset_root.resolve()):
                raise ValueError(f"Image path escapes the dataset directory: {sample_id}")
            if (Path(row["image_path"]).stem != sample_id
                    or Path(row["image_path"]).parent.name != row["class_name"]):
                raise ValueError(f"Filename or class directory mismatch: {sample_id}")
            path_key = str(image).casefold()
            if sample_id in ids or path_key in paths:
                raise ValueError(f"Duplicate sample ID or image path: {sample_id}")
            ids.add(sample_id)
            paths.add(path_key)
            row = dict(row)
            row["_image_path"] = str(image)
            records[sample_id] = row
    return records, manifest, dataset_root, sources


def _patient_components(records: dict) -> dict[str, str]:
    """Join known patient and source-image identities across all active datasets."""
    parent = {key: key for key in records}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owner = {}
    for sample_id, row in records.items():
        identities = [(field, row.get(field)) for field in ("patient_group_id", "source_image_id")]
        for field, value in identities:
            if not value:
                continue
            key = (field, value)
            if key in owner:
                left, right = find(sample_id), find(owner[key])
                parent[max(left, right)] = min(left, right)
            else:
                owner[key] = sample_id
    return {sample_id: find(sample_id) for sample_id in records}


def _hist(groups) -> list[int]:
    counts = Counter(row["label"] for group in groups for row in group)
    return [counts[i] for i in range(5)]


def _rounded_counts(weights, total: int) -> list[int]:
    norm = sum(weights)
    if not norm:
        return [0] * len(weights)
    exact = [weight / norm * total for weight in weights]
    result = [math.floor(value) for value in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - result[i]), i))
    for index in order[:total - sum(result)]:
        result[index] += 1
    return result


def _take(groups: list[list[dict]], count: int):
    """Take an approximately stratified prefix of a preordered list of groups."""
    size = sum(len(group) for group in groups)
    if count >= size:
        return list(groups), []
    if count <= 0:
        return [], list(groups)
    desired = _rounded_counts(_hist(groups), count)
    current = [0] * 5
    chosen, remaining = [], []
    total = 0
    for group in groups:
        vector = _hist([group])
        before = sum(abs(desired[i] - current[i]) for i in range(5))
        after = sum(abs(desired[i] - current[i] - vector[i]) for i in range(5))
        if total + len(group) <= count and after < before:
            chosen.append(group)
            total += len(group)
            current = [current[i] + vector[i] for i in range(5)]
        else:
            remaining.append(group)
    while total < count and remaining:
        candidates = []
        for index, group in enumerate(remaining):
            if abs(total + len(group) - count) >= abs(total - count):
                continue
            vector = _hist([group])
            error = sum(abs(desired[i] - current[i] - vector[i]) for i in range(5))
            candidates.append((error, index))
        if not candidates:
            break
        _, index = min(candidates)
        group = remaining.pop(index)
        chosen.append(group)
        vector = _hist([group])
        current = [current[i] + vector[i] for i in range(5)]
        total += len(group)
    return chosen, remaining


def check_disjoint(partitions: dict[str, list[dict]]) -> dict:
    owners = {field: {} for field in ("id", "patient_group_id", "source_image_id")}
    for partition in ("train", "val", "test", "ood_test"):
        local_ids = set()
        for row in partitions[partition]:
            if row["id"] in local_ids:
                raise ValueError(f"Duplicate ID inside {partition}: {row['id']}")
            local_ids.add(row["id"])
            for field, mapping in owners.items():
                value = row.get(field)
                if not value:
                    continue
                if value in mapping and mapping[value] != partition:
                    raise ValueError(f"Partition leakage in {field}: {value}")
                mapping[value] = partition
    return {"sample_ids_disjoint": True, "known_patient_groups_disjoint": True,
            "known_source_images_disjoint": True,
            "unknown_patient_identity_is_not_proof_of_independence": True}


def build_splits(cfg: dict, root: Path = PROJECT_ROOT):
    records, manifest, dataset_root, sources = load_inventory(cfg, root)
    components = _patient_components(records)
    by_domain = defaultdict(list)
    for row in records.values():
        by_domain[row["domain"]].append(row)
    specs = cfg["data"]["datasets"]
    active = [domain for domain in specs if specs[domain]["fraction"] > 0]

    def held_out(domain):
        spec = specs[domain]
        return spec["role"] == "ood_test" or (spec["split"]["train"] == 0 and spec["split"]["val"] == 0)

    order = sorted(active, key=lambda domain: not held_out(domain))
    claimed = {}
    result = {key: [] for key in PARTITIONS}
    details, exclusions = {}, []
    for domain in order:
        spec = specs[domain]
        grouped = defaultdict(list)
        excluded = []
        for row in sorted(by_domain[domain], key=lambda row: row["id"]):
            component = components[row["id"]]
            if component in claimed:
                excluded.append(row)
            else:
                grouped[component].append(row)
        groups = sorted(grouped.values(), key=lambda group: min(row["id"] for row in group))
        if spec["sampling"] == "reverse":
            groups.reverse()
        elif spec["sampling"] == "random":
            random.Random(stable_seed(cfg["seed"], domain)).shuffle(groups)
        eligible = sum(map(len, groups))
        target = int(math.floor(eligible * spec["fraction"] + 0.5))
        pool, unused = _take(groups, target)
        local = {key: [] for key in PARTITIONS}
        if spec["role"] == "ood_test":
            local["ood_test"] = [row for group in pool for row in group]
        else:
            actual_pool = sum(map(len, pool))
            requested = _rounded_counts([spec["split"][key] for key in ("train", "val", "test")], actual_pool)
            remaining = pool
            positive = [i for i, key in enumerate(("train", "val", "test")) if spec["split"][key] > 0]
            for index in positive:
                key = ("train", "val", "test")[index]
                selected, remaining = (remaining, []) if index == positive[-1] else _take(remaining, requested[index])
                local[key] = [row for group in selected for row in group]
        local["unused"] = [row for group in unused for row in group]
        for group in pool:
            claimed[components[group[0]["id"]]] = domain
        if excluded:
            exclusions.append({"dataset": domain,
                               "reason": "Known patient/source-image overlap with an earlier selected dataset; held-out datasets have priority.",
                               "selection": encode_ids([row["id"] for row in excluded], "sequential")})
        counts = {key: len(local[key]) for key in PARTITIONS}
        details[domain] = {"settings": spec, "available": len(by_domain[domain]),
                           "eligible_after_overlap_exclusion": eligible,
                           "excluded_overlap": len(excluded), "requested_pool_size": target,
                           "actual_pool_size": sum(counts[key] for key in PARTITIONS if key != "unused"),
                           "counts": counts,
                           "class_counts": {key: _hist([[row] for row in local[key]]) for key in PARTITIONS},
                           "actual_partition_fractions_of_eligible": {key: counts[key] / eligible if eligible else 0 for key in PARTITIONS},
                           "partitions": {key: encode_ids([row["id"] for row in local[key]],
                                                         "sequential" if key == "unused" else spec["sampling"])
                                          for key in PARTITIONS}}
        for key in PARTITIONS:
            result[key].extend(local[key])
    checks = check_disjoint(result)
    active_sources = [domain for domain in active if any(row["domain"] == domain for row in result["train"])]
    domain_order = active_sources + [domain for domain in active if domain not in active_sources]
    domain_map = {domain: i for i, domain in enumerate(domain_order)}
    for key in result:
        result[key].sort(key=lambda row: (domain_map[row["domain"]], row["id"]))
    document = {"schema_version": 1, "seed": cfg["seed"], "class_to_label": manifest["classes"],
                "dataset_root": str(dataset_root), "source_domains": active_sources,
                "domain_to_index": domain_map,
                "inventory_sha256": {name: file_hash(path) for name, path in sources.items()},
                "overlap_priority": "held-out datasets first, then configuration order; a selected patient component belongs to one dataset",
                "datasets": details, "checks": checks,
                "counts": {key: len(value) for key, value in result.items()},
                "unknown_patient_identity_counts": {key: sum(not row.get("patient_group_id") for row in result[key])
                                                    for key in PARTITIONS}}
    return document, result, exclusions, sources


def replay_splits(cfg: dict, document: dict, root: Path = PROJECT_ROOT, snapshot: Path | None = None):
    records, _, _, sources = load_inventory(cfg, root, snapshot)
    actual_hashes = {name: file_hash(path) for name, path in sources.items()}
    if actual_hashes != document["inventory_sha256"]:
        raise ValueError("The saved inventory hashes do not match the current inventory.")
    result = {key: [] for key in PARTITIONS}
    for domain, detail in document["datasets"].items():
        for key, selection in detail["partitions"].items():
            for sample_id in decode_ids(selection):
                if sample_id not in records or records[sample_id]["domain"] != domain:
                    raise ValueError(f"Saved sample cannot be resolved: {sample_id}")
                result[key].append(records[sample_id])
    for key in result:
        result[key].sort(key=lambda row: (document["domain_to_index"][row["domain"]], row["id"]))
    check_disjoint(result)
    if {key: len(value) for key, value in result.items()} != document["counts"]:
        raise ValueError("Replayed split counts do not match the saved split document.")
    return result
