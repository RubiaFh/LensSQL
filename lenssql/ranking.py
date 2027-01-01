"""Single-verifier selection. No gold results or path-match labels are used."""
import hashlib
import json
import math
import statistics
from itertools import combinations

from .data import read, records
from .versions import MAX_INPUT, POLICY_VERSION, VERIFIER

WEIGHT = 0.5 / 1.578
DELTA = 0.5


def needs_verification(options, tau=None):
    return len(options) > 1 and (tau is None or options[0]["votes"] < tau)


def validation_scale(path):
    """Population standard deviation over the two orders of every validation pair."""
    values, seen = [], set()
    for row in records(path):
        if row.get("prompt_version") != VERIFIER:
            raise ValueError("Wrong validation prompt version")
        key = row["base_pair_id"], row["orient"]
        if key in seen or row["orient"] not in (0, 1):
            raise ValueError("Duplicate or malformed validation score")
        seen.add(key)
        if not math.isfinite(row["diff"]):
            raise ValueError("Nonfinite validation score")
        values.append(row["diff"])
    if not values or any((pid, 1 - ori) not in seen for pid, ori in seen):
        raise ValueError("Missing validation pair or orientation")
    sigma = statistics.pstdev(values)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid validation scale")
    return sigma


def adapter_id(directory):
    """Bind the scale and downstream scores to the actual adapter, not its path."""
    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (directory / name).open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def export_calibration(directory, validation_logits):
    stamp = dict(prompt_version=VERIFIER, policy_version=POLICY_VERSION,
                 adapter_id=adapter_id(directory), sigma=validation_scale(validation_logits))
    (directory / "calibration.json").write_text(json.dumps(stamp, indent=2), encoding="utf8")
    return stamp


def calibration(path):
    stamp = read(path)
    if (stamp.get("prompt_version") != VERIFIER or stamp.get("policy_version") != POLICY_VERSION
            or not stamp.get("adapter_id") or not math.isfinite(stamp["sigma"]) or stamp["sigma"] <= 0):
        raise ValueError("Invalid or incompatible verifier calibration")
    return stamp


def fingerprint(row):
    """Bind the scores to the exact directional input, prompt and candidate ordering."""
    payload = [POLICY_VERSION, VERIFIER, row.get("as_of"), row["sample_id"], row["i"], row["j"],
               row["pair_id"], row["result_hashes"], row["input_ids"]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def check_input(row):
    if (row.get("prompt_version") != VERIFIER or row.get("policy_version") != POLICY_VERSION
            or not 0 < len(row["input_ids"]) <= MAX_INPUT
            or row.get("input_hash") != fingerprint(row)):
        raise ValueError("Incompatible or stale verifier input")


def choose(options, diffs, sigma, tau=None):
    """Combine antisymmetric pair margins and weighted support (Eq. 9)."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid scale")
    if tau is not None and (not math.isfinite(tau) or tau < 0):
        raise ValueError("Invalid threshold")
    if not options:
        return None, []
    votes = [x["votes"] for x in options]
    if any(not math.isfinite(v) or v <= 0 for v in votes) or votes != sorted(votes, reverse=True):
        raise ValueError("Expected positive, nonincreasing support")
    indices = range(len(options))
    if not needs_verification(options, tau):
        scores = list(votes)
    else:
        scores = [0.0] * len(options)
        for i, j in combinations(indices, 2):
            a, b = diffs.get((i, j)), diffs.get((j, i))
            if (a is None) != (b is None):
                raise ValueError("Incomplete pair")
            u = 0.0 if a is None else (a - b) / (2 * sigma)
            u += WEIGHT * math.log((votes[i] + DELTA) / (votes[j] + DELTA))
            if not math.isfinite(u):
                raise ValueError("Nonfinite pairwise preference")
            scores[i] += u
            scores[j] -= u
    order = sorted(indices, key=lambda i: (-scores[i], i))
    # A successful empty set is eligible. Only flagged nonempty previews are skipped.
    keep = [i for i in order if not (options[i]["all_null"] or options[i]["all_zero"])]
    return (keep or order)[0], scores
