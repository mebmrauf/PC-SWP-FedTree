"""
Which log files the paper uses.

KB18 repeats, on one reproducible row order, the runs of the four added benchmarks from KB16 and KB17.
When all four KB18 logs exist they replace the older ones. A partial set is refused, because the older
runs used different splits of these benchmarks and must not be mixed with KB18.
"""

import json

KB18_REPLACES = {"kb16b": "kb18a", "kb17b": "kb18b", "kb16d": "kb18c", "kb17d": "kb18d"}


def _find(logs, tag, suffix):
    return [p for p in sorted(logs.glob(f"{tag}_*{suffix}")) if suffix != ".jsonl" or p.name.endswith("datasets.jsonl")]


def log_files(logs, tags, suffix=".jsonl"):
    """Files for run tags such as ("kb16a", "kb16b"), with KB18 replacements where available."""
    have = [t for t in KB18_REPLACES.values() if _find(logs, t, ".jsonl")]
    assert len(have) in (0, 4), f"KB18 is incomplete, only {have} found"
    out = []
    for t in tags:
        out += _find(logs, KB18_REPLACES.get(t, t) if have else t, suffix)
    return out


def check_same_splits(logs):
    """All KB18 notebooks must have seen identical rows and splits."""
    fp = {}
    for p in log_files(logs, list(KB18_REPLACES), "_split_audits.json"):
        a = json.loads(p.read_text(encoding="utf-8"))
        if any("rows_sha" in d for d in a.values()):
            fp[p.name] = {k: (d["rows_sha"], tuple(sorted(d["split_sha"].items()))) for k, d in a.items()}
    if fp:
        assert len(fp) == 4 and len({json.dumps(v, sort_keys=True) for v in fp.values()}) == 1, f"splits differ: {fp}"
    return sorted(fp)
