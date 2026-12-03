"""Parser for Calibre ASCII RDB (results.db) with spatial clustering & script-line provenance blame."""

from __future__ import annotations

import collections
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..engine.provenance import ProvenanceTracker


def _cluster_bboxes(
    bboxes: List[Tuple[float, float, float, float]],
    merge_dist_um: float = 0.60,
) -> List[Tuple[float, float, float, float]]:
    """Merge nearby violation bboxes of the same rule to suppress cascading duplicate reports."""
    clusters: List[List[float]] = []
    for x0, y0, x1, y1 in bboxes:
        placed = False
        for c in clusters:
            if (
                x0 <= c[2] + merge_dist_um
                and x1 >= c[0] - merge_dist_um
                and y0 <= c[3] + merge_dist_um
                and y1 >= c[1] - merge_dist_um
            ):
                c[0] = min(c[0], x0)
                c[1] = min(c[1], y0)
                c[2] = max(c[2], x1)
                c[3] = max(c[3], y1)
                placed = True
                break
        if not placed:
            clusters.append([x0, y0, x1, y1])
    return [(round(c[0], 4), round(c[1], 4), round(c[2], 4), round(c[3], 4)) for c in clusters]


def parse_calibre_rdb(
    rdb_path: Path,
    tracker: Optional[ProvenanceTracker] = None,
    max_clusters_per_rule: int = 5,
) -> Dict[str, object]:
    """Parse Calibre ASCII DRC results database into clustered violations with code-line blame."""
    lines = Path(rdb_path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return {"total_results": 0, "rules": [], "clusters": []}

    header_parts = lines[0].strip().split()
    resolution = float(header_parts[1]) if len(header_parts) >= 2 else 1000.0

    # Calibre RDB rule header: "<local_cnt> <flat_cnt> <comment_line_cnt> <timestamp>"
    cnt_pat = re.compile(r"^(\d+)\s+(\d+)\s+(\d+)\s+.+$")
    poly_pat = re.compile(r"^[pe]\s+\d+\s+(\d+)")
    coord_pat = re.compile(r"^\s*([-+]?\d+)\s+([-+]?\d+)(?:\s+([-+]?\d+)\s+([-+]?\d+))?\s*$")

    rules_raw: Dict[str, List[Tuple[float, float, float, float]]] = collections.defaultdict(list)
    rule_descriptions: Dict[str, str] = {}
    total_results = 0

    i = 1
    n = len(lines)
    while i < n:
        rule_name = lines[i].strip()
        if not rule_name:
            i += 1
            continue
        if i + 1 >= n:
            break
        m = cnt_pat.match(lines[i + 1].strip())
        if not m:
            i += 1
            continue

        local_cnt = int(m.group(1))
        flat_cnt = int(m.group(2))
        comment_lines = int(m.group(3))
        i += 2

        desc_parts: List[str] = []
        for _ in range(comment_lines):
            if i < n:
                desc_parts.append(lines[i].strip())
                i += 1
        desc = " ".join(desc_parts).strip()

        if local_cnt == 0 and flat_cnt == 0:
            continue

        rule_descriptions[rule_name] = desc
        # Read polygon/edge records until next rule header
        while i < n:
            cur = lines[i].strip()
            if not cur:
                i += 1
                continue
            pm = poly_pat.match(cur)
            if pm:
                is_edge = cur.startswith("e ")
                n_items = int(pm.group(1))
                i += 1
                xs: List[float] = []
                ys: List[float] = []
                # For 'p', n_items vertex lines; for 'e', n_items edge-pair lines (usually 1 or 2)
                lines_to_read = n_items
                for _ in range(lines_to_read):
                    if i >= n:
                        break
                    cm = coord_pat.match(lines[i])
                    if cm:
                        g = cm.groups()
                        xs.append(float(g[0]) / resolution)
                        ys.append(float(g[1]) / resolution)
                        if g[2] is not None and g[3] is not None:
                            xs.append(float(g[2]) / resolution)
                            ys.append(float(g[3]) / resolution)
                    i += 1
                if xs and ys:
                    rules_raw[rule_name].append((min(xs), min(ys), max(xs), max(ys)))
                    total_results += 1
            elif i + 1 < n and cnt_pat.match(lines[i + 1].strip()):
                break
            else:
                i += 1

    rule_summaries: List[Dict[str, object]] = []
    all_clusters: List[Dict[str, object]] = []

    for rname, bboxes in sorted(rules_raw.items(), key=lambda kv: -len(kv[1])):
        clustered = _cluster_bboxes(bboxes)
        rule_summaries.append(
            {
                "rule": rname,
                "raw_count": len(bboxes),
                "cluster_count": len(clustered),
                "description": rule_descriptions.get(rname, ""),
            }
        )
        for cbox in clustered[:max_clusters_per_rule]:
            blames = tracker.blame_bbox(*cbox, halo_um=0.25) if tracker else []
            all_clusters.append(
                {
                    "rule": rname,
                    "description": rule_descriptions.get(rname, ""),
                    "bbox_um": list(cbox),
                    "blame": blames,
                }
            )

    return {
        "total_results": total_results,
        "rules": rule_summaries,
        "clusters": all_clusters,
    }
