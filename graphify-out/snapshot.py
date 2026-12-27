"""Package a Graphify node-link export for offline browsing, or restore its JSON."""
import argparse
import base64
import gzip
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT / "graph.json.gz"
GRAPH = OUT / "graph.json"
VIEW = OUT / "graph.html"


def browser_index(data):
    nodes, links, labels, ids = [], [], {}, {}
    for n in data["nodes"]:
        if n["id"] in ids:
            raise ValueError("Duplicate node ID")
        ids[n["id"]] = len(nodes)
        group = str(n["community"])
        labels[group] = n.get("community_name") or f"Community {group}"
        nodes.append([n["label"], n.get("source_file") or "", n.get("source_location") or "",
                      group, n.get("file_type") or "code", n.get("rationale") or ""])
    for e in data["links"]:
        links.append([ids[e["source"]], ids[e["target"]], e["relation"], e["confidence"],
                      e.get("source_file") or "", e.get("source_location") or ""])
    if not nodes or not links:
        raise ValueError("Expected a non-empty graph")
    return [nodes, links, labels]


def view_parts():
    view = VIEW.read_text(encoding="utf-8")
    before, start, rest = view.partition('<script type="application/octet-stream" id="dataset">')
    payload, end, after = rest.partition("</script>")
    if not start or not end:
        raise ValueError("Missing graph data element in graph.html")
    return before + start, payload, end + after


def pack(data):
    # Only embed the fields used by the UI. Preserve the full export separately.
    before, _, after = view_parts()
    packed = base64.b64encode(compress(browser_index(data))).decode("ascii")
    ARCHIVE.write_bytes(compress(data))
    VIEW.write_bytes((before + packed + after).encode("utf-8"))


def compress(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return gzip.compress(raw.encode("utf-8"), compresslevel=9, mtime=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["unpack", "pack", "check"])
    args = parser.parse_args()
    if args.action == "pack":
        pack(json.loads(GRAPH.read_bytes()))
        return
    raw = gzip.decompress(ARCHIVE.read_bytes())
    data = json.loads(raw)
    if args.action == "unpack":
        if GRAPH.exists():
            if GRAPH.read_bytes() != raw:
                raise SystemExit("graph.json differs from this snapshot. Move it aside before unpacking.")
            return
        with GRAPH.open("xb") as dest:
            dest.write(raw)
        return
    ids = {n["id"] for n in data["nodes"]}
    links = data["links"]
    pairs = {frozenset((e["source"], e["target"])) for e in links}
    if len(ids) != len(data["nodes"]) or len(pairs) != len(links):
        raise SystemExit("Duplicate node or edge")
    if any(len(pair) != 2 or not pair <= ids for pair in pairs):
        raise SystemExit("Invalid edge endpoints")
    _, payload, _ = view_parts()
    if json.loads(gzip.decompress(base64.b64decode(payload))) != browser_index(data):
        raise SystemExit("Browser index does not match the archived graph")
    print(f'{len(ids):,} nodes, {len(links):,} edges at {data["built_at_commit"]}')


if __name__ == "__main__":
    main()
