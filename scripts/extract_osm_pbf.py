"""Clip a local OSM PBF and export a small drive graph without contacting Overpass."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .extract_osm import graph_to_rows, osmnx_module, validate_bbox, write_roads


def clip_highways(source, destination, bbox):
    """Keep ways touching an in-box node and all the nodes those ways reference."""
    import osmium

    west, south, east, north = bbox
    inside = set()
    road_ways = set()
    road_nodes = set()

    class FindInside(osmium.SimpleHandler):
        def node(self, node):
            if node.location.valid() and west <= node.location.lon <= east and south <= node.location.lat <= north:
                inside.add(node.id)

    class FindHighways(osmium.SimpleHandler):
        def way(self, way):
            if "highway" in way.tags and any(node.ref in inside for node in way.nodes):
                road_ways.add(way.id)
                road_nodes.update(node.ref for node in way.nodes)

    FindInside().apply_file(str(source))
    FindHighways().apply_file(str(source))
    if not road_ways:
        raise ValueError("No highway ways with nodes in the requested area.")

    with osmium.SimpleWriter(str(destination)) as writer:
        class WriteHighways(osmium.SimpleHandler):
            def node(self, node):
                if node.id in road_nodes:
                    writer.add_node(node)

            def way(self, way):
                if way.id in road_ways:
                    writer.add_way(way)

        WriteHighways().apply_file(str(source))


def extract_pbf(source, bbox, output):
    bbox = validate_bbox(bbox)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    ox = osmnx_module()
    if not hasattr(ox.graph, "graph_from_pbf"):
        raise ValueError("Install requirements-ingest-pbf.txt in a separate environment for PBF import.")
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".osm-pbf-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        clip = stage / "area.osm.pbf"
        start = perf_counter()
        clip_highways(source, clip, bbox)
        clip_seconds = perf_counter() - start
        start = perf_counter()
        graph = ox.graph.graph_from_pbf(clip, network_type="drive", simplify=False, retain_all=True)
        graph = ox.truncate.truncate_graph_bbox(graph, bbox, truncate_by_edge=True)
        nodes, arcs = graph_to_rows(graph)
        ox.save_graphml(graph, stage / "drive.graphml")
        write_roads(stage, output.name, nodes, arcs)
        stage.rename(output)
    return len(nodes), len(arcs), clip_seconds, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbf", type=Path, help="Local OSM PBF snapshot")
    parser.add_argument("--bbox", required=True, type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--output", required=True, type=Path, help="New directory for the local PBF, GraphML and roads")
    args = parser.parse_args()
    try:
        nodes, arcs, clip_time, export_time = extract_pbf(args.pbf, args.bbox, args.output)
    except ModuleNotFoundError as error:
        if error.name != "osmium":
            raise
        parser.error("Install requirements-ingest-pbf.txt in a separate environment for PBF import.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{args.output / 'drive.graphml'}: {nodes} nodes, {arcs} directed arcs")
    print(f"Local clipping: {clip_time:.3f}s. Graph building and export: {export_time:.3f}s.")


if __name__ == "__main__":
    main()
