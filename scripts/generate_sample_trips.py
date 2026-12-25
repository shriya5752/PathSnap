"""Generate independent GPS/road inputs for PathSnap's public sample catalog."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random


SEED = 20261128
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "sample_data"
PROVENANCE = "Procedurally generated road geometry and GPS observations. No academic or external data."


@dataclass(frozen=True)
class Journey:
    trip_id: str
    name: str
    description: str
    characteristics: str
    x_positions: tuple[int, ...]
    y_positions: tuple[int, ...]
    waypoints: tuple[tuple[int, int], ...]
    origin: tuple[float, float]
    noise_m: int
    reference: bool = False
    gap_after_arc: int | None = None


JOURNEYS = (
    Journey(
        "00001001", "Urban Turns",
        "A noisy journey through a connected urban-style grid.",
        "Several right-angle turns and an authored reference for evaluation.",
        tuple(range(0, 336, 56)), tuple(range(0, 280, 56)),
        ((0, 0), (2, 0), (2, 2), (4, 2), (4, 4), (5, 4)),
        (77.580, 12.970), 5, reference=True,
    ),
    Journey(
        "00001002", "Parallel Roads",
        "Two directed corridors, 16 metres apart, with cross streets at each grid column.",
        "GPS noise can put observations closer to the competing corridor. No reference metrics.",
        tuple(range(0, 360, 60)), (0, 16),
        ((0, 0), (5, 0)),
        (77.590, 12.970), 12,
    ),
    Journey(
        "00001003", "Signal Gap",
        "A continuous journey through a connected grid with a simulated signal outage.",
        "A 23-second observation interval forces the decoder to start another block.",
        tuple(range(0, 300, 60)), (0, 60, 120),
        ((0, 0), (2, 0), (2, 1), (4, 1)),
        (77.600, 12.970), 5, gap_after_arc=2,
    ),
)


def road_network(journey):
    width = len(journey.x_positions)
    height = len(journey.y_positions)
    nodes = [(x, y) for y in journey.y_positions for x in journey.x_positions]
    arcs = []
    for row in range(height):
        for column in range(width):
            node = row * width + column
            if column + 1 < width:
                arcs.extend(((node, node + 1), (node + 1, node)))
            if row + 1 < height:
                arcs.extend(((node, node + width), (node + width, node)))
    return nodes, arcs


def journey_nodes(journey):
    width = len(journey.x_positions)
    x, y = journey.waypoints[0]
    yield y * width + x
    for target_x, target_y in journey.waypoints[1:]:
        while x != target_x:
            x += 1 if x < target_x else -1
            yield y * width + x
        while y != target_y:
            y += 1 if y < target_y else -1
            yield y * width + x


def coordinates(origin, x, y):
    # Local scales in metres per degree near latitude 13 degrees.
    longitude, latitude = origin
    return f"{longitude + x / 108340:.7f}", f"{latitude + y / 110630:.7f}"


def observations(journey, nodes, route, rng):
    timestamp = 0
    for index, (start, end) in enumerate(route):
        if index == journey.gap_after_arc:
            timestamp += 20
        x, y = nodes[start]
        next_x, next_y = nodes[end]
        for fraction in (1 / 6, 1 / 2, 5 / 6):
            east = x + fraction * (next_x - x) + rng.uniform(-journey.noise_m, journey.noise_m)
            north = y + fraction * (next_y - y) + rng.uniform(-journey.noise_m, journey.noise_m)
            yield (*coordinates(journey.origin, east, north), timestamp)
            timestamp += 3


def write_rows(path, rows):
    contents = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    path.write_text(contents, encoding="utf-8", newline="\n")


def generate(root):
    rng = Random(SEED)
    catalog = []
    for journey in JOURNEYS:
        folder = root / journey.trip_id
        folder.mkdir(parents=True, exist_ok=True)
        basename = folder / journey.trip_id
        nodes, arcs = road_network(journey)
        path = list(journey_nodes(journey))
        route = list(zip(path, path[1:]))
        track = list(observations(journey, nodes, route, rng))
        write_rows(basename.with_suffix(".nodes"), (coordinates(journey.origin, x, y) for x, y in nodes))
        write_rows(basename.with_suffix(".arcs"), arcs)
        write_rows(basename.with_suffix(".track"), track)
        reference_path = basename.with_suffix(".route")
        if journey.reference:
            arc_ids = {arc: index for index, arc in enumerate(arcs)}
            write_rows(reference_path, ((arc_ids[arc],) for arc in route))
        elif reference_path.exists():
            raise FileExistsError(f"Unexpected reference file for a reference-free trip: {reference_path}")

        catalog.append({
            "trip_id": journey.trip_id,
            "name": journey.name,
            "description": journey.description,
            "provenance": PROVENANCE,
            "reference_available": journey.reference,
            "observation_count": len(track),
            "node_count": len(nodes),
            "directed_arc_count": len(arcs),
            "expected_characteristics": journey.characteristics,
        })
    (root / "catalog.json").write_text(
        json.dumps({"seed": SEED, "trips": catalog}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="Destination trip root")
    generate(parser.parse_args().output)
