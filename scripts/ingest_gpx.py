"""Validate a GPX track and write PathSnap longitude/latitude/time observations."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from statistics import median
from xml.etree.ElementTree import ParseError

from defusedxml.ElementTree import fromstring
from defusedxml.common import DefusedXmlException


GPX_NAMESPACES = {"http://www.topografix.com/GPX/1/0", "http://www.topografix.com/GPX/1/1"}
DECODER_GAP_S = 10
MAX_GPX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Observation:
    longitude: float
    latitude: float
    timestamp: datetime


def coordinate(longitude, latitude):
    lon, lat = float(longitude), float(latitude)
    if not (isfinite(lon) and isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Coordinates must be finite WGS84 longitude and latitude.")
    return lon, lat


def read_gpx(path, max_gap_s=None):
    """Return observations in file order without repairing locations or times."""
    if max_gap_s is not None and not (isfinite(max_gap_s) and max_gap_s > 0):
        raise ValueError("Maximum gap must be finite and positive.")
    with path.open("rb") as source:
        contents = source.read(MAX_GPX_BYTES + 1)
    if len(contents) > MAX_GPX_BYTES:
        raise ValueError("GPX file exceeds the 16 MiB input limit.")
    try:
        root = fromstring(contents, forbid_dtd=True)
    except (ParseError, DefusedXmlException) as error:
        raise ValueError(f"Invalid GPX XML: {error}") from error

    namespace, _, tag = root.tag.lstrip("{").partition("}")
    if namespace not in GPX_NAMESPACES or tag != "gpx":
        raise ValueError("Expected a GPX 1.0 or 1.1 document.")
    ns = {"g": namespace}
    tracks = root.findall("g:trk", ns)
    if len(tracks) != 1:
        raise ValueError("Provide exactly one recorded GPX track (trk).")

    observations = []
    for segment_index, segment in enumerate(tracks[0].findall("g:trkseg", ns), start=1):
        points = segment.findall("g:trkpt", ns)
        if not points:
            raise ValueError(f"Track segment {segment_index} is empty.")
        for point_index, point in enumerate(points):
            label = f"Track observation {len(observations) + 1}"
            try:
                lon, lat = coordinate(point.attrib["lon"], point.attrib["lat"])
                value = point.findtext("g:time", default="", namespaces=ns).strip()
                if "T" not in value:
                    raise ValueError("Missing or invalid ISO timestamp.")
                timestamp = datetime.fromisoformat(value)
                if timestamp.utcoffset() is None:
                    raise ValueError("Timestamp must include a UTC offset or Z.")
                timestamp = timestamp.astimezone(timezone.utc)
            except (KeyError, OverflowError, ValueError) as error:
                raise ValueError(f"{label}: {error}") from error

            if observations:
                gap = (timestamp - observations[-1].timestamp).total_seconds()
                if gap <= 0:
                    raise ValueError(f"{label}: duplicate or out-of-order timestamp.")
                if max_gap_s is not None and gap > max_gap_s:
                    raise ValueError(f"{label}: {gap:g}s gap exceeds the configured maximum.")
                if point_index == 0 and gap <= DECODER_GAP_S:
                    raise ValueError(
                        f"{label}: GPX segment boundary would be joined by the decoder. Convert the segments separately."
                    )
            observations.append(Observation(lon, lat, timestamp))
    if len(observations) < 2:
        raise ValueError("A trip must contain at least two track observations.")
    return observations


def track_rows(observations):
    start = observations[0].timestamp
    return (
        f"{point.longitude:.9f} {point.latitude:.9f} {(point.timestamp - start).total_seconds():.6f}\n"
        for point in observations
    )


def sampling_summary(observations):
    gaps = [(end.timestamp - start.timestamp).total_seconds() for start, end in zip(observations, observations[1:])]
    return {
        "observation_count": len(observations),
        "median_gap_s": median(gaps),
        "maximum_gap_s": max(gaps),
        "gaps_over_decoder_threshold": sum(gap > DECODER_GAP_S for gap in gaps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpx", type=Path)
    parser.add_argument("track", type=Path)
    parser.add_argument("--max-gap-s", type=float, help="Reject gaps above this many seconds")
    args = parser.parse_args()
    try:
        observations = read_gpx(args.gpx, args.max_gap_s)
        with args.track.open("x", encoding="utf-8", newline="\n") as destination:
            destination.writelines(track_rows(observations))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(sampling_summary(observations))


if __name__ == "__main__":
    main()
