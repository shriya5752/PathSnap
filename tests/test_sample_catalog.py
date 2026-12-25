import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from backend.evaluation import evaluate_prediction
from backend.inference import TripStore, predict_trip
from backend.scoring import ModelScorer
from preprocessing.create_features import candidate_features
from preprocessing.load_data import load_reference, load_trip
from scripts.generate_sample_trips import DEFAULT_ROOT, generate


TRIP_IDS = ["00001001", "00001002", "00001003"]
MODEL = DEFAULT_ROOT.parent / "artifacts" / "person2" / "hgb_full_train.joblib"


def generated_files(root):
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name not in {"README.md", ".gitattributes"}
    }


class SampleCatalogTests(unittest.TestCase):
    def test_regeneration_matches_repository_and_second_run(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            generate(Path(first))
            generate(Path(second))
            self.assertEqual(generated_files(Path(first)), generated_files(Path(second)))
            self.assertEqual(generated_files(Path(first)), generated_files(DEFAULT_ROOT))

    def test_trip_store_loaders_and_metadata(self):
        store = TripStore(DEFAULT_ROOT)
        self.assertEqual(store.trip_ids(), TRIP_IDS)
        catalog = json.loads((DEFAULT_ROOT / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual([entry["trip_id"] for entry in catalog["trips"]], TRIP_IDS)
        for entry in catalog["trips"]:
            trip_id = entry["trip_id"]
            with self.subTest(trip_id=trip_id):
                directory = store.directory(trip_id)
                suffixes = ["track", "nodes", "arcs"]
                if trip_id == TRIP_IDS[0]:
                    suffixes.append("route")
                self.assertEqual({p.name for p in directory.iterdir()}, {
                    f"{trip_id}.{suffix}" for suffix in suffixes
                })
                self.assertEqual(entry["reference_available"], "route" in suffixes)
                trip = load_trip(directory)
                self.assertEqual(len(trip.track), entry["observation_count"])
                self.assertEqual(len(trip.nodes), entry["node_count"])
                self.assertEqual(len(trip.arcs), entry["directed_arc_count"])
                gaps = np.diff(trip.track[:, 2])
                self.assertTrue(np.all(gaps > 0))
                self.assertEqual(int(np.sum(gaps > 10)), int(trip_id == TRIP_IDS[2]))
                if "route" in suffixes:
                    reference = trip.arcs[load_reference(directory, len(trip.arcs))]
                    np.testing.assert_array_equal(reference[:-1, 1], reference[1:, 0])

    def test_parallel_corridors_compete_for_candidates(self):
        directory = TripStore(DEFAULT_ROOT).directory(TRIP_IDS[1])
        trip = load_trip(directory)
        features = candidate_features(trip)
        nearest = features.loc[features.groupby("observation_id")["distance_m"].idxmin()]
        nearest_arcs = trip.arcs[nearest["arc_id"].to_numpy()]
        horizontal = trip.nodes[nearest_arcs[:, 0], 1] == trip.nodes[nearest_arcs[:, 1], 1]
        self.assertEqual(len(set(trip.nodes[nearest_arcs[horizontal, 0], 1])), 2)

    def test_trained_predictions_and_optional_metrics(self):
        scorer = ModelScorer(MODEL)
        store = TripStore(DEFAULT_ROOT)
        for trip_id in TRIP_IDS:
            with self.subTest(trip_id=trip_id):
                directory = store.directory(trip_id)
                prediction = predict_trip(directory, scorer)
                metrics = evaluate_prediction(prediction, directory)
                response = prediction.response(metrics)
                self.assertEqual(response["model_name"], "HistGradientBoostingClassifier + HMM/Viterbi")
                self.assertTrue(response["predicted_arc_ids"])
                self.assertGreaterEqual(len(response["predicted_route"]), 2)
                self.assertGreater(metrics["matched_observations"], 0)
                if trip_id == TRIP_IDS[0]:
                    self.assertIsNotNone(metrics["accuracy"])
                    self.assertGreater(metrics["usable_observations"], 0)
                else:
                    self.assertIsNone(metrics["accuracy"])
                    self.assertIsNone(metrics["sequence_similarity"])
                if trip_id == TRIP_IDS[2]:
                    self.assertGreater(metrics["route_blocks"], 1)
                    gap_index = int(np.argmax(np.diff(prediction.trip.track[:, 2])))
                    self.assertIsNotNone(prediction.comparison.decoded.point_arcs[gap_index])
                    self.assertIsNotNone(prediction.comparison.decoded.point_arcs[gap_index + 1])
                    self.assertEqual(metrics["eligible_pairs"], len(prediction.trip.track) - 2)

    def test_inference_does_not_read_reference(self):
        scorer = ModelScorer(MODEL)
        with TemporaryDirectory() as output:
            root = Path(output)
            generate(root)
            directory = TripStore(root).directory(TRIP_IDS[0])
            reference = directory / f"{TRIP_IDS[0]}.route"
            expected = predict_trip(directory, scorer).response(None)
            reference.write_text("invalid reference\n", encoding="utf-8")
            prediction = predict_trip(directory, scorer)
            self.assertEqual(prediction.response(None), expected)
            with self.assertRaises(ValueError):
                evaluate_prediction(prediction, directory)
