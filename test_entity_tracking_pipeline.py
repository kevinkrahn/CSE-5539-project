import math
import random
import unittest
from types import SimpleNamespace

import torch

from aggregate_entity_tracking import grouped_metrics, make_comparisons, seed_summary
from convert_entity_tracking_stimuli import generate_template_records
from evaluate_entity_tracking import make_result_records, score_token_sequences, summarize_results


class FakeStoryTemplate:
    def __init__(self):
        self.locations = ["box", "drawer", "bag", "basket"]
        self.details = None

    def generate_story(self, complexity):
        object_counts = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
        objects = [f"object{index}" for index in range(object_counts[complexity])]
        actions = [
            {"action": "move", "object": obj, "from": None, "to": self.locations[index]}
            for index, obj in enumerate(objects)
        ]
        self.details = {
            "character": "Mia",
            "actions": actions,
            "objects": objects,
            "object_categories": ["test"] * len(objects),
            "locations": self.locations[:len(objects)],
        }
        return f"Mia moved {len(objects)} objects."


class UniformLanguageModel(torch.nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.vocabulary_size = vocabulary_size

    def forward(self, input_ids):
        shape = (*input_ids.shape, self.vocabulary_size)
        return SimpleNamespace(logits=torch.zeros(shape, device=input_ids.device))


class ConverterTests(unittest.TestCase):
    def test_generates_all_paper_conditions_deterministically(self):
        state = random.getstate()
        first = generate_template_records("standard", FakeStoryTemplate, 2, 17)
        second = generate_template_records("standard", FakeStoryTemplate, 2, 17)
        self.assertEqual(first, second)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(first), 22)
        self.assertEqual(len({record["item_id"] for record in first}), 22)
        self.assertEqual(
            {(record["complexity"], record["focus_position"]) for record in first},
            {
                (1, 0), (2, 0), (3, 0), (3, 1), (4, 0), (4, 1), (4, 2),
                (5, 0), (5, 1), (5, 2), (5, 3),
            },
        )
        self.assertTrue(all(record["prompt_good"].startswith(record["story"]) for record in first))


class EvaluatorTests(unittest.TestCase):
    def test_sequence_scores_are_sums_not_length_normalized(self):
        model = UniformLanguageModel(vocabulary_size=5)
        scores, counts = score_token_sequences(
            model,
            sequences=[[0, 1, 2], [0, 1, 2, 3]],
            pad_token_id=4,
            batch_size=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(counts, [2, 3])
        self.assertAlmostEqual(scores[0], -2 * math.log(5), places=6)
        self.assertAlmostEqual(scores[1], -3 * math.log(5), places=6)

    def test_result_records_and_summary(self):
        stimuli = [{
            "item_id": "standard-s1-c1-f0-0000",
            "template": "standard",
            "complexity": 1,
            "focus_position": 0,
            "story_index": 0,
            "target_object": "book",
            "correct_location": "box",
        }]
        metadata = {
            "architecture": "mamba3",
            "seed": 1,
            "checkpoint": "/tmp/model.pt",
            "scoring": "summed_log_probability_full_sequence",
        }
        results = make_result_records(stimuli, [-2.0, -3.0], [10, 10], metadata)
        self.assertTrue(results[0]["is_correct"])
        self.assertEqual(results[0]["score_margin"], 1.0)
        summary = summarize_results(results)
        self.assertEqual(summary["overall"]["accuracy"], 1.0)


class AggregatorTests(unittest.TestCase):
    @staticmethod
    def rows():
        rows = []
        accuracies = {
            ("mamba3", 1): [True, True],
            ("mamba3", 2): [True, False],
            ("transformer", 1): [False, True],
            ("transformer", 2): [False, False],
        }
        for (architecture, seed), outcomes in accuracies.items():
            for index, outcome in enumerate(outcomes):
                rows.append({
                    "architecture": architecture,
                    "seed": seed,
                    "checkpoint": f"/{architecture}-{seed}.pt",
                    "template": "standard",
                    "complexity": 1,
                    "focus_position": 0,
                    "is_correct": outcome,
                    "score_margin": 1.0 if outcome else -1.0,
                })
        return rows

    def test_seed_summaries_and_paired_comparison(self):
        conditions = grouped_metrics(
            self.rows(), ("architecture", "seed", "checkpoint", "template", "complexity"),
        )
        summaries = seed_summary(conditions, ("architecture", "template", "complexity"))
        by_architecture = {row["architecture"]: row for row in summaries}
        self.assertEqual(by_architecture["mamba3"]["seed_mean_accuracy"], 0.75)
        self.assertEqual(by_architecture["transformer"]["seed_mean_accuracy"], 0.25)

        comparison = make_comparisons(conditions)[0]
        self.assertEqual(comparison["paired_seeds"], 2)
        self.assertEqual(comparison["architecture_a"], "mamba3")
        self.assertEqual(comparison["paired_difference_a_minus_b"], 0.5)


if __name__ == "__main__":
    unittest.main()
