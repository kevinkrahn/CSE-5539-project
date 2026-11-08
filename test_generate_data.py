import json
import tempfile
import unittest
from pathlib import Path

from generate_data import (
    OpenAIResponsesClient,
    Plan,
    ProgressDisplay,
    build_prompt,
    load_vocabulary,
    make_plans,
    normalize_story,
    validate_story,
)


VOCABULARY = {
    "nouns": ["ball", "cat"],
    "verbs": ["move", "jump"],
    "adjectives": ["red", "happy"],
}


class GenerationTests(unittest.TestCase):
    def test_plans_are_reproducible(self):
        first = make_plans(20, 17, VOCABULARY, 0, 2, 0.75, 40, 80)
        second = make_plans(20, 17, VOCABULARY, 0, 2, 0.75, 40, 80)
        self.assertEqual(first, second)
        self.assertEqual(len({plan.sample_id for plan in first}), len(first))

    def test_tracking_schedule_is_balanced(self):
        plans = make_plans(24, 17, VOCABULARY, 0, 2, 0.75, 40, 80)
        focus_counts = {}
        for plan in plans:
            focus_counts[plan.tracking_focus] = focus_counts.get(plan.tracking_focus, 0) + 1
        self.assertEqual(focus_counts[None], 6)
        self.assertEqual(set(count for focus, count in focus_counts.items() if focus), {3})

    def test_prompt_contains_experimental_factors(self):
        prompt = build_prompt(
            "ball", "move", "red", ("dialogue",), "object_location", 40, 80,
        )
        self.assertIn('noun "ball"', prompt)
        self.assertIn("dialogue", prompt)
        self.assertIn("final location", prompt)

    def test_validator_accepts_well_formed_story(self):
        plan = Plan("id", 0, "ball", "move", "red", ("dialogue",), None, "prompt")
        paragraph = (
            'Mia had a red ball in her little room. "Let us play," she said to Tom. '
            "They smiled and made a simple plan together."
        )
        story = "\n\n".join([
            paragraph,
            "Tom helped Mia move the ball into a box. They walked around the box and sang a song.",
            "At last they took the ball outside. The two friends played until it was time to go home.",
        ])
        result = validate_story(story, plan, 40, 100)
        self.assertTrue(result.valid, result.errors)

    def test_validator_reports_missing_constraints(self):
        plan = Plan("id", 0, "ball", "move", "red", ("dialogue",), None, "prompt")
        result = validate_story("A cat sat.", plan, 40, 100)
        self.assertFalse(result.valid)
        self.assertTrue(any("missing exact noun" in error for error in result.errors))
        self.assertTrue(any("dialogue" in error for error in result.errors))

    def test_normalization_preserves_paragraphs(self):
        self.assertEqual(normalize_story(" one  two \r\n\r\n three "), "one two\n\nthree")

    def test_vocabulary_validation_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            path.write_text(json.dumps({
                "nouns": ["ball", "ball"],
                "verbs": ["move"],
                "adjectives": ["red"],
            }))
            with self.assertRaisesRegex(ValueError, "duplicates"):
                load_vocabulary(path)

    def test_responses_client_parses_structured_output(self):
        client = OpenAIResponsesClient("test-key", "https://example.test/v1", 1, 0)
        client._post = lambda body, *args: {
            "id": "resp_test",
            "output": [{
                "type": "message",
                "content": [{
                    "type": "output_text",
                    "text": json.dumps({"title": "The Ball", "story": "A red ball can move."}),
                }],
            }],
        }
        plan = Plan("id", 0, "ball", "move", "red", (), None, "prompt")
        output, response_id = client.generate(plan, "test-model", 1.0, 100)
        self.assertEqual(output["title"], "The Ball")
        self.assertEqual(response_id, "resp_test")

    def test_progress_display_writes_diagnostic_log(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "generation.log"
            with ProgressDisplay(1, log_path, enabled=False) as progress:
                progress.update("sample-1", "API request 1/2")
                progress.finish("sample-1", "accepted")
            log = log_path.read_text()
            self.assertIn("starting 1 pending samples", log)
            self.assertIn("API request 1/2", log)
            self.assertIn("accepted", log)


if __name__ == "__main__":
    unittest.main()
