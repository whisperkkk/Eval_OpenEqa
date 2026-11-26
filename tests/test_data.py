import json
import tempfile
import unittest
from pathlib import Path

from openeqa_eval.data import (
    Question,
    filter_questions,
    list_frames,
    load_dataset,
    missing_episodes,
    sample_indices,
    select_frames,
)

try:  # optional: only used to cross-check the sampler against upstream
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def make_episode(root: Path, episode: str, count: int) -> None:
    folder = root / episode
    folder.mkdir(parents=True)
    for i in range(count):
        (folder / f"{i:05d}-rgb.png").write_bytes(b"")


class SampleIndicesTest(unittest.TestCase):
    def test_matches_upstream_linspace(self):
        if np is None:
            self.skipTest("numpy not installed")
        for available, wanted in [(99, 50), (100, 50), (50, 50), (7, 3), (300, 50)]:
            expected = np.round(np.linspace(0, available - 1, wanted)).astype(int).tolist()
            self.assertEqual(sample_indices(available, wanted), expected, (available, wanted))

    def test_covers_first_and_last(self):
        indices = sample_indices(99, 50)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 98)

    def test_single_frame(self):
        self.assertEqual(sample_indices(99, 1), [0])

    def test_more_frames_than_available(self):
        self.assertEqual(sample_indices(5, 10), [0, 1, 2, 3, 4])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sample_indices(0, 5)
        with self.assertRaises(ValueError):
            sample_indices(10, 0)


class FramesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_episode(self.root, "hm3d-v0/000-hm3d-A", 10)

    def tearDown(self):
        self.tmp.cleanup()

    def test_select_all_frames(self):
        self.assertEqual(len(select_frames(self.root, "hm3d-v0/000-hm3d-A", None)), 10)

    def test_select_sampled_frames(self):
        frames = select_frames(self.root, "hm3d-v0/000-hm3d-A", 3)
        self.assertEqual([f.name for f in frames], ["00000-rgb.png", "00004-rgb.png", "00009-rgb.png"])

    def test_missing_episode_is_loud(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            select_frames(self.root, "hm3d-v0/999-hm3d-Z", 5)
        self.assertIn("999-hm3d-Z", str(ctx.exception))

    def test_only_rgb_frames_counted(self):
        (self.root / "hm3d-v0/000-hm3d-A/notes.txt").write_text("x")
        self.assertEqual(len(list_frames(self.root, "hm3d-v0/000-hm3d-A")), 10)

    def test_missing_episodes(self):
        questions = [
            Question("1", "q", "a", "object recognition", "hm3d-v0/000-hm3d-A"),
            Question("2", "q", "a", "object recognition", "scannet-v0/002-scannet-x"),
        ]
        self.assertEqual(missing_episodes(questions, self.root), ["scannet-v0/002-scannet-x"])


class DatasetTest(unittest.TestCase):
    def test_roundtrip_and_filters(self):
        raw = [
            {
                "question_id": "q1",
                "question": "What is that?",
                "answer": "a chair",
                "category": "object recognition",
                "episode_history": "hm3d-v0/000-hm3d-A",
            },
            {
                "question_id": "q2",
                "question": "How far?",
                "answer": "two meters",
                "category": "spatial understanding",
                "episode_history": "hm3d-v0/000-hm3d-A",
                "extra_answers": ["about 2m", "2 metres"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "open-eqa-v0.json"
            path.write_text(json.dumps(raw))
            questions = load_dataset(path)

        self.assertEqual([q.question_id for q in questions], ["q1", "q2"])
        self.assertIsNone(questions[0].extra_answers)
        self.assertEqual(questions[1].extra_answers, ("about 2m", "2 metres"))

        self.assertEqual([q.question_id for q in filter_questions(questions, categories=["spatial understanding"])], ["q2"])
        self.assertEqual([q.question_id for q in filter_questions(questions, limit=1)], ["q1"])
        self.assertEqual([q.question_id for q in filter_questions(questions, shard=(1, 2))], ["q2"])
        self.assertEqual([q.question_id for q in filter_questions(questions, episodes=["nope"])], [])


if __name__ == "__main__":
    unittest.main()
