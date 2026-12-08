import importlib.util
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.noise_to_gs_training import prepare_fixed_count_target


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "visualize_shapenet_serialization.py"
spec = importlib.util.spec_from_file_location("visualize_shapenet_serialization", SCRIPT)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


class FakeDataset:
    max_gs_num = 5
    tgt_resolution = 128

    def __init__(self):
        self.gaussians = {
            "means": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            "scales": torch.zeros(3, 3),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
            "opacities": torch.zeros(3, 1),
            "features_dc": torch.zeros(3, 1, 3),
            "features_rest": torch.zeros(3, 0, 3),
        }

    def scene_index(self, name):
        return 0

    def load_scene(self, index, sample_views=False):
        return {"data": {128: {"gs_params": self.gaussians}}}


class Value:
    def __init__(self, value):
        self.value = value


class SerializationViewerTest(unittest.TestCase):
    def test_order_and_padding_match_training_with_ties(self):
        dataset = FakeDataset()
        points, padding, real_count = viewer.load_serialization(dataset, "chair")
        expected = prepare_fixed_count_target(dataset.gaussians, dataset.max_gs_num, "morton_rank")
        np.testing.assert_array_equal(points, expected["means"].numpy())
        self.assertEqual(real_count, 3)
        self.assertEqual(int(padding.sum()), 2)
        np.testing.assert_array_equal(points[padding], np.full((2, 3), 0.5))

    def test_scene_switch_and_failed_load_preserve_previous_scene(self):
        instance = viewer.SerializationViewer.__new__(viewer.SerializationViewer)
        instance.lock = threading.RLock()
        instance.dataset = FakeDataset()
        instance.scene_name = "old"
        instance.scene_selector = Value("new")
        instance.start, instance.end = Value(2), Value(3)
        instance.status = Value("")
        instance.refresh = lambda event: None
        scene = viewer.load_serialization(instance.dataset, "new")
        with patch.object(viewer, "load_serialization", return_value=scene):
            instance.change_scene(None)
        self.assertEqual(instance.scene_name, "new")
        self.assertEqual((instance.start.value, instance.end.value), (0, 4))
        instance.scene_selector.value = "broken"
        with patch.object(viewer, "load_serialization", side_effect=RuntimeError("bad checkpoint")):
            instance.change_scene(None)
        self.assertEqual(instance.scene_name, "new")
        self.assertEqual(instance.scene_selector.value, "new")
        self.assertIn("bad checkpoint", instance.status.content)
        self.assertIs(instance.points, scene[0])


if __name__ == "__main__":
    unittest.main()
