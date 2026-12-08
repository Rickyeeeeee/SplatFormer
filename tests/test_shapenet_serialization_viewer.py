import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from utils.noise_to_gs_training import prepare_fixed_count_target
from utils.gaussian_viewer import GsplatBackgroundRenderer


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
            "scales": torch.arange(9, dtype=torch.float32).reshape(3, 3),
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
        gaussians, padding, real_count = viewer.load_serialization(dataset, "chair")
        points = gaussians["means"].numpy()
        expected = prepare_fixed_count_target(dataset.gaussians, dataset.max_gs_num, "morton_rank")
        for key in expected:
            torch.testing.assert_close(gaussians[key], expected[key])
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
        self.assertIs(instance.gaussians, scene[0])

    def test_render_selection_and_color_modes(self):
        instance = viewer.SerializationViewer.__new__(viewer.SerializationViewer)
        instance.lock = threading.RLock()
        instance.gaussians, instance.padding, instance.real_count = viewer.load_serialization(FakeDataset(), "chair")
        instance.points = instance.gaussians["means"].numpy()
        instance.colors = viewer.sequence_colors(5)
        instance.start, instance.end = Value(0), Value(4)
        instance.show_padding, instance.show_lines, instance.point_size = Value(True), Value(False), Value(0.01)
        instance.gs_color, instance.state = Value("Original"), {"view_mode": "gsplat"}
        instance.renderer, instance.server = Mock(), Mock()
        instance.point_handle = instance.line_handle = None
        instance.scene_name, instance.status = "chair", Value("")

        instance.refresh(None)
        selected, colors = instance.renderer.update_scene.call_args.args
        self.assertEqual(len(selected["means"]), 3)
        self.assertIsNone(colors)
        instance.renderer.render_all.assert_called_once()
        self.assertFalse(instance.server.scene.add_point_cloud.call_args.kwargs["visible"])

        instance.gs_color.value = "Morton rank"
        instance.start.value, instance.end.value = 1, 3
        instance.refresh(None)
        selected, colors = instance.renderer.update_scene.call_args.args
        indices = np.arange(1, 4)[~instance.padding[1:4]]
        np.testing.assert_array_equal(colors, instance.colors[indices])
        for key, value in selected.items():
            torch.testing.assert_close(value, instance.gaussians[key][indices])

        padded_index = int(np.flatnonzero(instance.padding)[0])
        instance.start.value = instance.end.value = padded_index
        instance.refresh(None)
        self.assertEqual(len(instance.renderer.update_scene.call_args.args[0]["means"]), 0)
        instance.state["view_mode"] = "pointcloud"
        instance.refresh(None)
        self.assertTrue(instance.server.scene.add_point_cloud.call_args.kwargs["visible"])

    def test_empty_selection_renders_background_without_rasterizing(self):
        client = Mock()
        client.camera._state = SimpleNamespace(update_timestamp=1.0)
        renderer = GsplatBackgroundRenderer(Mock(), {"means": torch.empty(0, 3)}, {"view_mode": "gsplat"},
                                           {"background": [0.0, 0.5, 1.0], "interval": 0.0})
        with patch("utils.gaussian_viewer._render_gsplat_for_camera") as rasterize:
            renderer.render_client(client, force=True)
        rasterize.assert_not_called()
        np.testing.assert_array_equal(client.set_background_image.call_args.args[0][0, 0], [0, 128, 255])

    def test_mode_switch_and_camera_updates(self):
        instance = viewer.SerializationViewer.__new__(viewer.SerializationViewer)
        instance.args = SimpleNamespace(device="cuda")
        instance.view_mode, instance.status = Value("GSplat background"), Value("")
        instance.state, instance.renderer = {"view_mode": "pointcloud"}, Mock()
        instance.refresh = Mock()
        with patch.object(viewer, "_validate_gsplat_available"):
            instance.change_view_mode(None)
        self.assertEqual(instance.state["view_mode"], "gsplat")
        client = Mock()
        instance.on_client_connect(client)
        instance.renderer.render_client.assert_called_once_with(client, force=True)
        callback = client.camera.on_update.call_args.args[0]
        callback(client.camera)
        instance.renderer.render_client.assert_called_with(client)
        instance.view_mode.value = "Point cloud"
        instance.change_view_mode(None)
        instance.renderer.clear_all.assert_called_once()


if __name__ == "__main__":
    unittest.main()
