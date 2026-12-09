"""Post-activation targets, statistics, and rendering checks."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from utils.gs_normalization import GaussianStandardizer
from utils.noise_to_gs_training import render_supervision


class PostActivationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "statistics.json"
        shapes = {"means": (3,), "scales": (3,), "opacities": (1,), "quats": (4,), "sh0": (3,), "shN": (1, 3)}
        group = {key: {"mean": torch.zeros(shape).tolist(), "variance": torch.ones(shape).tolist()}
                 for key, shape in shapes.items()}
        self.path.write_text(json.dumps({"aggregate": {"normalized": {"parameters": group, "activated": group}}}))
        self.target = {"means": torch.zeros(2, 3), "scales": torch.full((2, 3), -2.),
                       "opacities": torch.zeros(2, 1), "quats": torch.tensor([[2., 0., 0., 0.]]).repeat(2, 1),
                       "features_dc": torch.zeros(2, 3), "features_rest": torch.zeros(2, 1, 3)}

    def test_activation_and_round_trip(self):
        standardizer = GaussianStandardizer(self.path, representation="post_activation")
        encoded = standardizer.encode(self.target)
        torch.testing.assert_close(encoded["scales"], self.target["scales"].exp())
        torch.testing.assert_close(encoded["opacities"], torch.full((2, 1), 0.5))
        torch.testing.assert_close(encoded["quats"][:, 0], torch.ones(2))
        decoded = standardizer.decode(encoded)
        torch.testing.assert_close(decoded["scales"], self.target["scales"])
        torch.testing.assert_close(decoded["opacities"], self.target["opacities"])
        self.assertEqual(standardizer.report()["statistics_group"], "aggregate.normalized.activated")

    def test_clamps_and_render_gradients(self):
        standardizer = GaussianStandardizer(self.path, representation="post_activation")
        encoded = standardizer.encode(self.target)
        encoded["scales"] = torch.tensor([[-0.5, 0.5, 2.], [0.1, 0.1, 0.1]], requires_grad=True)
        encoded["opacities"] = torch.tensor([[-1.], [2.]], requires_grad=True)
        encoded["quats"] = torch.zeros(2, 4)
        activated = standardizer.decode_activated(encoded)
        torch.testing.assert_close(activated["scales"][0], torch.tensor([0., 0.5, 1.]))
        torch.testing.assert_close(activated["opacities"].flatten(), torch.tensor([0., 1.]))
        torch.testing.assert_close(activated["quats"][:, 0], torch.ones(2))
        activated["scales"].sum().backward()
        torch.testing.assert_close(encoded["scales"].grad[0], torch.tensor([0., 1., 0.]))
        decoded = standardizer.decode(encoded)
        self.assertTrue(all(torch.isfinite(value).all() for value in decoded.values()))

    def test_missing_group_and_raw_compatibility(self):
        document = json.loads(self.path.read_text())
        del document["aggregate"]["normalized"]["activated"]
        self.path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, "post-activation statistics"):
            GaussianStandardizer(self.path, representation="post_activation")
        raw = GaussianStandardizer(self.path)
        torch.testing.assert_close(raw.encode(self.target)["scales"], self.target["scales"])

    def test_render_supervision_receives_activated_values(self):
        standardizer = GaussianStandardizer(self.path, representation="post_activation")
        values = standardizer.encode(self.target)
        values["scales"].requires_grad_()
        endpoints = {key: value.unsqueeze(0) for key, value in values.items()}
        views = [{"images": torch.zeros(1, 1, 1, 3), "cameras": {"camera_to_worlds": torch.eye(4).unsqueeze(0)}}]

        def render(gaussians, cameras, batched, sh_degree_zero, post_activation):
            self.assertTrue(post_activation)
            return [gaussians["scales"][0].reshape(1, 1, 3)], None

        loss, _ = render_supervision(endpoints, [0], views, standardizer, render, None, True)
        loss.backward()
        self.assertTrue((values["scales"].grad[0] > 0).all())


if __name__ == "__main__":
    unittest.main()
