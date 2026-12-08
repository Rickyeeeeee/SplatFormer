"""Checks for scene-aligned, differentiable render supervision."""

import unittest
from unittest import mock

import torch

from utils.noise_to_gs_training import render_supervision


class RenderSupervisionTests(unittest.TestCase):
    def test_selected_camera_matches_selected_image(self):
        standardizer = mock.Mock()
        standardizer.decode.side_effect = lambda gs: gs
        views = [{"images": torch.tensor([0., 1.]).reshape(2, 1, 1, 1).expand(2, 1, 1, 3),
                  "cameras": {"camera_to_worlds": torch.tensor([0., 1.]).reshape(2, 1, 1)}}]

        def render(gs, cameras, batched, sh_degree_zero):
            return [cameras["camera_to_worlds"].reshape(1, 1, 1).expand(1, 1, 3)], None

        with mock.patch("torch.randint", return_value=torch.tensor(1)):
            l1, _ = render_supervision({"means": torch.zeros(1, 1)}, [0], views, standardizer, render, None, True)
        torch.testing.assert_close(l1, torch.tensor(0.))

    def test_scene_alignment_weighting_and_gradients(self):
        class Standardizer:
            def decode(self, gs):
                return gs

        views = []
        for scene in range(2):
            views.append({"images": torch.full((1, 2, 2, 3), float(scene)),
                          "cameras": {"camera_to_worlds": torch.full((1, 4, 4), float(scene))}})
        predicted = torch.tensor([0.25, 0.75, 0.5], requires_grad=True)
        endpoints = {"means": predicted[:, None, None]}

        def render(gs, cameras, batched, sh_degree_zero):
            self.assertTrue(batched and sh_degree_zero)
            return [gs["means"].reshape(1, 1, 1).expand(2, 2, 3)], None

        def perceptual(pred, target):
            return (pred - target).square().mean()

        with mock.patch("torch.randint", return_value=torch.tensor(0)):
            l1, lpips = render_supervision(endpoints, [1, 0, 1], views, Standardizer(), render, perceptual, True)
        torch.testing.assert_close(l1, torch.tensor(2.0 / 3.0))
        torch.testing.assert_close(lpips, torch.tensor((0.75 ** 2 + 0.75 ** 2 + 0.5 ** 2) / 3))
        (10 * l1 + 10 * lpips).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertTrue((predicted.grad != 0).all())


if __name__ == "__main__":
    unittest.main()
