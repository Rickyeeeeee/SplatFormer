"""Equivalence checks for fixed-count batched flow matching."""
import unittest
import gin
import torch

from dataset.scene_loader import SceneMicrobatchSampler
from models.gaussian_dit import flash_attn
from models.gaussian_dit_predictor import GaussianDiTPredictor
from sr import noise_to_gs
from utils.gpu_scene_cache import GPUSceneCache
from utils.noise_to_gs_training import attribute_mse
from utils.spatial_coordinates import batched_morton_order, morton_order


def scene_batch(batch=3, count=5, degree=0, device='cpu'):
    shapes = {'means': (3,), 'scales': (3,), 'opacities': (1,), 'quats': (4,),
              'features_dc': (3,), 'features_rest': (((degree + 1) ** 2 - 1), 3)}
    return {key: torch.randn((batch, count) + shape, device=device) for key, shape in shapes.items()}


class BatchedFlowTests(unittest.TestCase):
    def test_morton_and_paths_match_scene_operations(self):
        torch.manual_seed(3)
        target, noise = scene_batch(), scene_batch()
        noise['means'][0, 1] = noise['means'][0, 0]
        noise['means'][1, :, 0] = 0
        times = torch.tensor([0.01, 0.4, 0.99])
        order = batched_morton_order(noise['means'])
        for index in range(3):
            torch.testing.assert_close(order[index], morton_order(noise['means'][index]))
        for coupling in ('random', 'morton'):
            actual = noise_to_gs.construct_batched_path(target, times, noise, coupling)
            for index in range(3):
                expected = noise_to_gs.construct_path({k: v[index] for k, v in target.items()}, times[index],
                                                      {k: v[index] for k, v in noise.items()}, coupling)
                for got, want in zip(actual, expected):
                    for key in got:
                        torch.testing.assert_close(got[key][index], want[key])

    def test_conversions_loss_and_gradients_match(self):
        torch.manual_seed(7)
        target, noise = scene_batch(degree=1), scene_batch(degree=1)
        times = torch.tensor([0.01, 0.4, 0.99])
        state, _ = noise_to_gs.construct_batched_path(target, times, noise)
        weights = {'means': 2.5, 'opacities': 0.0}
        for output_type in ('x', 'v'):
            for prediction_type in ('x', 'v'):
                output = {k: torch.randn_like(v, requires_grad=True) for k, v in target.items()}
                result = noise_to_gs.convert_batched_prediction(output, state, times, output_type, prediction_type, 0.05)
                actual, _, _ = attribute_mse(result, target, weights)
                expected = 0
                for index in range(3):
                    one = noise_to_gs.convert_prediction({k: v[index] for k, v in output.items()},
                                                          {k: v[index] for k, v in state.items()}, times[index],
                                                          output_type, prediction_type, 0.05)
                    expected = expected + attribute_mse(one, {k: v[index] for k, v in target.items()}, weights)[0] / 3
                torch.testing.assert_close(actual, expected)
                got_grad = torch.autograd.grad(actual, tuple(output.values()), retain_graph=True)
                want_grad = torch.autograd.grad(expected, tuple(output.values()))
                for got, want in zip(got_grad, want_grad):
                    torch.testing.assert_close(got, want)

    def test_cache_gather_preserves_repeats_and_order(self):
        tensors = scene_batch(batch=4)
        flat = {k: v.flatten(0, 1) for k, v in tensors.items()}
        cache = GPUSceneCache(flat, [0, 5, 10, 15, 20], [[3, 1, 3], [0]], 128, preprocessed=True)
        batches = iter(cache.batched())
        for indices in ([3, 1, 3], [0]):
            batch = next(batches)
            for key in tensors:
                torch.testing.assert_close(batch[key], tensors[key][indices])

    def test_cache_can_return_scene_indices(self):
        tensors = scene_batch(batch=4)
        flat = {key: value.flatten(0, 1) for key, value in tensors.items()}
        cache = GPUSceneCache(flat, [0, 5, 10, 15, 20], [[3, 1, 3]], 128, preprocessed=True)
        batch, indices = next(iter(cache.batched(return_indices=True)))
        self.assertEqual(indices, [3, 1, 3])
        torch.testing.assert_close(batch['means'], tensors['means'][indices])

    def test_cache_gather_tracks_sampler_on_each_rank(self):
        tensors = scene_batch(batch=7)
        flat = {key: value.flatten(0, 1) for key, value in tensors.items()}
        for rank in (0, 1):
            expected = iter(SceneMicrobatchSampler(7, [2, 1], rank, 2, True, 42))
            sampler = SceneMicrobatchSampler(7, [2, 1], rank, 2, True, 42)
            cache = GPUSceneCache(flat, list(range(0, 36, 5)), sampler, 128, preprocessed=True)
            batches = iter(cache.batched())
            for _ in range(4):
                indices = next(expected)
                actual = next(batches)
                for key in tensors:
                    torch.testing.assert_close(actual[key], tensors[key][indices])

    @unittest.skipUnless(torch.cuda.is_available() and flash_attn is not None, 'CUDA FlashAttention is required')
    def test_predictor_matches_list_outputs_and_gradients(self):
        for mode, patch, degree, fourier in (('morton_rank', 1, 0, False), ('morton_rank', 4, 1, True), ('current', 1, 0, False), ('gt', 1, 0, False)):
            with self.subTest(mode=mode, patch=patch, degree=degree, fourier=fourier):
                gin.clear_config()
                gin.parse_config('GaussianDiT.depth = 1\nGaussianDiT.channels = 32\nGaussianDiT.num_heads = 4\nGaussianDiT.patch_size = %d' % patch)
                kwargs = {'fourier_input_features': ['means'], 'fourier_num_frequencies': {'means': 2}} if fourier else {}
                model = GaussianDiTPredictor(sh_degree=degree, max_gaussians=5, coordinate_mode=mode, **kwargs).cuda()
                with torch.no_grad():
                    torch.nn.init.normal_(model.backbone.final_layer.linear.weight, std=0.02)
                batch = scene_batch(batch=2, count=5, degree=degree, device='cuda')
                scenes = [{k: v[i] for k, v in batch.items()} for i in range(2)]
                times = torch.tensor([0.3, 0.7], device='cuda')
                references = torch.randn_like(batch['means']) if mode == 'gt' else None
                actual = model(batch, t=times, batch_reference_means=references)
                expected = model(scenes, t=times, batch_reference_means=list(references) if references is not None else None)
                for key in batch:
                    torch.testing.assert_close(actual[key], torch.stack([v[key] for v in expected]), atol=2e-3, rtol=2e-3)
                loss = sum(value.square().sum() for value in actual.values())
                old_loss = sum(value.square().sum() for scene in expected for value in scene.values())
                parameters = tuple(model.parameters())
                actual_grad = torch.autograd.grad(loss, parameters, allow_unused=True)
                expected_grad = torch.autograd.grad(old_loss, parameters, allow_unused=True)
                for actual_value, expected_value in zip(actual_grad, expected_grad):
                    if actual_value is None or expected_value is None:
                        self.assertIs(actual_value, expected_value)
                    else:
                        torch.testing.assert_close(actual_value, expected_value, atol=1e-2, rtol=3e-2)
        gin.clear_config()


if __name__ == '__main__':
    unittest.main()
