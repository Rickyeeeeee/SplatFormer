import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from models.gaussian_dit import GaussianDiT, apply_patch_rope, flash_attn
from utils.spatial_coordinates import morton_order, voxel_patch_layout


class PatchRoPETests(unittest.TestCase):
    def test_voxel_patch_layout_and_inverse(self):
        for side, edge in ((4, 2), (8, 4), (6, 2)):
            count, size = side ** 3, edge ** 3
            order, inverse, positions = voxel_patch_layout(count, size)
            axis = torch.linspace(0, 1, side)
            grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1).reshape(-1, 3)
            coordinates = (grid[morton_order(grid)] * (side - 1)).round().long()
            coarse = torch.div(coordinates[order], edge, rounding_mode='floor').reshape(-1, size, 3)
            torch.testing.assert_close(coarse, positions[:, None, :].expand_as(coarse))
            torch.testing.assert_close(order[inverse], torch.arange(count))
            self.assertEqual(len(torch.unique(positions, dim=0)), (side // edge) ** 3)
        for count, size in ((64, 32), (125, 8), (30, 8)):
            with self.assertRaises(ValueError):
                voxel_patch_layout(count, size)

    def test_voxel_rope_axis_rotation_and_relative_scores(self):
        qkv = torch.tensor([1., 0.] * 3).reshape(1, 1, 1, 6).repeat(2, 3, 1, 1)
        positions = torch.tensor([[0, 0, 0], [1, 2, 3]])
        rotated = apply_patch_rope(qkv, positions)
        expected = torch.tensor([math.cos(1), math.sin(1), math.cos(2), math.sin(2), math.cos(3), math.sin(3)])
        torch.testing.assert_close(rotated[1, 0, 0], expected)
        torch.testing.assert_close(rotated[:, 2], qkv[:, 2])
        shifted = apply_patch_rope(qkv, positions + torch.tensor([5, 3, 8]))
        torch.testing.assert_close((rotated[0, 0] * rotated[1, 1]).sum(), (shifted[0, 0] * shifted[1, 1]).sum())

    def test_voxel_validation_and_checkpoint_compatibility(self):
        kwargs = dict(in_channels=3, out_channels=3, max_gaussians=64, channels=32, num_heads=4,
                      depth=1, position_mode='morton_rank', patch_size=8, patch_rope=True)
        old = GaussianDiT(**kwargs)
        new = GaussianDiT(**kwargs, patch_rope_mode='voxel')
        new.load_state_dict(old.state_dict(), strict=True)
        with self.assertRaisesRegex(ValueError, 'perfect cube'):
            GaussianDiT(**{**kwargs, 'patch_size': 32}, patch_rope_mode='voxel')
        with self.assertRaisesRegex(ValueError, 'six channels'):
            GaussianDiT(**{**kwargs, 'channels': 16}, patch_rope_mode='voxel')
        with self.assertRaisesRegex(ValueError, 'patch_rope_mode'):
            GaussianDiT(**kwargs, patch_rope_mode='unknown')

    def test_voxel_fixed_packed_and_output_order(self):
        model = GaussianDiT(in_channels=3, out_channels=3, max_gaussians=216, channels=32, num_heads=4,
                            depth=1, position_mode='morton_rank', patch_size=8, patch_rope=True,
                            patch_rope_mode='voxel', morton_rank_encoding=False)
        with torch.no_grad():
            torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
            torch.nn.init.normal_(model.blocks[0].adaLN_modulation[-1].weight, std=0.1)
        features = torch.randn(2, 64, 3, requires_grad=True)
        times = torch.tensor([0.2, 0.8])
        fixed = {'feat': features, 'timesteps': times, 'fixed_batch': True}
        packed = {'feat': features.flatten(0, 1), 'timesteps': times, 'offset': torch.tensor([64, 128])}
        attention = SimpleNamespace(flash_attn_varlen_qkvpacked_func=lambda qkv, *args, **kwargs: qkv[:, 2])
        with mock.patch('models.gaussian_dit.flash_attn', attention), mock.patch.object(torch.Tensor, 'is_cuda', True):
            block_inputs = []
            handle = model.blocks[0].register_forward_pre_hook(lambda _, args: block_inputs.append(args[5]))
            try:
                result = model(fixed)
            finally:
                handle.remove()
            torch.testing.assert_close(block_inputs[0], voxel_patch_layout(64, 8)[2].repeat(2, 1))
            torch.testing.assert_close(result, model(packed).reshape_as(result))
            other = torch.randn(216, 3)
            combined = model({'feat': torch.cat((other, features[0])), 'timesteps': times[:1].expand(2),
                              'offset': torch.tensor([216, 280])})
            torch.testing.assert_close(combined[216:], result[0])
            _, inverse, _ = model.voxel_layout(64, features.device)
            captured = []
            handle = model.final_layer.register_forward_hook(lambda _, args, output: captured.append(output))
            try:
                actual = model(fixed)
            finally:
                handle.remove()
            torch.testing.assert_close(actual, captured[0].reshape(2, 64, 3)[:, inverse])
            actual.square().sum().backward()
            self.assertGreater(features.grad.abs().sum().item(), 0)
            with self.assertRaisesRegex(ValueError, 'grid side divisible'):
                model({'feat': torch.randn(1, 125, 3), 'timesteps': times[:1], 'fixed_batch': True})

    def test_cube_launcher_voxel_rope_mode(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'train-gaussian-cube-on-shapenet.sh'
        command = 'torchrun() { printf "%s\\n" "$@"; }; source "$1"'
        for value, expected in ((None, 'index'), ('voxel', 'voxel')):
            env = os.environ.copy()
            env.pop('DIT_PATCH_ROPE_MODE', None)
            if value is not None:
                env['DIT_PATCH_ROPE_MODE'] = value
            result = subprocess.run(['bash', '-c', command, 'test', str(script)],
                                    env=env, capture_output=True, text=True, check=True)
            self.assertIn(f"--gin_param=GaussianDiT.patch_rope_mode='{expected}'\n", result.stdout)

    def test_known_rotation_and_relative_scores(self):
        qkv = torch.tensor([[[[1., 0.]], [[1., 0.]], [[3., 4.]]]]).repeat(2, 1, 1, 1)
        rotated = apply_patch_rope(qkv, torch.tensor([0, 1]))
        torch.testing.assert_close(rotated[1, 0, 0], torch.tensor([math.cos(1), math.sin(1)]))
        torch.testing.assert_close(rotated[:, 2], qkv[:, 2])
        shifted = apply_patch_rope(qkv, torch.tensor([8, 9]))
        torch.testing.assert_close((rotated[0, 0] * rotated[1, 1]).sum(), (shifted[0, 0] * shifted[1, 1]).sum())

    def test_validation_and_checkpoint_compatibility(self):
        kwargs = dict(in_channels=3, out_channels=3, channels=32, num_heads=4, depth=1, position_mode='morton_rank')
        old = GaussianDiT(**kwargs)
        new = GaussianDiT(**kwargs, patch_rope=True)
        new.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(set(old.state_dict()), set(new.state_dict()))
        with self.assertRaisesRegex(ValueError, 'even attention head'):
            GaussianDiT(in_channels=3, out_channels=3, channels=12, num_heads=4, depth=1, patch_rope=True)

    def test_shapenet_launcher_defaults_and_override(self):
        root = Path(__file__).resolve().parents[1]
        command = 'torchrun() { printf "%s\\n" "$@"; }; source "$1"'
        for script in ('train-noise-to-gs-on-shapenet.sh', 'train-gaussian-cube-on-shapenet.sh'):
            for value, expected in ((None, 'True'), ('False', 'False')):
                env = os.environ.copy()
                env.pop('DIT_PATCH_ROPE', None)
                if value is not None:
                    env['DIT_PATCH_ROPE'] = value
                result = subprocess.run(['bash', '-c', command, 'test', str(root / 'scripts' / script)],
                                        env=env, capture_output=True, text=True, check=True)
                self.assertIn(f'--gin_param=GaussianDiT.patch_rope={expected}\n', result.stdout)

    def test_morton_rank_encoding_switch_in_fixed_and_packed_paths(self):
        kwargs = dict(in_channels=3, out_channels=3, max_gaussians=5, channels=32, num_heads=4,
                      depth=1, position_mode='morton_rank', patch_size=4, patch_rope=True)
        models = [GaussianDiT(**kwargs), GaussianDiT(**kwargs, morton_rank_encoding=True),
                  GaussianDiT(**kwargs, morton_rank_encoding=False)]
        for model in models[1:]:
            model.load_state_dict(models[0].state_dict(), strict=True)
        features = torch.randn(2, 5, 3)
        times = torch.tensor([0.2, 0.8])
        fixed = {'feat': features, 'timesteps': times, 'fixed_batch': True}
        packed = {'feat': features.flatten(0, 1), 'timesteps': times, 'offset': torch.tensor([5, 10])}
        attention = SimpleNamespace(flash_attn_varlen_qkvpacked_func=lambda qkv, *args, **kwargs: qkv[:, 2])
        captured = []
        with mock.patch('models.gaussian_dit.flash_attn', attention), mock.patch.object(torch.Tensor, 'is_cuda', True):
            for model in models:
                for data in (fixed, packed):
                    inputs = []
                    handle = model.patch_embedding.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
                    try:
                        model(data)
                    finally:
                        handle.remove()
                    captured.append(inputs[0].reshape(2, 2, 4, 32))
        for index in range(0, len(captured), 2):
            torch.testing.assert_close(captured[index], captured[index + 1])
        torch.testing.assert_close(captured[0], captured[2])
        difference = (captured[0] - captured[4]).reshape(2, 8, 32)
        torch.testing.assert_close(difference[:, :5], models[0].position_embedding[:5].expand(2, -1, -1))
        torch.testing.assert_close(difference[:, 5:], torch.zeros_like(difference[:, 5:]))

    def test_cube_launcher_morton_rank_encoding_defaults_and_override(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'train-gaussian-cube-on-shapenet.sh'
        command = 'torchrun() { printf "%s\\n" "$@"; }; source "$1"'
        for value, expected in ((None, 'True'), ('False', 'False')):
            env = os.environ.copy()
            env.pop('DIT_MORTON_RANK_ENCODING', None)
            if value is not None:
                env['DIT_MORTON_RANK_ENCODING'] = value
            result = subprocess.run(['bash', '-c', command, 'test', str(script)],
                                    env=env, capture_output=True, text=True, check=True)
            self.assertIn(f'--gin_param=GaussianDiT.morton_rank_encoding={expected}\n', result.stdout)

    @unittest.skipUnless(torch.cuda.is_available() and flash_attn is not None, 'CUDA FlashAttention is required')
    def test_fixed_and_packed_paths_with_partial_patches_and_gradients(self):
        torch.manual_seed(3)
        model = GaussianDiT(in_channels=3, out_channels=3, max_gaussians=8, channels=32, num_heads=4,
                            depth=1, position_mode='morton_rank', patch_size=4, patch_rope=True).cuda()
        with torch.no_grad():
            torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
            torch.nn.init.normal_(model.blocks[0].adaLN_modulation[-1].weight, std=0.1)
        features = torch.randn(2, 5, 3, device='cuda', requires_grad=True)
        times = torch.tensor([0.2, 0.8], device='cuda')
        fixed = model({'feat': features, 'timesteps': times, 'fixed_batch': True})
        packed = model({'feat': features.flatten(0, 1), 'timesteps': times, 'offset': torch.tensor([5, 10], device='cuda')})
        torch.testing.assert_close(fixed, packed.reshape_as(fixed), atol=2e-3, rtol=2e-3)
        different = torch.randn(3, 3, device='cuda')
        inputs = torch.cat((different, features[0]))
        combined = model({'feat': inputs, 'timesteps': times, 'offset': torch.tensor([3, 8], device='cuda')})
        single = model({'feat': features[0], 'timesteps': times[1:], 'offset': torch.tensor([5], device='cuda')})
        torch.testing.assert_close(combined[3:], single, atol=2e-3, rtol=2e-3)
        fixed.square().sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(model.blocks[0].qkv.weight.grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
