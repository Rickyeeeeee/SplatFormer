import math
import os
from pathlib import Path
import subprocess
import unittest

import torch

from models.gaussian_dit import GaussianDiT, apply_patch_rope, flash_attn


class PatchRoPETests(unittest.TestCase):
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
