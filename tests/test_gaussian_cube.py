import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from dataset.gs_processing import GaussianProcessor
from sr import noise_to_gs
from utils.gaussian_cube import GridStandardizer, activate, decode_grid, grid_target, morton_grid
from utils.gs_normalization import STATISTIC_KEYS
from utils.noise_to_gs_training import prepare_fixed_count_target


class GaussianCubeTests(unittest.TestCase):
    def test_round_trip_preserves_order_and_activations(self):
        gs = {'means': torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.9, 0.4], [0.2, 0.2, 0.3]]),
              'scales': torch.zeros(3, 3), 'opacities': torch.zeros(3, 1),
              'quats': torch.tensor([[2., 0., 0., 0.]]).repeat(3, 1),
              'features_dc': torch.rand(3, 3), 'features_rest': torch.empty(3, 0, 3)}
        ordered = prepare_fixed_count_target(gs, 8, 'morton_rank')
        target = grid_target(gs, 8)
        torch.testing.assert_close(target['means'] + morton_grid(8), ordered['means'])
        actual = decode_grid(target)
        torch.testing.assert_close(actual['means'], ordered['means'])
        torch.testing.assert_close(actual['scales'], ordered['scales'])
        torch.testing.assert_close(actual['opacities'].sigmoid(), ordered['opacities'].sigmoid().clamp(1e-6, 1 - 1e-6))
        torch.testing.assert_close(actual['quats'], torch.nn.functional.normalize(ordered['quats'], dim=-1))

    def test_out_of_range_values_and_invalid_grid(self):
        gs = {'means': torch.zeros(8, 3), 'scales': torch.zeros(8, 3), 'opacities': torch.ones(8, 1) * 2,
              'quats': torch.zeros(8, 4)}
        actual = decode_grid(gs)
        self.assertTrue(all(torch.isfinite(x).all() for x in actual.values()))
        self.assertTrue(torch.equal(actual['quats'][:, 0], torch.ones(8)))
        with self.assertRaises(ValueError):
            morton_grid(10)
        with self.assertRaises(ValueError):
            activate(gs)

    def test_grid_statistics_modes_and_sampling(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            base = dataset_root / 'shapenet/128'
            targets, ordered = [], []
            scene_ids = ['a', 'b', 'c']
            for index, scene_id in enumerate(scene_ids):
                count = 4 + index
                raw = {'means': torch.rand(count, 3, generator=torch.Generator().manual_seed(index)),
                       'scales': torch.full((count, 3), -3.0), 'opacities': torch.zeros(count, 1),
                       'quats': torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1),
                       'features_dc': torch.arange(count * 3).float().reshape(count, 3) + index,
                       'features_rest': torch.empty(count, 0, 3)}
                checkpoint = base / 'gsplat' / scene_id / 'ckpts/ckpt_1_rank0.pt'
                checkpoint.parent.mkdir(parents=True)
                torch.save({'splats': {stored: raw[key] for key, stored in STATISTIC_KEYS.items()}}, checkpoint)
                normalized, _ = GaussianProcessor(0, 8).process_native(raw)
                targets.append(grid_target(normalized, 8))
                ordered.append(prepare_fixed_count_target(normalized, 8))
            (base / 'train_scenes.csv').write_text('scene_id\n' + '\n'.join(scene_ids) + '\n')

            for mode, filename in [('global', 'grid_statistics.json'), ('per_slot', 'grid_statistics_per_slot.json')]:
                with self.subTest(mode=mode):
                    subprocess.run([sys.executable, str(root / 'DataGenerator/preprocess_shapenet.py'),
                                    '--gs-dataset-root', directory, '--grid-statistics-only', '--grid-gs-count', '8',
                                    '--grid-remove-outlier-ndevs', '0', '--grid-statistics-mode', mode], check=True, cwd=root)
                    path = base / filename
                    report = json.loads(path.read_text())
                    self.assertEqual(report['grid_config']['statistics_mode'], mode)
                    self.assertEqual(report['grid_config']['scene_ids'], scene_ids)
                    self.assertEqual(report['summary']['statistics_scenes'], 3)
                    standardizer = GridStandardizer(path, sh_degree=0, slot_count=8 if mode == 'per_slot' else None)
                    for key in STATISTIC_KEYS:
                        values = torch.stack([target[key] for target in targets]).double()
                        if mode == 'global':
                            values = values.flatten(0, 1)
                        variance, mean = torch.var_mean(values, dim=0, unbiased=False)
                        torch.testing.assert_close(standardizer.means[key], mean.float())
                        torch.testing.assert_close(standardizer.variances[key], variance.float())
                        self.assertTrue((standardizer.stds[key] >= 1e-4).all())
                    encoded = [standardizer.encode(scene) for scene in ordered]
                    for scene, value in zip(ordered, encoded):
                        decoded = standardizer.decode(value)
                        for key in scene:
                            expected = torch.logit(scene[key].sigmoid().clamp(1e-6, 1 - 1e-6)) if key == 'opacities' else scene[key]
                            torch.testing.assert_close(decoded[key], expected, atol=1e-5, rtol=1e-5)
                    noise = noise_to_gs.sample_noise(8, standardizer, 'cpu', torch.Generator().manual_seed(10))
                    for key in noise:
                        self.assertEqual(noise[key].shape, encoded[0][key].shape)
                    batch = {key: torch.stack([value[key] for value in encoded]) for key in STATISTIC_KEYS}
                    state, velocity = noise_to_gs.construct_batched_path(batch, torch.full((3,), 0.5), coupling='morton')
                    for key in state:
                        self.assertEqual(state[key].shape, batch[key].shape)
                        self.assertEqual(velocity[key].shape, batch[key].shape)
                    if mode == 'per_slot':
                        with self.assertRaises(ValueError):
                            noise_to_gs.sample_noise(7, standardizer, 'cpu')
                        with self.assertRaises(ValueError):
                            GridStandardizer(path, sh_degree=0, slot_count=7)
                        with self.assertRaises(ValueError):
                            GridStandardizer(path, sh_degree=0)
                        self.assertNotIn('normalized', report['scenes']['a'])
                    else:
                        with self.assertRaises(ValueError):
                            GridStandardizer(path, sh_degree=0, slot_count=8)


if __name__ == '__main__':
    unittest.main()
