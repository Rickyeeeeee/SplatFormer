#!/usr/bin/env python3
"""Generate samples and compare Morton-rank-aligned Gaussian attributes.

Example:
  python evaluate-noise-to-gs.py --run-dir /path/to/run --output-dir /path/to/evaluation --device cuda:0
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import gin
import torch
from tqdm import tqdm

# Register all configurables used by operative training configurations.
from dataset import gs_io
from dataset.GS_SR import SplatFactoSRDataset
from models.gaussian_dit_predictor import GaussianDiTPredictor
from sr import noise_to_gs
from utils import gs_utils
from utils.generation_evaluation import distance_summary, pairwise_attribute_mse
from utils.gs_normalization import GaussianStandardizer, STATISTIC_KEYS
from utils.noise_to_gs_training import evenly_spaced_camera_indices, prepare_fixed_count_target


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def stack_scenes(scenes):
    return {key: torch.stack([scene[key].cpu() for scene in scenes]) for key in STATISTIC_KEYS}


def scene_cameras(dataset, entry, device):
    raw, _ = gs_io.load_gsplat(entry['resolution_paths'][dataset.tgt_resolution]['gsplat_dir'])
    selected = dataset.processor.selection_mask(raw)
    _, scaler = dataset.processor.normalize({key: value[selected] for key, value in raw.items()})
    camera_data = dataset.load_camera_meta(entry, dataset.tgt_resolution, scaler)
    indices = evenly_spaced_camera_indices(len(camera_data['imgs_name']), 8)
    cameras = dict(camera_data['meta'])
    cameras['camera_to_worlds'] = cameras['camera_to_worlds'][indices]
    cameras['background_color'] = dataset.build_background()
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in cameras.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample-count', type=int, default=1000)
    parser.add_argument('--start-seed', type=int, default=1000)
    parser.add_argument('--chunk-size', type=int, default=64)
    parser.add_argument('--render-count', type=int, default=20)
    args = parser.parse_args()
    if args.sample_count < 1 or args.start_seed < 0 or args.chunk_size < 1 or args.render_count < 0:
        parser.error('sample-count and chunk-size must be positive; start-seed and render-count must be nonnegative')
    run = args.run_dir.resolve()
    checkpoint = (args.checkpoint or run / 'checkpoints/model_ema_last.pth').resolve()
    config_path, manifest_path = run / 'config.gin', run / 'training_scenes.json'
    # Ignore unrelated training-only bindings in the saved operative configuration.
    gin.parse_config_file(str(config_path), skip_unknown=True)
    flow = noise_to_gs.flow_matching()
    model = GaussianDiTPredictor()
    if model.coordinate_mode != 'morton_rank':
        raise ValueError('This evaluator requires Morton-rank target ordering')
    noise_to_gs.validate_coupling(model, flow['coupling'])
    standardizer = GaussianStandardizer(flow['gs_statistics_path'], flow['normalization_variance_floor'],
                                        sh_degree=0 if model.sh_degree == 0 else None,
                                        representation=flow.get('representation', 'raw'))
    recorded_stats = json.loads((run / 'normalization_statistics.json').read_text())
    if standardizer.report() != recorded_stats:
        raise ValueError('Current normalization statistics differ from the saved training statistics')
    names = json.loads(manifest_path.read_text())['eligible']
    if not names or len(set(names)) != len(names):
        raise ValueError('Training manifest must contain unique scene IDs')
    dataset = SplatFactoSRDataset.from_gin_scope('train_dataset', load_src_gs=False, load_tgt_gs=True,
                                                  load_src_images=False, load_tgt_images=False,
                                                  max_gs_num=model.max_gaussians)
    entries = {entry['scene_name']: entry for entry in dataset.folders}
    missing = [name for name in names if name not in entries]
    if missing:
        raise ValueError(f'Training manifest scenes absent from dataset: {missing}')
    dataset.folders = [entries[name] for name in names]
    if dataset.src_resolution != dataset.tgt_resolution:
        raise ValueError('Expected equal source and target resolutions')
    for entry in dataset.folders:
        gs_io.latest_gsplat_checkpoint(entry['resolution_paths'][dataset.tgt_resolution]['gsplat_dir'])
    device = torch.device(args.device)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.to(device).eval()
    identity = {'version': 1, 'run_dir': str(run), 'checkpoint': str(checkpoint), 'checkpoint_sha256': file_hash(checkpoint),
                'config_sha256': file_hash(config_path), 'manifest_sha256': file_hash(manifest_path),
                'statistics_sha256': file_hash(Path(flow['gs_statistics_path'])), 'sample_count': args.sample_count,
                'start_seed': args.start_seed, 'flow': flow, 'scene_ids': names}
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    metadata = out / 'settings.json'
    if metadata.exists() and json.loads(metadata.read_text()) != identity:
        raise ValueError('Output directory settings differ; choose another output directory')
    if not metadata.exists():
        if any(out.iterdir()):
            raise ValueError('Output directory is not empty and has no settings.json')
        write_json(metadata, identity)
    sample_dir = out / 'samples'
    sample_dir.mkdir(exist_ok=True)
    samples, valid_seeds, invalid = [], [], []
    for seed in tqdm(range(args.start_seed, args.start_seed + args.sample_count), desc='Generating'):
        path = sample_dir / f'{seed:08d}.pt'
        if path.exists():
            sample = torch.load(path, map_location='cpu', weights_only=True)
        else:
            sample = noise_to_gs.sample_flow_model(model, model.max_gaussians, 0, flow['flow_steps'], standardizer,
                                                    noise_seed=seed, t_eps=flow['flow_t_eps'], coupling=flow['coupling'],
                                                    model_output_type=flow['model_output_type'])
            sample = {key: value.detach().cpu() for key, value in sample.items()}
            temporary = path.with_suffix('.tmp')
            torch.save(sample, temporary)
            temporary.replace(path)
        finite = all(torch.isfinite(value).all().item() for value in sample.values())
        if not finite:
            invalid.append(seed)
            continue
        ply = path.with_suffix('.ply')
        if not ply.exists():
            temporary_ply = ply.with_suffix('.tmp.ply')
            gs_utils.export_ply_forviewer(sample, temporary_ply, sh_degree_zero=model.sh_degree == 0)
            temporary_ply.replace(ply)
        samples.append(standardizer.encode(sample))
        valid_seeds.append(seed)
    if not samples:
        write_json(out / 'report.json', {'requested_samples': args.sample_count, 'valid_samples': 0, 'invalid_seeds': invalid})
        return
    targets = []
    for index in tqdm(range(len(names)), desc='Loading training scenes'):
        scene = dataset.load_scene(index, sample_views=True)['data'][dataset.tgt_resolution]['gs_params']
        if model.sh_degree == 0:
            scene['features_rest'] = scene['features_rest'][:, :0, :]
        target = prepare_fixed_count_target(scene, model.max_gaussians, model.coordinate_mode)
        targets.append(standardizer.encode(target))
    generated, training = stack_scenes(samples), stack_scenes(targets)
    weights = flow['feature_loss_weights']
    gt, gt_parts = pairwise_attribute_mse(generated, training, weights, args.chunk_size, device)
    gg, gg_parts = pairwise_attribute_mse(generated, generated, weights, args.chunk_size, device)
    tt, _ = pairwise_attribute_mse(training, training, weights, args.chunk_size, device)
    gg.fill_diagonal_(float('inf'))
    tt.fill_diagonal_(float('inf'))
    train_dist, train_idx = gt.min(dim=1)
    gen_dist, gen_idx = gg.min(dim=1)
    counts = Counter(names[i] for i in train_idx.tolist())
    records = []
    for i, seed in enumerate(valid_seeds):
        j, k = train_idx[i].item(), gen_idx[i].item()
        records.append({'seed': seed, 'nearest_train_scene': names[j], 'train_distance': train_dist[i].item(),
                        'train_attribute_mse': {key: matrix[i, j].item() for key, matrix in gt_parts.items()},
                        'nearest_generated_seed': valid_seeds[k] if torch.isfinite(gen_dist[i]) else None,
                        'generated_distance': gen_dist[i].item() if torch.isfinite(gen_dist[i]) else None,
                        'generated_attribute_mse': {key: matrix[i, k].item() for key, matrix in gg_parts.items()} if torch.isfinite(gen_dist[i]) else None})
    report = {'requested_samples': args.sample_count, 'valid_samples': len(samples), 'invalid_seeds': invalid,
              'training_scene_count': len(names), 'nearest_training_counts': dict(sorted(counts.items())),
              'distinct_nearest_training_scenes': len(counts), 'samples': records,
              'distance_summaries': {'generated_to_training': distance_summary(gt), 'generated_to_generated': distance_summary(gg),
                                     'training_to_training': distance_summary(tt), 'nearest_training': distance_summary(train_dist),
                                     'nearest_generated': distance_summary(gen_dist), 'nearest_training_loo': distance_summary(tt.min(dim=1).values)},
              'interpretation': 'Rank-aligned standardized training loss; padding, invisible splats and quaternion sign can affect distances. Similarity does not establish memorization.'}
    write_json(out / 'report.json', report)
    torch.save({'generated_to_training': gt, 'generated_to_generated': gg, 'training_to_training': tt,
                'valid_seeds': valid_seeds, 'training_scene_ids': names}, out / 'distances.pt')
    # Render the closest matches with common cameras in the shared normalized frame.
    if args.render_count:
        cameras = scene_cameras(dataset, dataset.folders[0], device)
        review = out / 'closest_matches'
        review.mkdir(exist_ok=True)
        for rank, index in enumerate(torch.argsort(train_dist)[:args.render_count].tolist()):
            record = records[index]
            sample = torch.load(sample_dir / f'{record["seed"]:08d}.pt', map_location=device, weights_only=True)
            target = standardizer.decode({key: value[train_idx[index]].to(device) for key, value in training.items()})
            views = []
            for splats in (sample, target):
                imgs, _ = gs_utils.rasterize_gaussians_to_multiimgs(splats, cameras, batched=True, sh_degree_zero=model.sh_degree == 0)
                views.append([((img.clamp(0, 1) * 255).round().byte().cpu().numpy())[:, :, ::-1] for img in imgs])
            import numpy as np
            grid = np.concatenate([np.concatenate(row, axis=1) for row in views], axis=0)
            cv2.imwrite(str(review / f'{rank:03d}_seed_{record["seed"]}.png'), grid)
            write_json(review / f'{rank:03d}_seed_{record["seed"]}.json', record)


if __name__ == '__main__':
    main()
