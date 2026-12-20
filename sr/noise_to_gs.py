"""Gaussian flow matching with optional GT-coordinate conditioning."""

import math
import numbers

import gin
import torch

from utils.gs_normalization import STATISTIC_KEYS
from utils.spatial_coordinates import batched_morton_order, morton_order


@gin.configurable
def flow_matching(gs_statistics_path, flow_steps=10, flow_t_eps=1e-4, eval_noise_seed=0,
                  normalization_variance_floor=1e-8, coupling="random", feature_loss_weights=None,
                  model_output_type="v", prediction_type="v", representation="raw"):
    if flow_steps < 1 or not 0 < flow_t_eps < 0.5:
        raise ValueError("Expected positive flow_steps and 0 < flow_t_eps < 0.5")
    if coupling not in ("random", "morton"):
        raise ValueError("coupling must be 'random' or 'morton'")
    if model_output_type not in ("v", "x") or prediction_type not in ("v", "x"):
        raise ValueError("model_output_type and prediction_type must be 'v' or 'x'")
    if representation not in ("raw", "post_activation"):
        raise ValueError("representation must be 'raw' or 'post_activation'")
    weights = {} if feature_loss_weights is None else dict(feature_loss_weights)
    if set(weights) - set(STATISTIC_KEYS):
        raise ValueError(f"Unknown feature loss weights: {sorted(set(weights) - set(STATISTIC_KEYS))}")
    if any(isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value < 0
           for value in weights.values()):
        raise ValueError("Feature loss weights must be finite nonnegative numbers")
    return {"gs_statistics_path": gs_statistics_path, "flow_steps": flow_steps,
            "flow_t_eps": flow_t_eps, "eval_noise_seed": eval_noise_seed,
            "normalization_variance_floor": normalization_variance_floor, "coupling": coupling,
            "feature_loss_weights": weights, "model_output_type": model_output_type,
            "prediction_type": prediction_type, "representation": representation}


def validate_coupling(model, coupling):
    if coupling not in ("random", "morton"):
        raise ValueError("coupling must be 'random' or 'morton'")
    if coupling == "morton" and (model.backbone_type != "DIT" or model.coordinate_mode != "morton_rank"):
        raise ValueError("Morton coupling requires DiT with morton_rank coordinate mode")


def order_noise(noise, coupling="random"):
    if coupling == "morton":
        order = morton_order(noise["means"])
        return {key: value[order] for key, value in noise.items()}
    if coupling != "random":
        raise ValueError("coupling must be 'random' or 'morton'")
    return noise


def sample_noise(count, standardizer, device, generator=None):
    if count < 1:
        raise ValueError("Gaussian count must be positive")
    slot_count = getattr(standardizer, "slot_count", None)
    if slot_count is not None and count != slot_count:
        raise ValueError("Gaussian count must match the per-slot statistics")
    return {
        key: torch.randn((count,) + tuple(mean.shape) if slot_count is None else mean.shape,
                         device=device, dtype=torch.float32, generator=generator)
        for key, mean in standardizer.means.items()
    }


def construct_path(target, time, noise=None, coupling="random"):
    """Return the one-sided linear query and its exact standardized velocity."""
    if noise is None:
        noise = {key: torch.randn_like(target[key]) for key in STATISTIC_KEYS}
    noise = order_noise(noise, coupling)
    time = torch.as_tensor(time, device=target["means"].device, dtype=target["means"].dtype).reshape(())
    state = {key: (1 - time) * noise[key] + time * target[key] for key in STATISTIC_KEYS}
    velocity = {key: target[key] - noise[key] for key in STATISTIC_KEYS}
    return state, velocity


def construct_batched_path(target, time, noise=None, coupling="random"):
    """Construct independent fixed-count flow paths for a batch of scenes."""
    if noise is None:
        noise = {key: torch.randn_like(target[key]) for key in STATISTIC_KEYS}
    if coupling == "morton":
        order = batched_morton_order(noise["means"])
        noise = {key: value.gather(1, order.reshape(order.shape + (1,) * (value.ndim - 2)).expand_as(value))
                 for key, value in noise.items()}
    elif coupling != "random":
        raise ValueError("coupling must be 'random' or 'morton'")
    time = torch.as_tensor(time, device=target["means"].device, dtype=target["means"].dtype).reshape(-1)
    state = {key: (1 - time.reshape((-1,) + (1,) * (value.ndim - 1))) * noise[key]
                  + time.reshape((-1,) + (1,) * (value.ndim - 1)) * value for key, value in target.items()}
    velocity = {key: target[key] - noise[key] for key in STATISTIC_KEYS}
    return state, velocity


def convert_batched_prediction(output, state, time, model_output_type, prediction_type, min_denominator=None):
    """Convert a fixed-count batch while broadcasting one time per scene."""
    if model_output_type not in ("v", "x") or prediction_type not in ("v", "x"):
        raise ValueError("model_output_type and prediction_type must be 'v' or 'x'")
    if model_output_type == prediction_type:
        return output
    time = torch.as_tensor(time, device=state["means"].device).reshape(-1)
    factor = 1 - time
    if model_output_type == "x" and min_denominator is not None:
        factor = factor.clamp_min(min_denominator)
    if model_output_type == "v":
        return {key: state[key] + factor.reshape((-1,) + (1,) * (value.ndim - 1)) * value for key, value in output.items()}
    return {key: (value - state[key]) / factor.reshape((-1,) + (1,) * (value.ndim - 1)) for key, value in output.items()}


def predict_model_output(model, states, scene_indices, time, standardizer, reference_means=None):
    """Supply physical state coordinates to point backbones or fixed DiT references."""
    references = reference_means
    if model.backbone_type != "DIT":
        mean = standardizer.means["means"].to(states[0]["means"])
        std = standardizer.stds["means"].to(states[0]["means"])
        references = [state["means"].float() * std + mean for state in states]
    return model(batch_flow_gs=states, batch_scene_idx=scene_indices,
                 batch_reference_means=references, t=time)


def convert_prediction(output, state, time, model_output_type, prediction_type, min_denominator=None):
    """Convert standardized model outputs between endpoint and velocity."""
    if model_output_type not in ("v", "x") or prediction_type not in ("v", "x"):
        raise ValueError("model_output_type and prediction_type must be 'v' or 'x'")
    if model_output_type == prediction_type:
        return output
    if model_output_type == "v" and prediction_type == "x":
        return {key: state[key] + (1 - time) * output[key] for key in STATISTIC_KEYS}
    if model_output_type == "x" and prediction_type == "v":
        denominator = 1 - time
        if min_denominator is not None:
            denominator = torch.as_tensor(denominator).clamp_min(min_denominator)
        return {key: (output[key] - state[key]) / denominator for key in STATISTIC_KEYS}


def rollout(model, noise, scene_idx, steps, standardizer, t_eps=1e-4, reference_means=None, on_state=None,
            model_output_type="v"):
    if steps < 1 or not 0 < t_eps < 0.5:
        raise ValueError("Expected positive flow steps and 0 < t_eps < 0.5")
    state = noise
    references = [reference_means] if reference_means is not None else None
    if on_state is not None:
        on_state(0, state)
    for step in range(steps):
        time = state["means"].new_tensor([min(max(step / steps, t_eps), 1 - t_eps)])
        output = predict_model_output(model, [state], [scene_idx], time, standardizer, references)[0]
        velocity = convert_prediction(output, state, time, model_output_type, "v")
        state = {key: state[key] + velocity[key] / steps for key in STATISTIC_KEYS}
        if on_state is not None:
            on_state(step + 1, state)
    return state


@torch.no_grad()
def sample_flow_model(model, count, scene_idx, steps, standardizer, noise_seed=0, t_eps=1e-4,
                      reference_means=None, coupling="random", model_output_type="v"):
    """Generate a scene from noise, optionally conditioned on fixed GT coordinates."""
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(int(noise_seed) + int(scene_idx))
    validate_coupling(model, coupling)
    noise = order_noise(sample_noise(count, standardizer, device, generator), coupling)
    was_training = model.training
    model.eval()
    try:
        endpoint = rollout(model, noise, scene_idx, steps, standardizer, t_eps, reference_means,
                           model_output_type=model_output_type)
    finally:
        model.train(was_training)
    return standardizer.decode(endpoint)
