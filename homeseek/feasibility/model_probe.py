"""NavDP / X-NavDP probe: parameters, inference memory and latency, one NavDP training step.

  python -m homeseek.feasibility.model_probe --model navdp|xnavdp --navdp-repo DIR --ckpt FILE

The model code comes from a NavDP clone made at run time (the NavDP code is CC BY-NC-SA and is
not copied into this repository). Inputs are dummy RGB-D tensors of the size the released agents
feed: 8 past RGB frames of 224x224, one 224x224 depth image and a point goal.
"""

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

from homeseek.feasibility import emit

IMAGE, MEMORY, PREDICT, HEADS, TOKEN = 224, 8, 24, 8, 384
GB = 1e9


def load_state_dict(path: Path):
    """A checkpoint's state dict; plain tensors first, full unpickling only if that fails."""
    import torch

    try:
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
        weights_only = True
    except Exception:  # noqa: BLE001 - older checkpoints may pickle other objects
        sd = torch.load(str(path), map_location="cpu", weights_only=False)
        weights_only = False
    for key in ("state_dict", "model", "model_state_dict", "policy"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    return sd, weights_only


def decoder_depth(sd, prefix: str = "decoder.layers.") -> int:
    idx = [int(m.group(1)) for k in sd for m in [re.match(re.escape(prefix) + r"(\d+)\.", k)]
           if m]
    return max(idx) + 1


def build(model: str, repo: Path, sd, device: str):
    if model == "navdp":
        sys.path.insert(0, str(repo / "baselines" / "navdp"))
        from policy_network import NavDP_Policy

        net = NavDP_Policy(IMAGE, MEMORY, PREDICT, decoder_depth(sd), HEADS, TOKEN, device=device)
    else:
        sys.path.insert(0, str(repo / "baselines" / "x-navdp" / "eval" / "src"))
        from policy_network_embodiment import NavDP_Policy_Embodiment

        net = NavDP_Policy_Embodiment(IMAGE, MEMORY, PREDICT, decoder_depth(sd), HEADS, TOKEN,
                                      device=device)
    res = net.load_state_dict(sd, strict=False)
    return net.to(device), res


def dummy_inputs(batch: int, seed: int = 0):
    import numpy as np

    rng = np.random.default_rng(seed)
    images = rng.random((batch, MEMORY, IMAGE, IMAGE, 3), dtype=np.float32)
    depths = rng.uniform(0.1, 5.0, (batch, IMAGE, IMAGE, 1)).astype(np.float32)
    goals = np.tile(np.array([[3.0, 1.0, 0.0]], dtype=np.float32), (batch, 1))
    return images, depths, goals


def infer_fn(model: str, net):
    import numpy as np
    import torch

    images, depths, goals = dummy_inputs(1)
    if model == "navdp":
        # NavDP_Agent.step_pointgoal: 16 samples, 10 DDPM steps, critic ranking
        return lambda: net.predict_pointgoal_action(goals, images, depths, sample_num=16)
    # X-NavDP NavDP_Agent.step_pointgoal_with_guidance without robot state: 8 samples
    gf = np.array([[0.5] * 6 + [0.05] * 2], dtype=np.float32)

    def run():
        return net.predict_pointgoal_action_with_guidance(
            goals, images, depths, sample_num=8, valid_segment_len=np.zeros(1, dtype=np.int32),
            prev_action=torch.zeros((1, PREDICT, 3)), start_index=0, end_index=PREDICT - 1,
            guidance_factor=gf, guidance_step=5, prefix_attention_schedule="exp", embodiment=0)
    return run


def _cuda(fn: str, *args):
    """Call torch.cuda.<fn> when CUDA is in use; CPU check runs skip it."""
    import torch

    if torch.cuda.is_available():
        return getattr(torch.cuda, fn)(*args)
    return 0


def measure_inference(model: str, net, runs: int) -> dict[str, float]:

    net.eval()
    fn = infer_fn(model, net)
    for _ in range(5):
        fn()
    _cuda("synchronize")
    _cuda("reset_peak_memory_stats")
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        _cuda("synchronize")
        times.append(time.perf_counter() - t0)
    times.sort()
    return {"gpu_mem_infer_gb": round(_cuda("max_memory_allocated") / GB, 3),
            "infer_ms": round(1000 * sum(times) / len(times), 1),
            "infer_ms_p95": round(1000 * times[int(0.95 * (len(times) - 1))], 1)}


def navdp_train_step(net, batch: int) -> dict[str, Any]:
    """One AdamW step on a NavDP diffusion + critic loss at the given batch size.

    The RGB encoder stays frozen (NavDP's backbone runs it under no_grad and in eval mode); the
    depth encoder, the memory transformer and the decoder train. The memory is the cost of one
    supervised diffusion + critic step; RL post-training (extra critics, Q-heads, rollouts) will
    need more.
    """
    import torch
    import torch.nn.functional as F

    dev = net.device
    enc = net.rgbd_encoder
    net.train()
    enc.rgb_model.eval()
    for p in enc.rgb_model.parameters():
        p.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    images, depths, goals = dummy_inputs(batch, seed=1)
    _cuda("synchronize")
    _cuda("empty_cache")
    _cuda("reset_peak_memory_stats")
    t0 = time.perf_counter()

    img = torch.as_tensor(images, device=dev).permute(0, 1, 4, 2, 3)
    b, t = img.shape[:2]
    img = img.reshape(-1, 3, IMAGE, IMAGE)
    mean = enc.preprocess_mean.reshape(1, 3, 1, 1).to(dev)
    std = enc.preprocess_std.reshape(1, 3, 1, 1).to(dev)
    with torch.no_grad():
        image_token = enc.rgb_model.get_intermediate_layers((img - mean) / std)[0]
        image_token = image_token.reshape(b, t * 256, -1)
    dep = torch.as_tensor(depths, device=dev).permute(0, 3, 1, 2).repeat(1, 3, 1, 1)
    depth_token = enc.depth_model.get_intermediate_layers(dep)[0]
    tokens = torch.cat((image_token, depth_token), dim=1)
    tokens = tokens + enc.former_pe(tokens)
    query = enc.former_query(torch.zeros((b, MEMORY * 16, 384), device=dev))
    rgbd = enc.project_layer(enc.former_net(query, tokens))

    goal = net.point_encoder(torch.as_tensor(goals, device=dev)).unsqueeze(1)
    actions = torch.randn((b, PREDICT, 3), device=dev) * 0.1
    noise = torch.randn_like(actions)
    k = torch.randint(0, net.noise_scheduler.config.num_train_timesteps, (1,), device=dev)
    noisy = net.noise_scheduler.add_noise(actions, noise, k.expand(b))
    loss = F.mse_loss(net.predict_noise(noisy, k, goal, rgbd), noise)
    critic = net.predict_critic(torch.cumsum(actions / 4.0, dim=1), rgbd)
    loss = loss + F.mse_loss(critic, torch.zeros_like(critic))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    _cuda("synchronize")
    return {"train_step_mem_gb": round(_cuda("max_memory_allocated") / GB, 3),
            "train_step_s": round(time.perf_counter() - t0, 3),
            "train_batch": batch,
            "trainable_params_m": round(sum(p.numel() for p in params) / 1e6, 2)}


def probe(model: str, repo: Path, ckpt: Path, source: str, runs: int,
          train_batch: int, device: str = "cuda:0") -> dict[str, Any]:
    import torch

    sd, weights_only = load_state_dict(ckpt)
    net, res = build(model, repo, sd, device)
    out = {"ckpt_source": source,
           "ckpt_mb": round(ckpt.stat().st_size / 1e6, 1),
           "ckpt_weights_only_load": weights_only,
           "decoder_layers": decoder_depth(sd),
           "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
           "missing_keys": len(res.missing_keys),
           "unexpected_keys": len(res.unexpected_keys),
           "missing_keys_sample": sorted(res.missing_keys)[:5],
           "unexpected_keys_sample": sorted(res.unexpected_keys)[:5],
           "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    out.update(measure_inference(model, net, runs))
    if model == "navdp":
        out.update(navdp_train_step(net, train_batch))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["navdp", "xnavdp"], required=True)
    ap.add_argument("--navdp-repo", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--source", required=True, help="where the checkpoint came from")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0", help="cpu only for code checks off Kaggle")
    a = ap.parse_args()
    emit({a.model: probe(a.model, a.navdp_repo, a.ckpt, a.source, a.runs, a.train_batch,
                                 a.device)})


if __name__ == "__main__":
    main()
