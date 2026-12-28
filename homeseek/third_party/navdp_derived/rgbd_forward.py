# Adapted from InternRobotics/NavDP, commit bff5eb8857f50e082243fb455d312409daabc3aa,
# baselines/navdp/policy_backbone.py (NavDP_RGBD_Backbone.forward).
# Licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/); see NOTICE for
# the changes. Not under the repository's MIT licence.
"""NavDP's RGB-D memory encoder with gradients for the depth encoder and the memory transformer."""


def rgbd_tokens_trainable(enc, images, depths):
    """Memory tokens of NavDP's RGB-D backbone `enc` (NavDP_Policy.rgbd_encoder).

    images: (B, T, H, W, 3) float RGB in [0, 1]; depths: (B, H, W, 1) metres. The RGB model runs
    without gradients; everything after it keeps them.
    """
    import torch

    dev = enc.device
    size = enc.image_size
    img = torch.as_tensor(images, dtype=torch.float32, device=dev).permute(0, 1, 4, 2, 3)
    b, t = img.shape[:2]
    img = img.reshape(-1, 3, size, size)
    mean = enc.preprocess_mean.reshape(1, 3, 1, 1).to(dev)
    std = enc.preprocess_std.reshape(1, 3, 1, 1).to(dev)
    with torch.no_grad():
        image_token = enc.rgb_model.get_intermediate_layers((img - mean) / std)[0]
        image_token = image_token.reshape(b, t * 256, -1)
    dep = torch.as_tensor(depths, dtype=torch.float32, device=dev).permute(0, 3, 1, 2)
    dep = dep.reshape(-1, 1, size, size).repeat(1, 3, 1, 1)
    depth_token = enc.depth_model.get_intermediate_layers(dep)[0]
    tokens = torch.cat((image_token, depth_token), dim=1)
    tokens = tokens + enc.former_pe(tokens)
    query = enc.former_query(torch.zeros((b, enc.memory_size * 16, 384), device=dev))
    return enc.project_layer(enc.former_net(query, tokens))
