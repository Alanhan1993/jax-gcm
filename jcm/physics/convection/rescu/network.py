"""JAX forward pass for the ResCu 1-D residual CNNs (super + cloud nets).

Faithful port of the PyTorch ``ResNetSuper`` architecture in
``ml_files/ResCu_project/nn_module.py``: an initial Conv1d over the
vertical (level) axis, ``n_blocks`` pre-activation residual blocks
(BN -> ReLU -> Conv, twice, plus identity shortcut), a final ReLU and an
output Conv1d. BatchNorm runs in inference mode from the checkpoint's
running statistics (PyTorch eps = 1e-5), which is exactly what the
deployed FTorch model does — there is no training-mode path here.

Weights are the PyTorch ``state_dict`` exported verbatim to ``.npz`` by
``jcm_rescu/rescu_port/export_weights.py`` (keys like
``res_blocks.3.bn1.running_mean``; the tensor layouts are PyTorch's:
Conv1d weight ``(out_ch, in_ch, kernel)``). Parity vs the PyTorch
forward is checked to float32 tolerance by
``rescu_port/parity_check.py`` and the co-located unit test.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_BN_EPS = 1e-5  # PyTorch BatchNorm1d default


def load_npz_params(path: str) -> dict[str, jnp.ndarray]:
    """Load an exported PyTorch state_dict ``.npz`` as a dict of jnp arrays."""
    with np.load(path) as data:
        return {k: jnp.asarray(data[k]) for k in data.files}


def n_res_blocks(params: dict) -> int:
    """Count the residual blocks present in a loaded state dict."""
    blocks = {k.split(".")[1] for k in params if k.startswith("res_blocks.")}
    return len(blocks)


def _conv1d(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """PyTorch-layout Conv1d, stride 1, 'same' padding for odd kernels.

    x: (batch, in_ch, length); w: (out_ch, in_ch, kernel); b: (out_ch,).
    """
    pad = (w.shape[-1] - 1) // 2
    y = jax.lax.conv_general_dilated(
        x, w, window_strides=(1,), padding=((pad, pad),),
        dimension_numbers=("NCH", "OIH", "NCH"),
    )
    return y + b[None, :, None]


def _batch_norm(x: jnp.ndarray, params: dict, prefix: str) -> jnp.ndarray:
    """Inference-mode BatchNorm1d over the channel axis of (N, C, L)."""
    mean = params[f"{prefix}.running_mean"][None, :, None]
    var = params[f"{prefix}.running_var"][None, :, None]
    gamma = params[f"{prefix}.weight"][None, :, None]
    beta = params[f"{prefix}.bias"][None, :, None]
    return (x - mean) * jax.lax.rsqrt(var + _BN_EPS) * gamma + beta


def _res_block(params: dict, p: str, out: jnp.ndarray) -> jnp.ndarray:
    """One PyTorch ResidualBlock (bn1-relu-conv1-bn2-relu-conv2 + skip) with keys ``p``.*."""
    h = _batch_norm(out, params, f"{p}.bn1")
    h = jax.nn.relu(h)
    h = _conv1d(h, params[f"{p}.conv1.weight"], params[f"{p}.conv1.bias"])
    h = _batch_norm(h, params, f"{p}.bn2")
    h = jax.nn.relu(h)
    h = _conv1d(h, params[f"{p}.conv2.weight"], params[f"{p}.conv2.bias"])
    return out + h


def resnet1d_apply(params: dict, x: jnp.ndarray, n_blocks: int) -> jnp.ndarray:
    """Forward pass. x: (batch, in_ch, length) -> (batch, out_ch, length)."""
    out = _conv1d(x, params["conv1.weight"], params["conv1.bias"])
    for i in range(n_blocks):
        out = _res_block(params, f"res_blocks.{i}", out)
    out = jax.nn.relu(out)
    return _conv1d(out, params["conv2.weight"], params["conv2.bias"])


def resnet1d_apply_qcqi_branch(params: dict, branch: dict, x: jnp.ndarray, n_blocks: int) -> jnp.ndarray:
    """ResCu with the HyCAM 'cloud retrain' Qc/Qi branch (model_cloudhead.CloudFromResCu, qcqi_rows + qcqi_block,
    2026-10-15): the trunk (conv1 + blocks 0..n-2) is shared; the published last block + conv2 rows 0-1 give dq, dT
    exactly as ``resnet1d_apply``; a COPY of the last block (``branch['head_qcqi_block.*']``, fed by the block n-2
    output) + its own conv2 rows (``head_qcqi_w``/``head_qcqi_b``) give Qc, Qi.  x: (batch, 32, length) -> (batch, 4, length).
    """
    a = _conv1d(x, params["conv1.weight"], params["conv1.bias"])
    for i in range(n_blocks - 1):
        a = _res_block(params, f"res_blocks.{i}", a)
    f = jax.nn.relu(_res_block(params, f"res_blocks.{n_blocks - 1}", a))
    y_dqdt = _conv1d(f, params["conv2.weight"][:2], params["conv2.bias"][:2])
    fq = jax.nn.relu(_res_block(branch, "head_qcqi_block", a))
    y_qcqi = _conv1d(fq, branch["head_qcqi_w"], branch["head_qcqi_b"])
    return jnp.concatenate([y_dqdt, y_qcqi], axis=1)


def normalize(x: jnp.ndarray, vmax: jnp.ndarray, vmin: jnp.ndarray) -> jnp.ndarray:
    """Training-pipeline min/max scaling to [-1, 1] (util.fitmaxminol).

    ``x`` has channels on axis -2 of (..., C, L); vmax/vmin are (C,).
    """
    vmax = vmax[..., :, None]
    vmin = vmin[..., :, None]
    return (x - vmin) / (vmax - vmin) * 2.0 - 1.0


def denormalize(y: jnp.ndarray, vmax: jnp.ndarray, vmin: jnp.ndarray) -> jnp.ndarray:
    """Inverse of :func:`normalize` (util.reverse_maxmin1)."""
    vmax = vmax[..., :, None]
    vmin = vmin[..., :, None]
    return (y + 1.0) * (vmax - vmin) / 2.0 + vmin
