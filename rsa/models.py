"""Small CNNs, the dense baseline, device choice, input conversion and the two CNN seams.

Channel order: every image in this project is OpenCV BGR uint8 (H, W, 3). We never convert
to RGB. The networks are trained from scratch on BGR, the normalization mean/std are
computed per BGR channel on the training set, and inference uses the same order, so the
order is consistent end to end. (Only a pretrained ImageNet model would need RGB.)
"""
import os

# Must be set before any MPS op runs: ops without an MPS kernel then fall back to the CPU
# instead of raising. setdefault keeps a value the user exported on purpose.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import torch
from torch import nn

CLASSES = ['background', 'car', 'bus', 'motorcycle']
LANE_CLASSES = ['no_lane', 'lane']


def conv_block(cin, cout):
    """Conv3x3 -> BatchNorm -> ReLU -> MaxPool2.

    (B, cin, H, W) float32 -> (B, cout, H/2, W/2) float32.
    padding=1 keeps H, W through the conv so only the pool halves them.
    bias=False because BatchNorm's own shift makes a conv bias redundant.
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class LaneCNN(nn.Module):
    """Lane patch classifier. (B, 3, 32, 32) float32 -> (B, 1) logit of P(lane).

    32x32 -> 16 -> 8 -> 4 after three blocks; global average pooling then removes the
    remaining spatial grid, which keeps the head tiny (129 params) and the model ~0.1M.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x))


class ObjectCNN(nn.Module):
    """Object crop classifier. (B, 3, 64, 64) float32 -> (B, num_classes) logits.

    64 -> 32 -> 16 -> 8 -> 4 after four blocks. Dropout 0.3 before the classifier
    regularizes the only fully connected layer; the conv layers are regularized by BN.
    """

    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class DenseMLP(nn.Module):
    """Dense baseline for E2. (B, 3, 64, 64) float32 -> (B, num_classes) logits.

    Flattening throws away the spatial structure that convolutions exploit; that is the
    point of the E2 comparison. The first layer alone holds 12288*512 weights (~6.3M), so
    the MLP has ~16x more parameters than ObjectCNN. Dropout (default 0.3, same rate as
    ObjectCNN) after each hidden layer so E2 does not reduce to "regularized vs not".
    """

    def __init__(self, num_classes=4, in_dim=64 * 64 * 3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(name, num_classes):
    """'lane_cnn' | 'object_cnn' | 'dense' -> nn.Module (untrained). lane_cnn ignores
    num_classes because it always has one logit (binary task with BCEWithLogitsLoss)."""
    if name == 'lane_cnn':
        return LaneCNN()
    if name == 'object_cnn':
        return ObjectCNN(num_classes)
    if name == 'dense':
        return DenseMLP(num_classes)
    raise ValueError(f'unknown model name {name!r}')


def count_params(model):
    """Number of trainable parameters (int)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(pref='auto'):
    """The only place that picks a device. pref: 'auto' | 'mps' | 'cuda' | 'cpu' or a
    torch.device. 'auto' prefers mps > cuda > cpu so the same code runs on the M3, a CUDA
    box or a plain CPU without edits."""
    if isinstance(pref, torch.device):
        return pref
    if pref is None or pref == 'auto':
        if torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
    return torch.device(pref)


def channel_stats(x_uint8, chunk=4096):
    """Per-channel mean and std of a uint8 (N, H, W, 3) BGR array, values in [0, 1] scale.

    Returns {'mean': [b, g, r], 'std': [b, g, r]} as python floats (JSON/YAML friendly).
    Chunked float64 sums so a 20k x 64x64x3 set never needs a 1 GB float copy.
    Called on the TRAINING split only; val/test/inference reuse these numbers, otherwise
    statistics of held-out data would leak into the model.
    """
    s = np.zeros(3, np.float64)
    s2 = np.zeros(3, np.float64)
    n = 0
    for i in range(0, len(x_uint8), chunk):
        c = x_uint8[i:i + chunk].reshape(-1, 3).astype(np.float64) / 255.0
        s += c.sum(0)
        s2 += (c * c).sum(0)
        n += len(c)
    mean = s / max(n, 1)
    std = np.sqrt(np.maximum(s2 / max(n, 1) - mean ** 2, 1e-12))
    return {'mean': mean.tolist(), 'std': np.maximum(std, 1e-3).tolist()}


def normalize_batch(x01, normalize):
    """(B, 3, H, W) float32 in [0, 1] -> (x - mean) / std per channel. normalize=None is a
    no-op (keeps [0, 1]). Separate from to_input so training can augment in [0, 1] first
    (the affine fill value 0 then means black, as with torchvision's default fill)."""
    if normalize is None:
        return x01
    mean = torch.tensor(normalize['mean'], dtype=torch.float32, device=x01.device).view(1, 3, 1, 1)
    std = torch.tensor(normalize['std'], dtype=torch.float32, device=x01.device).view(1, 3, 1, 1)
    return (x01 - mean) / std


def to_unit_float(x_uint8_nhwc, device):
    """uint8 (N, H, W, 3) BGR (numpy or tensor) -> float32 (N, 3, H, W) in [0, 1] on device.
    The uint8 array is moved first (4x fewer bytes over the bus), then cast on the device."""
    t = torch.as_tensor(x_uint8_nhwc).to(device)
    # permute only changes strides; .contiguous() makes a real NCHW buffer. Without it the
    # MPS convolutions take a slow path (measured ~2x slower epochs on the M3).
    return t.permute(0, 3, 1, 2).contiguous().float().div_(255.0)


def to_input(x_uint8_nhwc, device, normalize=None):
    """uint8 (N, H, W, 3) BGR -> float32 (N, 3, H, W) model input on device.

    Divides by 255, then applies the per-channel training-set mean/std in `normalize`
    ({'mean': [3], 'std': [3]}, stored in every checkpoint). Training and inference both go
    through this function so they cannot drift apart. Channel order stays BGR.
    """
    return normalize_batch(to_unit_float(x_uint8_nhwc, device), normalize)


def save_checkpoint(path, model, model_name, num_classes, normalize, classes):
    """Write the contract checkpoint dict. Weights are moved to CPU so a file trained on MPS
    loads on any machine."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({'state_dict': state, 'model_name': model_name, 'num_classes': num_classes,
                'normalize': normalize, 'classes': list(classes)}, path)


def load_checkpoint(weights_path, device=None):
    """Checkpoint path -> (model in eval mode on device, checkpoint dict).
    The normalization stats are attached as model.normalize so predict() finds them."""
    device = get_device(device if device is not None else 'auto')
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
    model = build_model(ckpt['model_name'], ckpt['num_classes'])
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()
    model.normalize = ckpt['normalize']
    return model, ckpt


def predict_logits(model, x_uint8, device, batch=512, normalize=None):
    """Forward pass in batches. uint8 (N, H, W, 3) -> float32 numpy logits (N, C), C=1 for
    the lane CNN. eval() fixes BN to running stats and disables dropout; inference_mode
    skips autograd bookkeeping. N=0 returns an empty (0, C) array without touching the
    model."""
    if normalize is None:
        normalize = getattr(model, 'normalize', None)
    model.eval()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(x_uint8), batch):
            xb = to_input(x_uint8[i:i + batch], device, normalize)
            outs.append(model(xb).float().cpu().numpy())
    if not outs:
        return np.zeros((0, model_out_dim(model)), np.float32)
    return np.concatenate(outs, 0)


def model_out_dim(model):
    """Size of the last Linear layer's output (number of logits)."""
    return [m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features


def make_patch_scorer(weights_path, device=None, batch=1024):
    """Load the lane CNN once and return score(patches): uint8 (N, 32, 32, 3) BGR ->
    float32 (N,) P(lane). One batched forward pass per call (batches of `batch` only to
    cap memory). N=0 returns an empty array, so callers need no special case."""
    device = get_device(device if device is not None else 'auto')
    model, _ = load_checkpoint(weights_path, device)

    def score_patches(patches):
        logits = predict_logits(model, np.asarray(patches), device, batch)
        return (1.0 / (1.0 + np.exp(-logits[:, 0]))).astype(np.float32)

    return score_patches


def make_crop_classifier(weights_path, device=None, model_name=None, batch=512):
    """Load an object classifier once and return classify(crops): uint8 (N, 64, 64, 3) BGR
    -> (labels int64 (N,) in CLASSES order, scores float32 (N,) = max softmax prob).
    model_name is accepted for the contract but the checkpoint already records it; if both
    are given they must agree (guards against loading the wrong file)."""
    device = get_device(device if device is not None else 'auto')
    model, ckpt = load_checkpoint(weights_path, device)
    if model_name is not None and model_name != ckpt['model_name']:
        raise ValueError(f'{weights_path} holds {ckpt["model_name"]}, not {model_name}')

    def classify_crops(crops):
        logits = predict_logits(model, np.asarray(crops), device, batch)
        z = logits - logits.max(1, keepdims=True)          # stable softmax
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        if len(p) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        return p.argmax(1).astype(np.int64), p.max(1).astype(np.float32)

    return classify_crops
