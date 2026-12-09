"""Select a paired-image grayscale restoration model on whole validation pages."""

import math

import numpy as np


def _check_images(images):
    for image in images:
        if image.ndim != 2 or min(image.shape) < 8 or image.dtype != np.uint8:
            raise ValueError("Expected grayscale uint8 images at least eight pixels wide and tall")


def _sauvola(image):
    from scipy.ndimage import uniform_filter

    value = image.astype(np.float32) / 255
    avg = uniform_filter(value, size=25, mode="reflect")
    variance = np.maximum(0, uniform_filter(value ** 2, size=25, mode="reflect") - avg ** 2)
    threshold = avg * (1 + .2 * (np.sqrt(variance) / .5 - 1))
    return (value > threshold).astype(np.float32)


def _background(image):
    from scipy.ndimage import gaussian_filter, maximum_filter

    value = image.astype(np.float32) / 255
    background = gaussian_filter(maximum_filter(value, size=15), sigma=4)
    return (value / np.maximum(background, .03)).clip(0, 1)


def _network(torch, nn, fn):
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                                       nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
            self.context = nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(24, 24, 3, padding=1), nn.ReLU())
            self.decoder = nn.Sequential(nn.Conv2d(40, 16, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(16, 1, 1))

        def forward(self, value):
            local = self.local(value)
            context = self.context(fn.avg_pool2d(local, 2))
            context = fn.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)
            return self.decoder(torch.cat((local, context), dim=1)).sigmoid()

    return UNet()


def pixel_rmse(actual, predicted):
    squared, pixels = 0.0, 0
    for target, estimate in zip(actual, predicted, strict=True):
        if estimate.shape != target.shape:
            raise ValueError("Restored page dimensions must match their targets")
        delta = target.astype(np.float64) / 255 - estimate
        squared += float(np.square(delta).sum())
        pixels += target.size
    return math.sqrt(squared / pixels)


def restore_documents(noisy, clean, prediction, *, epochs=5, patches_per_epoch=1536, seed=42):
    """Fit only on paired training pages and return predictions at their original sizes."""
    import torch
    from torch import nn
    from torch.nn import functional as fn

    noisy, clean, prediction = list(noisy), list(clean), list(prediction)
    if len(noisy) != len(clean) or len(noisy) < 5 or not prediction or epochs < 1 or patches_per_epoch < 32:
        raise ValueError("Expected five paired pages, prediction pages and a positive restoration budget")
    for partition in (noisy, clean, prediction):
        _check_images(partition)
    if any(source.shape != target.shape for source, target in zip(noisy, clean, strict=True)):
        raise ValueError("Noisy and clean pages must have the same dimensions")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order = np.random.default_rng(seed).permutation(len(noisy))
    count = max(1, round(len(noisy) * .2))
    valid, fit = order[:count], order[count:]
    valid_targets = [clean[i] for i in valid]

    methods = {"identity": lambda image: image.astype(np.float32) / 255,
               "sauvola": _sauvola, "local_background": _background}
    losses = {name: pixel_rmse(valid_targets, (method(noisy[i]) for i in valid))
              for name, method in methods.items()}

    def tensor(values):
        return torch.from_numpy(values).to(device, dtype=torch.float32).unsqueeze(1) / 255

    def learn(indices, rounds):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = _network(torch, nn, fn).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
        patches = 48
        pairs = [
            tuple(np.pad(page, ((0, max(0, patches - page.shape[0])), (0, max(0, patches - page.shape[1]))),
                         mode="edge") for page in (noisy[i], clean[i])) for i in indices
        ]
        for _ in range(rounds):
            net.train()
            for count in range(0, patches_per_epoch, 24):
                src, target = [], []
                for _ in range(min(24, patches_per_epoch - count)):
                    image, answer = pairs[rng.integers(len(pairs))]
                    y = rng.integers(image.shape[0] - patches + 1)
                    x = rng.integers(image.shape[1] - patches + 1)
                    src.append(image[y:y + patches, x:x + patches])
                    target.append(answer[y:y + patches, x:x + patches])
                optimizer.zero_grad(set_to_none=True)
                loss = fn.mse_loss(net(tensor(np.stack(src))), tensor(np.stack(target)))
                loss.backward()
                optimizer.step()
            yield net

    def restore(net, image):
        # Use even tile coordinates so the pooled branch aligns across seams.
        net.eval()
        original_shape = image.shape
        image = np.pad(image, ((0, image.shape[0] % 2), (0, image.shape[1] % 2)), mode="edge")
        output = np.empty(image.shape, dtype=np.float32)
        h, w = image.shape
        with torch.inference_mode():
            for y in range(0, h, 256):
                top, bottom = max(0, y - 16), min(h, y + 272)
                for x in range(0, w, 256):
                    left, right = max(0, x - 16), min(w, x + 272)
                    tile = net(tensor(image[None, top:bottom, left:right]))[0, 0].cpu().numpy()
                    last_y, last_x = min(h, y + 256), min(w, x + 256)
                    output[y:last_y, x:last_x] = tile[y - top:last_y - top, x - left:last_x - left]
        return output[:original_shape[0], :original_shape[1]]

    best_score, best_epoch = math.inf, 0
    for epoch, net in enumerate(learn(fit, epochs), start=1):
        score = pixel_rmse(valid_targets, (restore(net, noisy[i]) for i in valid))
        if score < best_score:
            best_score, best_epoch = score, epoch
    losses["compact_unet"] = best_score
    selected = min(losses, key=losses.get)
    if selected == "compact_unet":
        for net in learn(order, best_epoch):
            pass
        pages = [restore(net, image) for image in prediction]
    else:
        pages = [methods[selected](image) for image in prediction]
    return {"selected": selected, "validation_rmse": losses, "validation_pages": count,
            "unet_best_epoch": best_epoch, "device": str(device), "pages": pages}
