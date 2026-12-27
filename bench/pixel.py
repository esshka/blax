"""Train pixel/model.blood in MLX, using the exact initial weights saved by pixel.main."""

import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DATA = Path("data/pixel")
BATCH, CONTEXT = 32, 64
DIM, HEADS, BLOCKS = 64, 4, 2
DEPTH = DIM // HEADS
HEIGHT, WIDTH, CLASSES = 16, 8, 128
EPOCHS = 5


def load(path):
    shapes = [(HEIGHT * WIDTH, DIM), (CONTEXT, DIM)]
    for _ in range(BLOCKS):
        shapes.extend([(DIM, DIM)] * 4 + [(DIM, 2 * DIM), (2 * DIM, DIM)])
    shapes.append((DIM, CLASSES))
    raw = np.fromfile(path, dtype="<f4")
    if raw.size != sum(m * n for m, n in shapes):
        raise ValueError(f"wrong size for {path}")
    w = []
    offset = 0
    for m, n in shapes:
        w.append(mx.array(raw[offset : offset + m * n].reshape(m, n)))
        offset += m * n
    return w


def batches(text):
    size = BATCH * CONTEXT
    n = (len(text) - 1) // size
    if n < 1:
        raise ValueError("need at least one complete batch in each split")

    def windows(offset):
        a = text[offset : offset + n * size].reshape(BATCH, n, CONTEXT)
        return mx.array(a.transpose(1, 0, 2).copy(), dtype=mx.int32)

    return windows(0), windows(1)


def model(w, pixels):
    def norm(x):
        return mx.fast.rms_norm(x, None, 1e-5)

    def heads(x, projection):
        return (x @ projection).reshape(-1, CONTEXT, HEADS, DEPTH).transpose(0, 2, 1, 3)

    x = pixels.reshape(-1, CONTEXT, HEIGHT * WIDTH) @ w[0] + w[1]
    for block in range(BLOCKS):
        i = 2 + 6 * block
        h = norm(x)
        q, k, v = (heads(h, matrix) for matrix in w[i : i + 3])
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=DEPTH**-0.5, mask="causal")
        x = x + a.transpose(0, 2, 1, 3).reshape(-1, CONTEXT, DIM) @ w[i + 3]
        x = x + nn.relu(norm(x) @ w[i + 4]) @ w[i + 5]
    return norm(x) @ w[-1]


def loss(w, pixels, target):
    return nn.losses.cross_entropy(model(w, pixels), target, reduction="mean")


slope = mx.value_and_grad(loss)


@mx.compile
def step(w, m, v, t, total, font, source, target):
    value, g = slope(w, font[source], target)
    t = t + 1
    m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
    v = [0.999 * a + 0.001 * (b * b) for a, b in zip(v, g)]
    share1 = 1 - mx.exp(t * math.log(0.9))
    share2 = 1 - mx.exp(t * math.log(0.999))
    w = [a - 0.001 * ((b / share1) / (mx.sqrt(c / share2) + 1e-8)) for a, b, c in zip(w, m, v)]
    return w, m, v, t, total + value


@mx.compile
def evaluate(w, font, source, target):
    return loss(w, font[source], target)


def validation(w, font, x, y):
    losses = [evaluate(w, font, x[i], y[i]) for i in range(len(x))]
    return mx.mean(mx.stack(losses)).item()


def main(folder, expected):
    font = np.fromfile(DATA / "font.gray", np.uint8).reshape(CLASSES, HEIGHT, WIDTH)
    font = mx.array(font.astype(np.float32) / 255)
    text = np.fromfile(DATA / "input.txt", np.uint8)
    if not np.all((text == 10) | ((text >= 32) & (text <= 126))):
        raise ValueError("expected printable ASCII and newlines")
    cut = len(text) * 9 // 10
    x, y = batches(text[:cut])
    vx, vy = batches(text[cut:])
    w = load(folder / "start.f32")
    state = (w, [mx.zeros_like(a) for a in w], [mx.zeros_like(a) for a in w], mx.array(0.0))
    mx.eval(state, font, x, y, vx, vy)
    print(f"{len(x)} training batches, {len(vx)} validation batches, {BATCH * CONTEXT} targets per batch")
    check = validation(load(folder / "model.f32"), font, vx, vy)
    print(f"MLX validation with final blax weights: {check:.6f}")
    if expected is not None and not math.isclose(check, expected, abs_tol=1e-5):
        raise ValueError(f"validation mismatch with shared weights: blax {expected}, MLX {check}")
    for epoch in range(1, EPOCHS + 1):
        total = mx.array(0.0)
        begin = time.perf_counter()
        for i in range(len(x)):
            *state, total = step(*state, total, font, x[i], y[i])
            mx.async_eval(state, total)
        mx.eval(state, total)
        ms = (time.perf_counter() - begin) * 1000
        train = total.item() / len(x)
        val = validation(state[0], font, vx, vy)
        if not math.isfinite(train) or not math.isfinite(val):
            raise ValueError("non-finite loss")
        print(f"epoch {epoch}: {ms:.0f} ms, train {train:.6f}, validation {val:.6f}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main(DATA, None)
    else:
        main(Path(sys.argv[1]), float(sys.argv[2]))
