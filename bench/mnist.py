"""The networks of mnist/main.blood in MLX: python bench/mnist.py [hidden size | conv] [batch size]"""

import gzip
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

hidden = sys.argv[1] if len(sys.argv) > 1 else "512"
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 256
EPOCHS = 5


def load(name):
    with gzip.open(f"data/mnist/{name}-images-idx3-ubyte.gz") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255
    with gzip.open(f"data/mnist/{name}-labels-idx1-ubyte.gz") as f:
        return images, np.frombuffer(f.read(), np.uint8, offset=8)


images, labels = load("train")
test_images, test_labels = load("t10k")
targets = np.eye(10, dtype=np.float32)[labels]
batches = len(images) // batch
random = np.random.default_rng(1)
is_conv = hidden == "conv"
if is_conv:
    shapes = [(3, 3, 1, 32), (32,), (3, 3, 32, 64), (64,), (7 * 7 * 64, 128), (128,), (128, 10), (10,)]
else:
    shapes = [(784, int(hidden)), (int(hidden),), (int(hidden), 10), (10,)]
start = [
    np.zeros(s, np.float32) if len(s) == 1 else (random.standard_normal(s) * (2 / np.prod(s[:-1])) ** 0.5).astype(np.float32)
    for s in shapes
]


def conv(x, w):
    # MLX wants [new channels, height, width, channels].
    return mx.conv2d(x, w.transpose(3, 0, 1, 2), padding=1)


pool = nn.MaxPool2d(2, 2)


def model(w, x):
    if is_conv:
        x = pool(nn.relu(conv(x.reshape(-1, 28, 28, 1), w[0]) + w[1]))
        x = pool(nn.relu(conv(x, w[2]) + w[3])).reshape(-1, 7 * 7 * 64)
        w = w[4:]
    return nn.relu(x @ w[0] + w[1]) @ w[2] + w[3]


def adam(w, m, v, t, g):
    t = t + 1
    m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
    v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
    share1 = 1 - mx.exp(t * float(np.log(0.9)))
    share2 = 1 - mx.exp(t * float(np.log(0.999)))
    w = [a - 0.001 * (b / share1) / (mx.sqrt(c / share2) + 1e-8) for a, b, c in zip(w, m, v)]
    return w, m, v, t


def report(epoch, seconds, loss, guess):
    share = (np.array(guess) == test_labels).mean() * 100
    print(f"epoch {epoch}: {seconds * 1000:.0f} ms, loss {loss:.4f}, right answers on the test images {share:.2f}%")


def loss_of(w, x, t):
    y = model(w, x)
    return (mx.logsumexp(y, 1) - (y * t).sum(1)).mean()


slope = mx.value_and_grad(loss_of)

@mx.compile
def step(w, m, v, t, x, y):
    loss, g = slope(w, x, y)
    return (*adam(w, m, v, t, g), loss)

state = ([mx.array(a) for a in start], [mx.zeros(a.shape) for a in start], [mx.zeros(a.shape) for a in start], mx.array(0.0))
x, y = mx.array(images), mx.array(targets)
mx.eval(state, x, y)
for epoch in range(1, EPOCHS + 1):
    begin = time.perf_counter()
    for i in range(batches):
        *state, loss = step(*state, x[i * batch : (i + 1) * batch], y[i * batch : (i + 1) * batch])
        # Faster here than `eval` for each step or for each 32 steps.
        mx.async_eval(state, loss)
    mx.eval(state, loss)
    seconds = time.perf_counter() - begin
    guess = np.concatenate([np.array(model(state[0], mx.array(test_images[i : i + 1000])).argmax(1)) for i in range(0, 10000, 1000)])
    report(epoch, seconds, loss.item(), guess)
