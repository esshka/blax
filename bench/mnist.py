"""The network of mnist/main.blood in MLX and JAX: python bench/mnist.py <mlx|jax> [hidden size] [batch size]"""

import gzip
import sys
import time

import numpy as np

library = sys.argv[1]
hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 512
batch = int(sys.argv[3]) if len(sys.argv) > 3 else 256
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
start = [
    (random.standard_normal((784, hidden)) * (2 / 784) ** 0.5).astype(np.float32),
    np.zeros(hidden, np.float32),
    (random.standard_normal((hidden, 10)) * (2 / hidden) ** 0.5).astype(np.float32),
    np.zeros(10, np.float32),
]


def adam(xp, w, m, v, t, g):
    t = t + 1
    m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
    v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
    share1 = 1 - xp.exp(t * float(np.log(0.9)))
    share2 = 1 - xp.exp(t * float(np.log(0.999)))
    w = [a - 0.001 * (b / share1) / (xp.sqrt(c / share2) + 1e-8) for a, b, c in zip(w, m, v)]
    return w, m, v, t


def report(epoch, seconds, loss, w):
    w = [np.array(a) for a in w]
    guess = (np.maximum(test_images @ w[0] + w[1], 0) @ w[2] + w[3]).argmax(1)
    share = (guess == test_labels).mean() * 100
    print(f"epoch {epoch}: {seconds * 1000:.0f} ms, loss {loss:.4f}, right answers on the test images {share:.2f}%")


if library == "mlx":
    import mlx.core as mx

    def loss_of(w, x, t):
        y = mx.maximum(x @ w[0] + w[1], 0) @ w[2] + w[3]
        return (mx.logsumexp(y, 1) - (y * t).sum(1)).mean()

    slope = mx.value_and_grad(loss_of)

    @mx.compile
    def step(w, m, v, t, x, y):
        loss, g = slope(w, x, y)
        return (*adam(mx, w, m, v, t, g), loss)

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
        report(epoch, time.perf_counter() - begin, loss.item(), state[0])
else:
    import jax
    import jax.numpy as jnp

    def loss_of(w, x, t):
        y = jnp.maximum(x @ w[0] + w[1], 0) @ w[2] + w[3]
        return (jax.nn.logsumexp(y, 1) - (y * t).sum(1)).mean()

    slope = jax.value_and_grad(loss_of)

    def step(state, xy):
        loss, g = slope(state[0], *xy)
        return adam(jnp, *state, g), loss

    run = jax.jit(lambda state, x, y: jax.lax.scan(step, state, (x, y)))
    state = ([jnp.array(a) for a in start], [jnp.zeros(a.shape) for a in start], [jnp.zeros(a.shape) for a in start], jnp.array(0.0))
    x = jnp.array(images[: batches * batch]).reshape(batches, batch, 784)
    y = jnp.array(targets[: batches * batch]).reshape(batches, batch, 10)
    for epoch in range(1, EPOCHS + 1):
        begin = time.perf_counter()
        state, losses = jax.block_until_ready(run(state, x, y))
        report(epoch, time.perf_counter() - begin, losses[-1], state[0])
