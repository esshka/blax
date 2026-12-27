# blax

The upper part of [JAX](https://github.com/jax-ml/jax), written in [Blood](https://blood-lang.org): trace a function into a graph, then transform the graph with `grad`, `vmap` and `optimize`. A small compiler turns the graph into Metal shaders and runs it on the GPU of a Mac. There is no C, Objective-C or Swift in the project.

On an M1 Max, blax trains MNIST networks faster than MLX, and its matrix product is level with or faster than Apple's own on most sizes. The [numbers](#numbers) are below, with the cases where it is slower.

> This is an experiment. Blood is pre-alpha and changes with each release. This code needs Blood 0.0.24.

## Example

```blood
let loss = blax.trace { mut g =>
    let w = g.input([3, 2])
    let x = g.input([4, 3])
    let h = g.tanh(g.matmul(x, w))
    [g.sum(g.mul(h, h))]
}?

let slope = loss.grad()?          // a new graph: the derivative for w and for x
let out = slope.eval([w, x])?     // on the CPU, in f64
```

A wrong shape is an error of `trace`, so the calls inside it need no `?`.

To train on the GPU, make a step with Adam and keep all data there between the steps:

```blood
provide { blax.metal.Sys } {
    let step = loss.adam(1, blax.Adam { rate: 0.01 })?   // the first input of `loss` is the parameter
    let state = blax.adam_start([w])
    let carry = state.len()                              // these outputs become the inputs of the next step
    state.push(x)
    let l = blax.metal.Loop.open(step, state, carry)?
    defer blax.metal.Loop.close(move l)
    l.run(500)?
    let trained = l.read(0)?
    let last_loss = l.read(carry)?
}
```

## Run it

You need Blood 0.0.24. The GPU part needs a Mac with Apple silicon.

```sh
git clone https://github.com/esshka/blax.git && cd blax
blood test

mkdir -p data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fL -o data/mnist/$f.gz https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz
done
blood run mnist.main --release
```

The MNIST program trains a 784-512-10 network for 5 epochs and gets about 97.5% of the test images right. With convolutions it gets about 98.9%:

```sh
blood run mnist.main --release -- conv
```

## Numbers

All numbers are from one machine: M1 Max with 32 GPU cores, 32 GB, macOS 27.2.1. Other chips will give other results, because the tile sizes were tuned on this one. To measure again, get the MNIST files as above, install [uv](https://docs.astral.sh/uv/) and Xcode, close other programs, and run:

```sh
bench/run.sh
```

### MNIST: time for one epoch

60,000 images, ReLU and Adam, in `f32`. Both libraries use the same batches in the same order, and get about the same accuracy. The table has the fastest epoch of three runs of each, in turns.

| Network | Batch | blax | MLX 0.33.0 |
|---|---:|---:|---:|
| 784-128-10 | 64 | **78 ms** | 117 ms |
| 784-512-10 | 256 | **43 ms** | 52 ms |
| 784-2048-10 | 256 | **99 ms** | 114 ms |
| two convolutions, two pools, two layers | 256 | **557 ms** | 1126 ms |

MLX runs with `mx.compile` and `mx.async_eval`, which was its fastest mode here.

### Matrix product: time on the GPU

Compared with `MPSMatrixMultiplication`, the matrix product in Apple's Metal Performance Shaders. Median of 12 to 40 runs, in turns, without the time to copy data or to start the command. The times for small sizes can be three times longer when the GPU runs at a low clock, but then this is true for both.

| Size | blax | Apple MPS | |
|---|---:|---:|---|
| 64 × 64 | 0.005 ms | 0.011 ms | 2.2× faster |
| 100 × 100 | 0.008 ms | 0.020 ms | 2.5× faster |
| 256 × 256 | 0.014 ms | 0.027 ms | 1.9× faster |
| 500 × 500 | 0.061 ms | 0.057 ms | **7% slower** |
| 700 × 700 | 0.105 ms | 0.105 ms | equal |
| 1024 × 1024 | 0.261 ms | 0.270 ms | 3% faster |
| 1000 × 1001 × 1030 | 0.334 ms | 0.450 ms | 1.3× faster |
| 2048 × 2048 | 1.92 ms | 2.10 ms | 8% faster |
| 3001 × 3001 | 6.52 ms | 6.77 ms | 4% faster |

### `optimize`: algebra before the work

`optimize` finds a cheaper way to the same result. These are times for one run on the GPU, with `simplify` and with `optimize`:

| Graph | `simplify` | `optimize` |
|---|---:|---:|
| `(A · B) · C` with a narrow `B` (2048×16×2048×256) | 312–321 µs | 40–53 µs |
| the sum of `A · B`, 1024 × 1024 | 282 µs | 77 µs |
| `A · diag(v)`, 1024 × 512 | 82–92 µs | 12–14 µs |
| gradients for the weights of a low-rank layer (2048×16×2048) | 770–805 µs | 97–130 µs |

A plain network, such as the one for MNIST, gains almost nothing from this.

## How it works

- **A graph is data.** The arguments of a node always come before the node. The graph has no operation for I/O, so it is always pure.
- **`grad`, `vmap`, `simplify` and `optimize` take a graph and return a graph.** They combine freely: `loss.grad()?.vmap(32, [1])?`.
- **Operations are an `enum`.** When you add one, the Blood compiler names almost every place that has no rule for it.
- **Kernels fuse.** `tanh(x * w + b)` is one shader. Results that share data come from one shader too, which reads the data once.
- **`matmul` uses tiles of 8 × 8 SIMD blocks.** The compiler picks the tile for the size, and reads transposed or broadcast matrices in place. `vmap` over vectors with a shared matrix becomes one large product.
- **A convolution is a `matmul` over the windows of an image.** The tiles read the windows directly from the image, so nothing writes them to memory. The derivative for the images is a convolution again.
- **Memory is the limit, not arithmetic.** The compiler counts the numbers that go through memory. It calculates a value twice when this is cheaper than to store it, and a `matmul` tile adds the bias and applies `relu` before it writes.
- **Indexes have an algebra.** `reshape` and `transpose` cancel out in the shader code, in place of a division for each step.
- **`Loop` swaps buffers** between the steps, so no data goes back to the CPU.

| File | Content |
|---|---|
| `graph.blood`, `ops.blood` | the graph and the functions to build it |
| `eval.blood` | the interpreter for the CPU, which is also the reference for the GPU tests |
| `grad.blood`, `vmap.blood` | derivatives and batches |
| `simplify.blood`, `products.blood` | fewer nodes, and cheaper matrix products |
| `msl.blood`, `index.blood` | the compiler to Metal source |
| `gemm.blood`, `layout.blood` | the tiles for `matmul`, and how they read other layouts |
| `adam.blood` | the optimizer |
| `metal/` | the only package that calls the system |
| `mnist/` | the training program: `mnist.main [hidden size \| conv] [batch size]` |
| `bench/` | the comparisons with MLX and Apple MPS |

## Tests

The 62 tests check random graphs, not only examples: derivatives against numeric ones, `vmap` against a loop, `optimize` against the original graph, and the GPU against the interpreter. The tiled `matmul` must equal three plain loops exactly, and a convolution must equal its definition.

## Limits

- 23 operations. There are no loops or conditions inside a graph.
- The GPU calculates in `f32`, the CPU in `f64`. There are no other number types.
- The interpreter for the CPU is simple and slow. It is there to check the GPU.
- Only Metal. There is no backend for NVIDIA or for TPUs.
- At equal arguments, `maximum` gives the whole derivative to the second one. JAX gives half to each.

## License

[MIT](LICENSE)
