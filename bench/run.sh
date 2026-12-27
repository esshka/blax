#!/bin/sh
# All measurements in the README. Needs Blood, Xcode, uv, and the MNIST files in data/mnist.
# Close other programs first: they change the results.
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

echo "== matmul: blax and Apple MPS"
blood build bench.shaders.main -o "$out/shaders" >/dev/null
"$out/shaders" "$out/metal"
xcrun swiftc -O bench/matmul.swift -o "$out/matmul"
"$out/matmul" "$out/metal"

echo "== algebra: simplify and optimize"
blood build bench.algebra.main -o "$out/algebra" >/dev/null
"$out/algebra"

echo "== MNIST: blax, MLX and JAX"
blood build mnist.main -o "$out/mnist" >/dev/null
for size in "128 64" "512 256" "2048 256"; do
    echo "-- hidden size and batch size: $size"
    # Without quotes, because these are two arguments.
    echo "blax" && "$out/mnist" $size
    echo "MLX" && uv run --quiet --no-project --with mlx==0.33.0 --with numpy python bench/mnist.py mlx $size
done
echo "-- JAX on the CPU, hidden size and batch size: 512 256"
uv run --quiet --no-project --with jax==0.12.2 --with numpy python bench/mnist.py jax 512 256
