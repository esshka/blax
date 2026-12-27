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

echo "== MNIST: blax and MLX"
blood build mnist.main -o "$out/mnist" >/dev/null
for size in "128 64" "512 256" "2048 256" "conv 256"; do
    echo "-- network and batch size: $size"
    # Without quotes, because these are two arguments.
    echo "blax" && "$out/mnist" $size
    echo "MLX" && uv run --quiet --no-project --with mlx==0.33.0 --with numpy python bench/mnist.py $size
done
