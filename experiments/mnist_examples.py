"""Store a few MNIST images for the figures: the first test images of every digit.

Example:
    python experiments/mnist_examples.py --output docs/data/mnist_examples.npz
"""

import argparse
from pathlib import Path

import common  # noqa: F401  (sets the TensorFlow log level)

import numpy as np
from tensorflow import keras


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-digit", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, (images, labels) = keras.datasets.mnist.load_data()
    index = np.array([np.flatnonzero(labels == d)[:args.per_digit] for d in range(10)])
    np.savez_compressed(args.output, images=images[index], test_index=index)
    print(f"wrote {args.output}: digits x examples x 28 x 28 = {images[index].shape}")


if __name__ == "__main__":
    main()
