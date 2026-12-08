"""Extract FMBD features from a small, generated ROI time series."""

import numpy as np

from src.fmri_features import fractional_multifractal_features


def main() -> None:
    rng = np.random.default_rng(2027)
    signal = rng.normal(size=(80, 6))
    vector, meta = fractional_multifractal_features(signal, memory=10)

    sizes = meta["component_sizes"]
    print(f"Synthetic signal: {signal.shape[0]} time points × {signal.shape[1]} ROIs")
    print(f"FMBD vector: {vector.size} features")
    print(f"Couplings: {sizes['A']} | memory: {sizes['alpha']} | "
          f"multifractal: {sizes['multifractal']} | residual: {sizes['errors']}")


if __name__ == "__main__":
    main()
