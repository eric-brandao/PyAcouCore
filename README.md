# PyAcouCore

Core Python tools for acoustical engineering, scientific computing and acoustic research.

PyAcouCore provides common functionalities for acoustic measurements, numerical simulations and sound field reconstruction. It is intended to serve as the foundation for the PyAcouSim and PyAcouInv packages.

## Main functionalities

- Acoustic and atmospheric properties.
- Frequency discretization and air absorption.
- Source and receiver geometries.
- Regular and irregular spatial sampling.
- Spherical and hemispherical surface discretization.
- Coordinate transformations.
- Acoustic signal and data processing utilities.
- Spatial visualization.

## Installation

PyAcouCore is currently under active development.

To install from GitHub:

```bash
pip install git+https://github.com/YOUR_USERNAME/PyAcouCore.git
```

For local development:

```bash
git clone https://github.com/YOUR_USERNAME/PyAcouCore.git
cd PyAcouCore
pip install -e ".[dev]"
```

## Quick start

```python
from pyacoucore import ControlsAir, Source, Receiver

air = ControlsAir()
source = Source()

rec = Receiver()
rec.planar_array(
    x_len=0.5,
    y_len=0.5,
    n_x=11,
    n_y=11,
    zr=0.1
)

rec.plot_array()
```

## Documentation

The API documentation is maintained using Sphinx. Usage examples are available in the `examples` directory.

## Related projects

- **PyAcouSim** — Forward acoustic modelling and simulation.
- **PyAcouInv** — Inverse acoustics and sound field reconstruction.
- **PyRegTools** — Regularization tools for discrete inverse problems.

## Development status

Version 0.1.0 — Early development.

The package is actively maintained and its functionality and API may evolve.

## License

PyAcouCore is distributed under the MIT License.
See the [LICENSE](LICENSE) file for details.



