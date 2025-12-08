# CLAUDE.md - AI Assistant Guide for OTT-Hessian

## Project Overview

**OTT-Hessian** is a research codebase implementing robust first and second-order differentiation for regularized optimal transport (OT). It provides analytical Hessian computation for entropic OT, which is dramatically faster than automatic differentiation approaches.

**Paper**: "Robust First and Second-Order Differentiation for Regularized Optimal Transport" ([arXiv:2407.02015](https://arxiv.org/pdf/2407.02015))

### Key Innovation
The analytical Hessian formula achieves **1657x to 80,000x speedup** over autodiff, enabling second-order optimization methods (Newton's method) for OT-based learning problems.

## Codebase Structure

```
OTT-Hessian/
├── SinkhornHessian.py          # JAX implementation (original)
├── torch_sinkhorn_hessian.py   # PyTorch implementation (full port)
├── util.py                     # Utility functions for data generation
├── test_jax_torch_equivalence.py  # Comprehensive equivalence tests
├── tests/
│   └── test_torch_hessian.py   # Pytest-based unit tests
├── benchmark_hessian.py        # Performance benchmarks
├── shuffled_regression.py      # Main demo: shuffled regression (Figure 3)
├── 3D_pointcloud_regist.py     # 3D point cloud registration (Figure 4)
├── Hessian_speed_uniform.py    # Speed benchmarks (Figure 2 Top)
├── Hessian_accuracy_uniform.py # Accuracy benchmarks (Figure 2 Bottom)
├── CondH.py                    # Eigenvalue analysis (Figure 1)
├── notebooks/                  # Jupyter notebook versions
├── Requirements.txt            # Python dependencies
├── PYTORCH_IMPLEMENTATION.md   # PyTorch-specific documentation
└── README.md                   # Project README
```

## Key Components

### 1. JAX Implementation (`SinkhornHessian.py`)

**Main Classes:**
- `SinkhornHessian`: Core class for OT solving and Hessian computation
  - `solve_ott()`: Solve entropic OT using OTT-JAX library
  - `compute_hessian()`: Analytical Hessian with SVD regularization
  - `dOTdx()`: Gradient of OT cost w.r.t. source points
  - `hess_loss_analytical()`: Full Hessian computation pipeline

- `ShuffledRegression`: Optimization class for shuffled regression problems
  - `fit(method, params_initial)`: Run SGD-Newton or SGD-GD optimization
  - `value_and_grad()`: Compute OT cost and gradients
  - `value_and_grad_and_hess()`: Compute cost, gradient, and Newton direction

**Key Functions:**
- `HessianA()`: Compute Hessian applied to direction matrix A
- `HessianAPrecond()`: Preconditioned version for faster CG convergence
- `_transport_functions()`: Create cached transport plan applications

### 2. PyTorch Implementation (`torch_sinkhorn_hessian.py`)

**Main Classes:**
- `TorchSinkhornHessian`: PyTorch port with additional features
  ```python
  solver = TorchSinkhornHessian(
      svd_thr=1e-10,           # SVD regularization threshold
      max_iterations=1000,      # Max Sinkhorn iterations
      dtype=torch.float64,      # Precision (float64 recommended)
      use_compile=True,         # Enable torch.compile
      solver="native",          # "native" or "geomloss"
      geomloss_scaling=0.9      # Scaling for geomloss backend
  )
  ```

- `TorchOTResult`: Container for OT solution (transport plan, cost, potentials)

- `ShuffledRegression`: PyTorch version of optimization class

**Key Methods:**
- `solve_ott()`: Solve OT with log-domain Sinkhorn
- `compute_hessian()`: Analytical Hessian (1657x faster than autodiff)
- `hessian_vector_product()`: Memory-efficient HVP without materializing Hessian
- `dOTdx()`: Gradient via autograd

### 3. Utility Functions (`util.py`)

- `sample_points_uniform()`: Generate uniform point clouds
- `sample_points_gaussian()`: Generate Gaussian point clouds
- `sample_bolb()`: Generate blob data for shuffled regression
- `sample_circle()`: Generate circular point distributions
- `PointSampler`: Sample points from 3D meshes (ModelNet10)
- `Normalize`, `RandRotation`, `RandomNoise`: Point cloud transforms

## Development Workflows

### Running Tests

```bash
# Full equivalence test suite (JAX vs PyTorch)
JAX_ENABLE_X64=1 python test_jax_torch_equivalence.py

# Pytest-based unit tests
pytest tests/test_torch_hessian.py -v

# Performance benchmarks
python benchmark_hessian.py
```

### Running Demos

```bash
# Shuffled regression (supports both backends)
python shuffled_regression.py --backend jax    # Original JAX
python shuffled_regression.py --backend torch  # PyTorch port

# Hessian speed/accuracy benchmarks
python Hessian_speed_uniform.py
python Hessian_accuracy_uniform.py

# 3D point cloud registration (requires ModelNet10 dataset)
python 3D_pointcloud_regist.py
```

### Environment Setup

```bash
# Install dependencies
pip install -r Requirements.txt

# Required packages:
# - numpy==1.26.4
# - jax==0.4.38
# - ott-jax==0.5.0
# - torch==2.5.1
# - geomloss==0.2.6 (optional, for geomloss backend)
# - pykeops==2.2.3 (optional, for large-scale problems)

# Enable 64-bit precision in JAX
export JAX_ENABLE_X64=1
```

## Code Conventions

### Numerical Precision
- Always use `float64` / `jnp.float64` / `torch.float64` for Hessian computations
- SVD threshold (`svd_thr`) typically 1e-10 to 1e-12
- Sinkhorn threshold typically 1e-6 for convergence

### Variable Naming
- `x`, `y`: Source and target point clouds (n x d, m x d)
- `mu`, `nu` (or `a`, `b`): Marginal distributions
- `epsilon` (or `ε`): Entropic regularization parameter
- `P`: Transport plan matrix
- `f`, `g`: Dual potentials
- `H`: Hessian matrix

### JAX Specifics
- Use `jax.jit` for function compilation
- Use `jnp` for JAX arrays
- Enable x64 mode: `config.update("jax_enable_x64", True)`

### PyTorch Specifics
- Use `torch.compile` when available (PyTorch 2.0+)
- Handle both compiled and eager execution paths
- Support CPU and CUDA devices

## API Quick Reference

### Solve OT and Compute Hessian

**JAX:**
```python
from SinkhornHessian import SinkhornHessian

sh = SinkhornHessian(svd_thr=1e-10)
ot = sh.solve_ott(x, y, mu, nu, epsilon=0.1, threshold=1e-6)
hessian = sh.compute_hessian(ot)  # Shape: (n, d, n, d)
gradient = sh.dOTdx(ot)            # Shape: (n, d)
```

**PyTorch:**
```python
from torch_sinkhorn_hessian import TorchSinkhornHessian

solver = TorchSinkhornHessian(svd_thr=1e-10, use_compile=True)
ot = solver.solve_ott(x, y, mu, nu, epsilon=0.1, threshold=1e-6)
hessian = solver.compute_hessian(ot)

# Memory-efficient for large n:
hvp = solver.hessian_vector_product(ot, direction_A)
```

### Shuffled Regression

```python
# JAX
from SinkhornHessian import ShuffledRegression
sr = ShuffledRegression(x, y, a, b, epsilon, threshold, ...)
losses, grads, params = sr.fit("SGD-Newton", initial_params)

# PyTorch
from torch_sinkhorn_hessian import ShuffledRegression
sr = ShuffledRegression(x, y, a, b, epsilon, threshold, ...)
losses, grads, params = sr.fit("SGD-Newton", initial_params)
```

## Performance Characteristics

| Problem Size | Analytical Hessian | Autodiff | Speedup |
|--------------|-------------------|----------|---------|
| n=10, d=3    | ~0.03s            | ~1900s   | 70,000x |
| n=20, d=3    | ~0.01s            | ~1000s   | 160,000x|
| n=30, d=3    | ~0.01s            | ~90s     | 12,000x |

**Memory:**
- Full Hessian: O(n²d²) - use for n < 100
- HVP: O(nd) - use for n > 50

## Numerical Accuracy

Both implementations match within:
- Sinkhorn solver: 2.45e-07
- Gradients: 1.17e-06
- Hessians: 3.34e-04
- HVP: 1e-03 to 1e-04

## Common Patterns

### When to Use Full Hessian vs HVP
```python
if n < 50:
    # Full Hessian is fastest and most accurate
    H = solver.compute_hessian(ot)
    hvp = torch.einsum('ijkl,kl->ij', H, A)
elif n < 100:
    # Either works
    hvp = solver.hessian_vector_product(ot, A)
else:
    # Only HVP is feasible (memory constraints)
    hvp = solver.hessian_vector_product(ot, A, max_cg_iter=500)
```

### Choosing Epsilon
- Larger epsilon (0.1-1.0): More regularization, faster convergence, smoother transport
- Smaller epsilon (0.01-0.05): Less regularization, sharper transport, may need more iterations

### Handling Convergence Issues
```python
# Increase iterations for small epsilon
solver = TorchSinkhornHessian(
    svd_thr=1e-10,
    max_iterations=200000,  # Increase from default 1000
)

# Or use geomloss backend (handles annealing automatically)
solver = TorchSinkhornHessian(
    svd_thr=1e-10,
    solver="geomloss",
    geomloss_scaling=0.95  # Slower annealing for better convergence
)
```

## Testing Guidelines

When modifying the codebase:

1. **Run equivalence tests** to ensure JAX/PyTorch parity:
   ```bash
   JAX_ENABLE_X64=1 python test_jax_torch_equivalence.py
   ```

2. **Check numerical precision** with pytest:
   ```bash
   pytest tests/test_torch_hessian.py -v
   ```

3. **Verify performance** hasn't regressed:
   ```bash
   python benchmark_hessian.py
   ```

## File Outputs

Scripts generate the following outputs:
- `*.pdf`: Matplotlib figures for paper reproduction
- `*.npz`: NumPy archives with optimization trajectories
- Figures correspond to paper figures (see README.md)

## External Data Requirements

- **ModelNet10**: Required for `3D_pointcloud_regist.py`
  - Download: https://vision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip
  - Extract to `ModelNet10/` in the project root
