# PyTorch Implementation Optimization Plan

## Goal

Eliminate the performance gap between PyTorch native implementation and JAX/GeomLoss while maintaining numerical accuracy and code maintainability.

**Target Performance** (n=256, ε=0.05, GPU):
- Sinkhorn solve: 10.67s → **<1s** (10x improvement)
- Gradient: 99.73s → **<1s** (100x improvement)
- Memory: 10,566 MB → **<100 MB** (100x reduction)

---

## Phase 1: Critical Performance Fixes (High Impact)

### 1.1 Implement Analytical Gradient via Dual Potentials

**Problem**: Current `dOTdx()` uses autograd through Sinkhorn (99.73s, 10GB memory)

**Solution**: Use implicit differentiation via dual potentials (similar to GeomLoss path)

**Implementation**:
```python
def dOTdx(self, ot: TorchOTResult) -> torch.Tensor:
    """Gradient using analytical formula from dual potentials.

    Theory: ∇_x OT = ∑_j P_ij ∇_x C(x_i, y_j)
    For squared Euclidean: ∇_x C = 2(x_i - y_j)
    Therefore: ∇_x OT = 2 ∑_j P_ij (x_i - y_j)
    """
    x = ot.geom.x  # (n, d)
    y = ot.geom.y  # (m, d)
    plan = ot.matrix  # (n, m)

    # Analytical gradient: 2 * P @ (x - y)
    # = 2 * sum_j P[i,j] * (x[i] - y[j])
    grad = 2.0 * torch.sum(
        plan[:, :, None] * (x[:, None, :] - y[None, :, :]),
        dim=1
    )
    return grad
```

**Benefits**:
- ✅ No autograd graph: ~100x faster
- ✅ O(nmd) memory instead of O(n²m²d)
- ✅ Matches GeomLoss gradient path (lines 566-571)

**File**: `torch_sinkhorn_hessian.py`, lines 565-584

**Effort**: 1 hour (replace method, add tests)

**Risk**: Low (formula already used in GeomLoss path)

---

### 1.2 Optimize Sinkhorn Solver with Fused Kernels

**Problem**: Native solver is 2.6x slower than JAX (10.67s vs 4.03s)

**Root causes**:
1. Two separate `temp` allocations per iteration
2. GPU-CPU sync every iteration (`.item()` call)
3. Cost matrix computed multiple times

**Solution A: Fused Sinkhorn Kernel (Recommended)**

Create a single fused kernel for the core update:
```python
@torch.jit.script
def _fused_sinkhorn_update(
    f: torch.Tensor,
    g: torch.Tensor,
    cost_matrix: torch.Tensor,
    log_mu: torch.Tensor,
    log_nu: torch.Tensor,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused f and g updates in a single kernel."""
    # Update f
    temp_f = (g[None, :] - cost_matrix) / epsilon
    f_new = epsilon * log_mu - epsilon * torch.logsumexp(temp_f, dim=1)

    # Update g (reuse temp_f memory if possible)
    temp_g = (f_new[:, None] - cost_matrix) / epsilon
    g_new = epsilon * log_nu - epsilon * torch.logsumexp(temp_g, dim=0)

    # Compute residual without .item()
    residual = torch.max(torch.abs(f_new - f))

    return f_new, g_new, residual

def _sinkhorn_optimized(
    x: torch.Tensor,
    y: torch.Tensor,
    mu: torch.Tensor,
    nu: torch.Tensor,
    epsilon: float,
    threshold: float,
    max_iterations: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Optimized Sinkhorn with fused kernels and cached cost matrix."""
    # Compute cost matrix once and cache
    cost_matrix = _compute_cost_matrix(x, y)

    log_mu = torch.log(mu + torch.finfo(mu.dtype).tiny)
    log_nu = torch.log(nu + torch.finfo(nu.dtype).tiny)

    f = torch.zeros_like(mu)
    g = torch.zeros_like(nu)
    threshold_val = epsilon * threshold

    iterations = 0
    for iterations in range(1, max_iterations + 1):
        f, g, residual = _fused_sinkhorn_update(
            f, g, cost_matrix, log_mu, log_nu, epsilon
        )

        # Check convergence every 10 iterations to reduce overhead
        if iterations % 10 == 0:
            if residual.item() <= threshold_val:
                break

    # Reconstruct transport plan
    transport_plan = torch.exp((f[:, None] + g[None, :] - cost_matrix) / epsilon)

    # Compute cost
    transport_cost = torch.sum(transport_plan * cost_matrix)
    entropy_term = torch.sum(
        transport_plan * (torch.log(transport_plan + torch.finfo(transport_plan.dtype).tiny) - 1.0)
    )
    reg_cost = transport_cost + epsilon * entropy_term

    return reg_cost, transport_plan, cost_matrix, iterations, f, g
```

**Benefits**:
- ✅ Single kernel launch for both updates: ~2x faster
- ✅ Reduced GPU-CPU sync: check convergence every 10 iterations
- ✅ Better memory locality
- ✅ torch.jit.script enables further optimizations

**Alternative Solution B: Use torch.compile More Effectively**

```python
# Add compile mode selection
def _get_compiled_sinkhorn(mode="default"):
    # mode: "default", "reduce-overhead", "max-autotune"
    compile_fn = torch.compile(_sinkhorn_compilable, mode=mode)
    return compile_fn
```

**Benefits**:
- ✅ `mode="max-autotune"`: Tries all optimization strategies
- ✅ `mode="reduce-overhead"`: Reduces kernel launch overhead

**File**: `torch_sinkhorn_hessian.py`, lines 78-193

**Effort**: 4-6 hours (implement, test, benchmark)

**Risk**: Medium (need to verify numerical stability)

---

### 1.3 Cache Cost Matrix Across Operations

**Problem**: Cost matrix recomputed 3+ times per OT solve

**Current flow**:
1. `_sinkhorn()` computes cost matrix (line 93)
2. `_transport_functions()` recomputes it (line 767)
3. `_run_geomloss()` recomputes it (line 416)

**Solution**: Cache in `TorchOTResult`

```python
@dataclass
class TorchOTResult:
    """Container holding the solution of the balanced Sinkhorn problem."""
    geom: _TorchGeometry
    a: torch.Tensor
    b: torch.Tensor
    matrix: torch.Tensor
    reg_ot_cost: torch.Tensor
    threshold: float
    iterations: int
    f: Optional[torch.Tensor] = None
    g: Optional[torch.Tensor] = None
    cost_matrix: Optional[torch.Tensor] = None  # NEW: Cache cost matrix
```

Update all methods to use cached version:
```python
def _transport_functions(self, ot: TorchOTResult):
    # Use cached cost matrix if available
    if ot.cost_matrix is not None:
        cost_matrix = ot.cost_matrix
    else:
        cost_matrix = torch.sum(
            (ot.geom.x[:, None, :] - ot.geom.y[None, :, :]) ** 2, dim=-1
        )
    # ... rest of function
```

**Benefits**:
- ✅ Eliminates O(nmd) redundant computation
- ✅ Reduces memory allocations
- ✅ ~10-20% speedup for gradient/HVP operations

**File**: `torch_sinkhorn_hessian.py`, lines 40-52, 93, 416, 767

**Effort**: 2 hours (add caching, update all usage sites)

**Risk**: Low (simple caching)

---

### 1.4 Optimize Transport Function Application

**Problem**: Materializes full (n×m) kernel in standard mode (line 788)

**Solution A: Lazy Evaluation (Recommended for n > 500)**

```python
def _transport_functions_lazy(self, ot: TorchOTResult):
    """Lazy transport functions using log-sum-exp without materialization."""
    f = ot.f
    g = ot.g
    x = ot.geom.x
    y = ot.geom.y
    epsilon = ot.geom.epsilon
    cost_matrix = ot.cost_matrix or _compute_cost_matrix(x, y)

    # Precompute log potentials
    log_kernel_fg = (f[:, None] + g[None, :] - cost_matrix) / epsilon  # (n, m)

    def apply_axis0_lse(vec):
        """Apply P^T @ vec using log-sum-exp (no kernel materialization)."""
        # P^T @ vec = sum_i exp(log_kernel[i,j]) * vec[i]
        # = exp(logsumexp(log_kernel[i,j] + log(|vec[i]|) + sign handling))

        if vec.ndim == 1:
            vec = vec[None, :]
            squeeze = True
        else:
            squeeze = False

        # Handle mixed signs with two passes (positive and negative)
        vec_pos = torch.clamp(vec, min=0)
        vec_neg = torch.clamp(-vec, min=0)

        # Positive contribution
        result_pos = torch.zeros(vec.shape[0], len(x), dtype=vec.dtype, device=vec.device)
        if vec_pos.sum() > 0:
            log_vec_pos = torch.log(vec_pos + torch.finfo(vec.dtype).tiny)
            for batch_idx in range(vec.shape[0]):
                result_pos[batch_idx] = torch.logsumexp(
                    log_kernel_fg + log_vec_pos[batch_idx][None, :], dim=1
                ).exp()

        # Negative contribution
        result_neg = torch.zeros_like(result_pos)
        if vec_neg.sum() > 0:
            log_vec_neg = torch.log(vec_neg + torch.finfo(vec.dtype).tiny)
            for batch_idx in range(vec.shape[0]):
                result_neg[batch_idx] = torch.logsumexp(
                    log_kernel_fg + log_vec_neg[batch_idx][None, :], dim=1
                ).exp()

        result = result_pos - result_neg

        if squeeze:
            result = result[0]
        return result

    # Similar for apply_axis1
    def apply_axis1_lse(vec):
        """Apply P @ vec using log-sum-exp."""
        # ... similar implementation
        pass

    return apply_axis0_lse, apply_axis1_lse
```

**Solution B: Checkpointed Materialization (Simpler, for n < 500)**

```python
def _transport_functions_checkpointed(self, ot: TorchOTResult):
    """Transport functions with gradient checkpointing to save memory."""
    from torch.utils.checkpoint import checkpoint

    def compute_kernel():
        f = ot.f
        g = ot.g
        cost_matrix = ot.cost_matrix
        epsilon = ot.geom.epsilon
        return torch.exp((f[:, None] + g[None, :] - cost_matrix) / epsilon)

    # Recompute kernel during backward pass instead of storing
    kernel = checkpoint(compute_kernel, use_reentrant=False)

    def apply_axis0(vec):
        return torch.matmul(vec, kernel)

    def apply_axis1(vec):
        return torch.matmul(vec, kernel.t())

    return apply_axis0, apply_axis1
```

**Benefits**:
- ✅ Solution A: No materialization → O(nd + md) memory
- ✅ Solution B: Checkpointing → Halves memory during backprop
- ✅ Critical for large problems (n > 1000)

**File**: `torch_sinkhorn_hessian.py`, lines 698-812

**Effort**: 6-8 hours (implement both, benchmark, choose best)

**Risk**: Medium (LSE with signs is tricky, needs careful testing)

---

## Phase 2: Memory Optimizations (Medium Impact)

### 2.1 Add Gradient Checkpointing to Autograd Paths

**Problem**: High memory usage in `value_and_grad()` (ShuffledRegression)

**Solution**: Use `torch.utils.checkpoint` for Sinkhorn solve

```python
def value_and_grad(self, params: torch.Tensor):
    """Compute value and gradient with memory-efficient checkpointing."""
    from torch.utils.checkpoint import checkpoint

    params = params.requires_grad_(True)

    def forward_fn(p):
        y_pred = self.x @ p
        ot = self.sinkhorn.solve_ott(
            y_pred, self.y, self.a, self.b, self.epsilon, self.threshold
        )
        return ot.reg_ot_cost

    # Checkpoint: recompute Sinkhorn during backward instead of storing graph
    value = checkpoint(forward_fn, params, use_reentrant=False)

    (grads,) = torch.autograd.grad(value, params)
    params = params.detach()

    return value.detach(), grads.detach(), ot
```

**Benefits**:
- ✅ Reduces memory by ~50% during training
- ✅ Slight slowdown (2x backward time) but worth it for large problems
- ✅ Enables larger batch sizes

**File**: `torch_sinkhorn_hessian.py`, lines 1187-1193

**Effort**: 2 hours

**Risk**: Low (standard PyTorch technique)

---

### 2.2 Use Mixed Precision (FP16/BF16)

**Problem**: FP64 uses 2x memory and slower on modern GPUs

**Solution**: Add mixed precision support with autocast

```python
class TorchSinkhornHessian:
    def __init__(
        self,
        svd_thr: float,
        *,
        dtype: torch.dtype = torch.float64,
        use_amp: bool = False,  # NEW: Automatic mixed precision
        amp_dtype: torch.dtype = torch.float16,  # or torch.bfloat16
        ...
    ):
        self.dtype = dtype
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        # ...

    def solve_ott(self, x, y, mu, nu, epsilon, threshold):
        if self.use_amp:
            with torch.autocast(device_type='cuda', dtype=self.amp_dtype):
                return self._solve_ott_impl(x, y, mu, nu, epsilon, threshold)
        else:
            return self._solve_ott_impl(x, y, mu, nu, epsilon, threshold)
```

**Benefits**:
- ✅ 2x less memory (FP16 vs FP64)
- ✅ 2-3x faster on modern GPUs (Tensor Cores)
- ✅ Maintains accuracy with careful scaling

**Risks**:
- ⚠️ May need gradient scaling for stability
- ⚠️ Sinkhorn can be numerically sensitive
- ⚠️ Requires extensive testing

**File**: `torch_sinkhorn_hessian.py`, lines 271-310

**Effort**: 4 hours (implement, test numerical stability)

**Risk**: Medium (numerical stability concerns)

---

### 2.3 Optimize Einsum Operations

**Problem**: Some einsums could be replaced with faster operations

**Solution**: Replace with batched matmul where possible

**Example 1**: Line 601
```python
# Current (einsum)
Hessian_1 = torch.einsum('skd,sjt->kdjt', R, HdagR) / epsilon

# Optimized (batched matmul)
# R: (nm, m, d), HdagR: (nm, m, d)
# We want: (k, d, j, t) where k,j index points and d,t index dimensions
R_reshaped = R.reshape(n+m, m, d, 1)  # (nm, m, d, 1)
HdagR_reshaped = HdagR.reshape(n+m, m, 1, d)  # (nm, m, 1, d)
Hessian_1 = torch.sum(R_reshaped * HdagR_reshaped, dim=1) / epsilon  # (nm, d, d)
# Then reshape to (k, d, j, t)
```

**Note**: Profile first! Modern PyTorch einsum is often already optimal.

**File**: `torch_sinkhorn_hessian.py`, lines 601, 612, 640-641

**Effort**: 4 hours (benchmark each einsum, replace if beneficial)

**Risk**: Low (fallback to einsum if slower)

---

## Phase 3: Algorithm Improvements (Medium Priority)

### 3.1 Improve Conjugate Gradient Solver

**Problem**: Basic CG implementation without advanced features

**Solution**: Add warm-start and adaptive preconditioning

```python
def _conjugate_gradient(
    self,
    matvec,
    b: torch.Tensor,
    max_iter: int = 100,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    preconditioner=None,
    x0: Optional[torch.Tensor] = None,  # NEW: warm-start
    adaptive_precond: bool = False,  # NEW: adaptive preconditioning
    return_info: bool = False,
):
    """Improved CG with warm-start and adaptive preconditioning."""
    # Use warm-start if provided
    x = x0.clone() if x0 is not None else torch.zeros_like(b)
    r = b - matvec(x) if x0 is not None else b.clone()

    # ... rest of CG

    if adaptive_precond and preconditioner is not None:
        # Adjust preconditioner based on convergence rate
        if i > 10 and residual_norm / b_norm > 0.5:
            # Convergence is slow, strengthen preconditioner
            # (Implementation depends on preconditioner type)
            pass

    # ... continue CG
```

**Warm-start benefits**:
- ✅ Reuse solution from previous HVP call
- ✅ Useful in Newton's method (successive HVPs are similar)
- ✅ Can reduce iterations by 50%

**File**: `torch_sinkhorn_hessian.py`, lines 1039-1121

**Effort**: 3 hours

**Risk**: Low (optional enhancement)

---

### 3.2 Vectorized Convergence Checking

**Problem**: Checking convergence every iteration adds overhead

**Solution**: Check every N iterations (already partially done in compilable version)

```python
def _sinkhorn_adaptive_check(
    ...,
    check_interval: int = 10,  # Check every 10 iterations
):
    """Sinkhorn with adaptive convergence checking."""
    for iterations in range(1, max_iterations + 1):
        # ... update f and g

        # Only check convergence every check_interval iterations
        if iterations % check_interval == 0:
            residual = torch.max(torch.abs(f - f_prev))
            if residual.item() <= epsilon * threshold:
                break

        # Store f_prev every check_interval iterations
        if iterations % check_interval == 0:
            f_prev = f
```

**Benefits**:
- ✅ Reduces `.item()` calls (GPU-CPU sync)
- ✅ 10-20% speedup for small epsilon (many iterations)

**File**: `torch_sinkhorn_hessian.py`, lines 102-116

**Effort**: 1 hour

**Risk**: Low (standard practice)

---

### 3.3 Parameterize Cost Function

**Problem**: Only squared Euclidean cost supported

**Solution**: Allow custom cost functions

```python
class TorchSinkhornHessian:
    def __init__(
        self,
        svd_thr: float,
        *,
        cost_fn: Optional[Callable] = None,  # NEW: Custom cost function
        cost_grad_fn: Optional[Callable] = None,  # NEW: Cost gradient
        cost_hess_fn: Optional[Callable] = None,  # NEW: Cost Hessian
        ...
    ):
        self.cost_fn = cost_fn or self._default_cost_fn
        self.cost_grad_fn = cost_grad_fn or self._default_cost_grad_fn
        self.cost_hess_fn = cost_hess_fn or self._default_cost_hess_fn

    @staticmethod
    def _default_cost_fn(x, y):
        """Squared Euclidean cost."""
        diff = x[:, None, :] - y[None, :, :]
        return torch.sum(diff * diff, dim=-1)

    @staticmethod
    def _default_cost_grad_fn(x, y):
        """Gradient of squared Euclidean cost w.r.t. x."""
        return 2 * (x[:, None, :] - y[None, :, :])

    @staticmethod
    def _default_cost_hess_fn(x, y):
        """Hessian of squared Euclidean cost (constant = 2)."""
        return 2.0
```

**Benefits**:
- ✅ Supports other costs (e.g., p-Wasserstein, geodesic)
- ✅ More flexible research tool
- ✅ Better aligns with OTT-JAX design

**File**: `torch_sinkhorn_hessian.py`, lines 67-75, 545-560, 607-608

**Effort**: 6 hours (refactor all cost usages)

**Risk**: Medium (need to update all Hessian computations)

---

## Phase 4: Code Quality Improvements (Low Priority)

### 4.1 Extract Helper Functions

**Problem**: Code duplication in potentials reconstruction

**Solution**: Create helper functions

```python
def _reconstruct_potentials_from_plan(
    plan: torch.Tensor,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct dual potentials from transport plan.

    Used when potentials are not available from solver.
    """
    f = epsilon * torch.log(plan.sum(dim=1) + torch.finfo(plan.dtype).tiny)
    g = epsilon * torch.log(plan.sum(dim=0) + torch.finfo(plan.dtype).tiny)
    return f, g

# Use in lines 363-369, 705-706
if ot.f is None:
    f, g = _reconstruct_potentials_from_plan(ot.matrix, epsilon)
else:
    f, g = ot.f, ot.g
```

**File**: `torch_sinkhorn_hessian.py`, various locations

**Effort**: 2 hours

**Risk**: None

---

### 4.2 Replace Magic Numbers with Constants

**Problem**: Hard-coded values throughout (1e-300, 1e-8, 10000, etc.)

**Solution**: Define module-level constants

```python
# At top of file
_DEFAULT_LOG_EPSILON = None  # Computed per dtype
_DEFAULT_BALANCE_TOL = 1e-8
_DEFAULT_BALANCE_MAX_ITER = 500
_COMPILED_MAX_ITERS = 10000

def _get_log_epsilon(dtype: torch.dtype) -> float:
    """Get dtype-appropriate epsilon for log protection."""
    return float(torch.finfo(dtype).tiny)

# Usage
log_mu = torch.log(mu + _get_log_epsilon(mu.dtype))
```

**File**: `torch_sinkhorn_hessian.py`, throughout

**Effort**: 2 hours

**Risk**: None

---

### 4.3 Add Input Validation

**Problem**: No shape or marginal validation

**Solution**: Add validation in `solve_ott()`

```python
def solve_ott(self, x, y, mu, nv, epsilon, threshold):
    """Solve OT with input validation."""
    x_t, y_t, mu_t, nv_t, eps = self._prepare_inputs(x, y, mu, nv, epsilon)

    # Validate shapes
    n, d = x_t.shape
    m, d2 = y_t.shape
    if d != d2:
        raise ValueError(f"Dimension mismatch: x has {d} dims, y has {d2} dims")

    if len(mu_t) != n:
        raise ValueError(f"mu length ({len(mu_t)}) must match x rows ({n})")

    if len(nv_t) != m:
        raise ValueError(f"nu length ({len(nv_t)}) must match y rows ({m})")

    # Validate marginals
    mu_sum = mu_t.sum().item()
    nv_sum = nv_t.sum().item()
    if abs(mu_sum - nv_sum) > 1e-6:
        warnings.warn(
            f"Marginals not balanced: mu sums to {mu_sum:.6f}, "
            f"nu sums to {nv_sum:.6f}. Results may be incorrect.",
            RuntimeWarning
        )

    # ... rest of solve_ott
```

**File**: `torch_sinkhorn_hessian.py`, lines 446-490

**Effort**: 2 hours

**Risk**: None

---

## Phase 5: Advanced Optimizations (Research)

### 5.1 Multi-GPU Support

**Solution**: Parallelize HVP computation across GPUs

```python
def hessian_vector_product_multi_gpu(
    self,
    ot: TorchOTResult,
    directions: List[torch.Tensor],  # Multiple directions
    devices: List[torch.device],  # Multiple GPUs
    **kwargs
):
    """Compute multiple HVPs in parallel across GPUs."""
    import torch.multiprocessing as mp

    # Distribute directions to GPUs
    n_gpus = len(devices)
    chunk_size = (len(directions) + n_gpus - 1) // n_gpus

    results = []
    for i, device in enumerate(devices):
        chunk = directions[i*chunk_size:(i+1)*chunk_size]
        # Move ot and chunk to device
        # Compute HVPs in parallel
        # ...

    return results
```

**Effort**: 8+ hours

**Risk**: High (complex, may not be worth it for typical use cases)

---

### 5.2 Custom CUDA Kernels

**Problem**: PyTorch operations have kernel launch overhead

**Solution**: Write custom CUDA kernel for Sinkhorn update

```cuda
// Pseudo-code for fused Sinkhorn update kernel
__global__ void fused_sinkhorn_update_kernel(
    float* f, float* g,
    const float* cost_matrix,
    const float* log_mu, const float* log_nu,
    float epsilon,
    int n, int m
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        // Compute f[i] update with logsumexp
        float max_val = -INFINITY;
        for (int j = 0; j < m; j++) {
            float val = (g[j] - cost_matrix[i*m + j]) / epsilon;
            max_val = fmaxf(max_val, val);
        }

        float sum = 0.0f;
        for (int j = 0; j < m; j++) {
            float val = (g[j] - cost_matrix[i*m + j]) / epsilon;
            sum += expf(val - max_val);
        }

        f[i] = epsilon * log_mu[i] - epsilon * (max_val + logf(sum));
    }

    // Similar for g update
}
```

**Benefits**:
- ✅ Eliminates kernel launch overhead
- ✅ 2-5x faster than PyTorch ops
- ✅ Better memory coalescing

**Effort**: 20+ hours (write kernel, test, package)

**Risk**: High (maintenance burden, platform-specific)

**Recommendation**: Only pursue if Phase 1-3 don't achieve targets

---

## Implementation Roadmap

### Sprint 1 (Week 1): Critical Fixes
- [ ] **1.1** Analytical gradient (1 day)
- [ ] **1.3** Cache cost matrix (0.5 day)
- [ ] **1.2** Optimize Sinkhorn (2 days)
- [ ] Test and validate (1.5 days)

**Expected improvement**: 50-100x gradient speedup, 2-3x solver speedup

### Sprint 2 (Week 2): Memory & Algorithms
- [ ] **1.4** Optimize transport functions (2 days)
- [ ] **2.1** Gradient checkpointing (0.5 day)
- [ ] **3.1** Improve CG solver (1 day)
- [ ] **3.2** Adaptive convergence checking (0.5 day)
- [ ] Test and benchmark (1 day)

**Expected improvement**: 50% memory reduction, 20% HVP speedup

### Sprint 3 (Week 3): Mixed Precision & Polish
- [ ] **2.2** Mixed precision support (1 day)
- [ ] **4.1-4.3** Code quality improvements (2 days)
- [ ] Comprehensive benchmarking (1 day)
- [ ] Documentation updates (1 day)

**Expected improvement**: 2x memory reduction (FP16), better code maintainability

### Sprint 4 (Optional): Advanced Features
- [ ] **3.3** Parameterizable cost functions (1.5 days)
- [ ] **2.3** Einsum optimizations (1 day)
- [ ] **5.1** Multi-GPU support (2 days)

---

## Success Metrics

### Performance Targets

| Metric | Current | Target | How to Measure |
|--------|---------|--------|----------------|
| Solve time (n=256) | 10.67s | <1s | `benchmark_hessian.py` |
| Gradient time | 99.73s | <1s | `test_jax_torch_equivalence.py` |
| Gradient memory | 10,566 MB | <100 MB | `torch.cuda.max_memory_allocated()` |
| HVP time | 0.03s | <0.05s | Maintain performance |
| Accuracy vs JAX | 3.34e-04 | <1e-03 | All tests pass |

### Testing Requirements

For each optimization:
1. ✅ **Correctness**: `pytest tests/test_torch_hessian.py`
2. ✅ **Equivalence**: `python test_jax_torch_equivalence.py`
3. ✅ **Performance**: `python benchmark_hessian.py`
4. ✅ **Memory**: Profile with `torch.cuda.memory_stats()`

---

## Risk Mitigation

### High-Risk Items

1. **Mixed precision (2.2)**: May break numerical stability
   - **Mitigation**: Extensive testing, optional feature flag

2. **Lazy transport functions (1.4)**: LSE with mixed signs is tricky
   - **Mitigation**: Implement both lazy and checkpointed versions, choose safer one

3. **Custom CUDA kernels (5.2)**: High maintenance burden
   - **Mitigation**: Only pursue if PyTorch optimizations insufficient

### Testing Strategy

1. **Unit tests**: Test each optimized function independently
2. **Integration tests**: Run full pipeline with optimizations
3. **Regression tests**: Ensure accuracy doesn't degrade
4. **Performance tests**: Benchmark before/after each change

---

## Alternative Approaches

### Option A: Just Use GeomLoss Backend

**Pros**:
- ✅ Already 152x faster
- ✅ Zero development effort
- ✅ Battle-tested code

**Cons**:
- ❌ External dependency
- ❌ Less control over numerical behavior
- ❌ Doesn't teach us how to optimize PyTorch

**Recommendation**: Use GeomLoss for production, optimize native for learning/research

### Option B: Use OTT-JAX via torch.utils.dlpack

**Pros**:
- ✅ Leverage JAX's optimizations
- ✅ Guaranteed compatibility

**Cons**:
- ❌ Overhead of JAX <-> PyTorch conversion
- ❌ Complicates deployment
- ❌ Requires JAX installation

**Recommendation**: Not worth the complexity

---

## Conclusion

This optimization plan targets **100x speedup** and **100x memory reduction** through:

1. **Analytical gradients**: Eliminate expensive autograd path
2. **Fused kernels**: Reduce kernel launch overhead
3. **Caching**: Avoid redundant computations
4. **Checkpointing**: Trade compute for memory

**Priority**: Focus on Phase 1 (critical fixes) first, then Phase 2-3 as time permits.

**Timeline**: 3 weeks for core optimizations, 1 week for advanced features

**Expected outcome**: Native PyTorch implementation matching GeomLoss/JAX performance while maintaining code clarity and numerical accuracy.
