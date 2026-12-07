import torch
from torch import distributed as dist
from torch.distributed.nn import ReduceOp
from torch.distributed.nn import all_reduce as functional_all_reduce

from .base import UnivariateTest

_METAL_SHADER_CACHE: dict[int, object] = {}


def _get_metal_epps_pulley_lib(num_pos_points: int):
    lib = _METAL_SHADER_CACHE.get(num_pos_points)
    if lib is not None:
        return lib

    src = f"""
#include <metal_stdlib>
using namespace metal;

kernel void epps_pulley_fwd(
    device const float* x [[buffer(0)]],
    device const float* phi [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* out_stat [[buffer(3)]],
    device float* out_a [[buffer(4)]],
    device float* out_b [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant float& dt [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {{
    constexpr uint M = {num_pos_points};
    uint v = gid / K;
    uint k = gid % K;
    uint base_v = v * N * K + k;

    float sc[M];
    float ss[M];
    for (uint m = 0; m < M; ++m) {{
        sc[m] = 0.0f;
        ss[m] = 0.0f;
    }}

    for (uint n = tid; n < N; n += tg_size) {{
        float theta = dt * x[base_v + n * K];
        float c1 = cos(theta);
        float s1 = sin(theta);
        float two_c1 = 2.0f * c1;
        float cm_prev = 1.0f;
        float sm_prev = 0.0f;
        float cm = c1;
        float sm = s1;
        sc[0] += cm;
        ss[0] += sm;
        for (uint m = 1; m < M; ++m) {{
            float cn = fma(two_c1, cm, -cm_prev);
            float sn = fma(two_c1, sm, -sm_prev);
            cm_prev = cm;
            sm_prev = sm;
            cm = cn;
            sm = sn;
            sc[m] += cm;
            ss[m] += sm;
        }}
    }}

    threadgroup float smem_c[64];
    threadgroup float smem_s[64];

    float stat_acc = 0.0f;
    float inv_N = 1.0f / float(N);
    uint ab_base = gid * M;

    for (uint m = 0; m < M; ++m) {{
        smem_c[tid] = sc[m];
        smem_s[tid] = ss[m];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {{
            if (tid < stride) {{
                smem_c[tid] += smem_c[tid + stride];
                smem_s[tid] += smem_s[tid + stride];
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (tid == 0) {{
            float cm = smem_c[0] * inv_N;
            float sm = smem_s[0] * inv_N;
            float diff_c = cm - phi[m];
            float w = weights[m];
            stat_acc += (diff_c * diff_c + sm * sm) * w;
            float tm = float(m + 1) * dt;
            float coeff = 2.0f * w * tm;
            out_a[ab_base + m] = coeff * diff_c;
            out_b[ab_base + m] = coeff * sm;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (tid == 0) {{
        out_stat[gid] = stat_acc * float(N);
    }}
}}

kernel void epps_pulley_bwd(
    device const float* x [[buffer(0)]],
    device const float* a_buf [[buffer(1)]],
    device const float* b_buf [[buffer(2)]],
    device const float* grad_out [[buffer(3)]],
    device float* grad_x [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant float& dt [[buffer(7)]],
    uint idx [[thread_position_in_grid]]
) {{
    constexpr uint M = {num_pos_points};
    uint k = idx % K;
    uint tmp = idx / K;
    uint v = tmp / N;
    uint vk = v * K + k;
    uint ab_base = vk * M;

    float theta = dt * x[idx];
    float c1 = cos(theta);
    float s1 = sin(theta);
    float two_c1 = 2.0f * c1;

    float cm_prev = 1.0f;
    float sm_prev = 0.0f;
    float cm = c1;
    float sm = s1;

    float acc = -a_buf[ab_base] * sm + b_buf[ab_base] * cm;
    for (uint m = 1; m < M; ++m) {{
        float cn = fma(two_c1, cm, -cm_prev);
        float sn = fma(two_c1, sm, -sm_prev);
        cm_prev = cm;
        sm_prev = sm;
        cm = cn;
        sm = sn;
        acc = fma(-a_buf[ab_base + m], sm, acc);
        acc = fma(b_buf[ab_base + m], cm, acc);
    }}

    grad_x[idx] = grad_out[vk] * acc;
}}
"""
    lib = torch.mps.compile_shader(src)
    _METAL_SHADER_CACHE[num_pos_points] = lib
    return lib


class _MetalEppsPulleyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi_pos, weights_pos, dt: float, lib):
        x_c = x.contiguous()
        orig_shape = x_c.shape
        N, K = orig_shape[-2], orig_shape[-1]
        V = x_c.numel() // (N * K)
        M = phi_pos.numel()
        out_stat = torch.empty((V, K), device=x_c.device, dtype=torch.float32)
        out_a = torch.empty((V, K, M), device=x_c.device, dtype=torch.float32)
        out_b = torch.empty((V, K, M), device=x_c.device, dtype=torch.float32)
        tg = 64
        lib.epps_pulley_fwd(
            x_c,
            phi_pos,
            weights_pos,
            out_stat,
            out_a,
            out_b,
            N,
            K,
            dt,
            threads=V * K * tg,
            group_size=tg,
        )
        ctx.save_for_backward(x_c, out_a, out_b)
        ctx.meta = (N, K, dt, lib, orig_shape)
        return out_stat.view(*orig_shape[:-2], K)

    @staticmethod
    def backward(ctx, grad_out):
        x_c, out_a, out_b = ctx.saved_tensors
        N, K, dt, lib, orig_shape = ctx.meta
        go = grad_out.contiguous()
        grad_x = torch.empty_like(x_c)
        lib.epps_pulley_bwd(
            x_c,
            out_a,
            out_b,
            go,
            grad_x,
            N,
            K,
            dt,
            threads=x_c.numel(),
            group_size=256,
        )
        return grad_x.view(orig_shape), None, None, None, None


def all_reduce(x, op="AVG"):
    if dist.is_available() and dist.is_initialized():
        op = ReduceOp.__dict__[op.upper()]
        return functional_all_reduce(x, op)
    else:
        return x


class EppsPulley(UnivariateTest):
    """
    Fast Epps-Pulley two-sample test statistic for univariate distributions.

    This implementation uses numerical integration over the characteristic function
    to compute a goodness-of-fit test statistic. The test compares the empirical
    characteristic function against a standard normal distribution.

    The statistic is computed as:
        T = N * ∫ |φ_empirical(t) - φ_normal(t)|² w(t) dt

    where φ_empirical is the empirical characteristic function, φ_normal is the
    standard normal characteristic function, and w(t) is an integration weight.

    Args:
        t_max (float, optional): Maximum integration point for linear spacing methods.
            Only used for 'trapezoid' and 'simpson' integration. Default: 3.
        n_points (int, optional): Number of integration points. Must be odd for
            'simpson' integration. For 'gauss-hermite', this determines the number
            of positive nodes. Default: 17.
        integration (str, optional): Integration method to use. One of:
            - 'trapezoid': Trapezoidal rule with linear spacing over [0, t_max]
            Default: 'trapezoid'.

    Attributes:
        t (torch.Tensor): Integration points (positive half, including 0).
        weights (torch.Tensor): Precomputed integration weights incorporating
            symmetry and φ(t) = exp(-t²/2).
        phi (torch.Tensor): Precomputed φ(t) = exp(-t²/2) values.
        integration (str): Selected integration method.
        n_points (int): Number of integration points.

    Notes:
        - The implementation exploits symmetry: only t ≥ 0 are computed, and
          contributions from -t are implicitly added via doubled weights.
        - For 'gauss-hermite', nodes and weights are adapted from the standard
          Gauss-Hermite quadrature to integrate against exp(-t²).
        - Supports distributed training via all_reduce operations.

    Example:
        >>> test = EppsPulley(t_max=5.0, n_points=21, integration='simpson')
        >>> samples = torch.randn(1000)  # Standard normal samples
        >>> statistic = test(samples)
        >>> print(f"Test statistic: {statistic.item():.4f}")
    """

    def __init__(
        self, t_max: float = 3, n_points: int = 17, integration: str = "trapezoid"
    ):
        super().__init__()
        assert n_points % 2 == 1
        self.integration = integration
        self.n_points = n_points
        self.dt = float(t_max) / (n_points - 1)

        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        self.register_buffer("t", t)
        dt = self.dt
        weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        self.register_buffer("phi", self.t.square().mul_(0.5).neg_().exp_())
        self.register_buffer("weights", weights * self.phi)
        self.register_buffer("phi_pos", self.phi[1:].contiguous())
        self.register_buffer("weights_pos", self.weights[1:].contiguous())

    def forward(self, x):
        is_dist = dist.is_available() and dist.is_initialized()
        if (
            x.device.type == "mps"
            and x.dtype == torch.float32
            and not is_dist
            and self.integration == "trapezoid"
            and 1 <= self.n_points - 1 <= 32
            and hasattr(torch.mps, "compile_shader")
            and x.ndim >= 2
        ):
            lib = _get_metal_epps_pulley_lib(self.n_points - 1)
            return _MetalEppsPulleyFn.apply(
                x, self.phi_pos, self.weights_pos, self.dt, lib
            )

        N = x.size(-2)
        x_t = x.unsqueeze(-1) * self.t
        cos_vals = torch.cos(x_t)
        sin_vals = torch.sin(x_t)

        cos_mean = cos_vals.mean(-3)
        sin_mean = sin_vals.mean(-3)

        cos_mean = all_reduce(cos_mean)
        sin_mean = all_reduce(sin_mean)

        err = (cos_mean - self.phi).square() + sin_mean.square()

        return (err @ self.weights) * N * self.world_size


class DeprecatedEppsPulley(UnivariateTest):
    """
    PyTorch implementation of the Epps-Pulley test for univariate normality
    based on empirical characteristic function.
    """

    def __init__(self, t_range=(-3, 3), n_points=10, weight_type="gaussian"):
        """
        Parameters:
        -----------
        t_range : tuple
            Range of t values for integration
        n_points : int
            Number of points for numerical integration
        weight_type : str
            Type of weight function ('gaussian' or 'uniform')
        """
        super().__init__()
        self.t_range = t_range
        self.n_points = n_points
        self.weight_type = weight_type

    def empirical_cf(self, x, t):
        """
        Compute empirical characteristic function φ̂(t) = (1/n)∑ e^(itX_j)

        Parameters:
        -----------
        x : torch.Tensor, shape (n,)
            Sample data
        t : torch.Tensor, shape (m,)
            Points where to evaluate CF

        Returns:
        --------
        torch.Tensor, shape (m,)
            Empirical characteristic function values
        """
        # Reshape for broadcasting: x (n,1), t (1,m)
        x_expanded = x.unsqueeze(1)  # (n, 1, *)
        t_expanded = t.unsqueeze(0)  # (1, m)
        extra_dims = x.ndim - 1
        for _ in range(extra_dims):
            t_expanded = t_expanded.unsqueeze(-1)

        # Compute e^(itX_j) for all i,j
        # Real part: cos(tX), Imaginary part: sin(tX)
        real_part = torch.cos(t_expanded * x_expanded)  # (n, m, *)
        imag_part = torch.sin(t_expanded * x_expanded)  # (n, m, *)

        # Average over samples
        # TODO: handle DDP here for gather_all
        empirical_real = torch.mean(real_part, dim=0)  # (m, *)
        empirical_imag = torch.mean(imag_part, dim=0)  # (m, *)

        return torch.complex(empirical_real.float(), empirical_imag.float())

    def normal_cf(self, t, mu, sigma):
        """
        Theoretical characteristic function for normal distribution
        φ_N(t) = exp(iμt - σ²t²/2)

        Parameters:
        -----------
        t : torch.Tensor
            Points where to evaluate CF
        mu : float
            Mean parameter
        sigma : float
            Standard deviation parameter

        Returns:
        --------
        torch.Tensor
            Normal characteristic function values
        """
        # exp(iμt - σ²t²/2) = exp(-σ²t²/2) * exp(iμt)
        magnitude = torch.exp(-0.5 * sigma**2 * t**2)
        phase = mu * t

        real_part = magnitude * torch.cos(phase)
        imag_part = magnitude * torch.sin(phase)

        return torch.complex(real_part.float(), imag_part.float())

    def weight_function(self, t):
        """
        Weight function for integration

        Parameters:
        -----------
        t : torch.Tensor
            Points where to evaluate weight

        Returns:
        --------
        torch.Tensor
            Weight values
        """
        if self.weight_type == "gaussian":
            return torch.exp(-(t**2) / 2)
        elif self.weight_type == "uniform":
            return torch.ones_like(t)
        else:
            raise ValueError(f"Unknown weight type: {self.weight_type}")

    def forward(self, x):
        """
        Compute Epps-Pulley test statistic

        Parameters:
        -----------
        x : torch.Tensor, shape (n,)
            Sample data

        Returns:
        --------
        float
            Test statistic value
        """
        device = x.device

        with torch.no_grad():
            # Create integration points
            t_min, t_max = self.t_range
            t = torch.linspace(t_min, t_max, self.n_points, device=device)

            # Compute theoretical characteristic functions
            phi_normal = self.normal_cf(t, mu=0.0, sigma=1.0)  # Standard normal
            # Get weight function
            weights = self.weight_function(t)
            # unsqueeze
            for _ in range(x.ndim - 1):
                phi_normal = phi_normal.unsqueeze(-1)
                weights = weights.unsqueeze(-1)

        # Compute empirical characteristic functions
        phi_emp = self.empirical_cf(x, t)

        # Compute squared difference
        diff = phi_emp - phi_normal
        squared_diff = torch.real(diff * torch.conj(diff))  # |φ̂ - φ_N|²

        # Apply weight function and integrate (trapezoidal rule)
        integrand = squared_diff * weights
        integral = torch.trapz(integrand, t, dim=0)

        # Test statistic (without n* scaling)
        test_stat = integral

        return test_stat
