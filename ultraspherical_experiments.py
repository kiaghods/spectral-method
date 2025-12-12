import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

from numpy.linalg import solve, cond
from scipy.special import airy
from scipy.fft import dct
from numpy.polynomial.chebyshev import chebval

FIGDIR = "figs"
DATADIR = "data" 


# -----------------------------
# Chebyshev utilities
# -----------------------------
def cheb_points(n: int) -> np.ndarray:
    """
    Chebyshev points x_j = cos(pi*j/(n-1)), j=0..n-1 on [-1,1]
    (n points, degree up to n-1).
    """
    j = np.arange(n)
    return np.cos(np.pi * j / (n - 1))


def cheb_coeffs_from_values(v: np.ndarray) -> np.ndarray:
    """
    Given values v at Chebyshev points x_j = cos(pi*j/(n-1)),
    return Chebyshev coefficients a_k (k=0..n-1) for truncated series.

    Uses DCT-I with standard endpoint scaling.
    """
    n = len(v)
    N = n - 1
    c = dct(v, type=1) / N
    c[0] *= 0.5
    c[-1] *= 0.5
    return c


def cheb_coeffs_from_fun(fun, n: int) -> np.ndarray:
    x = cheb_points(n)
    v = fun(x)
    return cheb_coeffs_from_values(v)


# -----------------------------
# Ultraspherical operators
# -----------------------------
def S0(n: int) -> np.ndarray:
    """
    Conversion S_0: Chebyshev (T) -> C^{(1)} (=U) coefficients.
    Matrix (n x n), banded with main diag + 2-superdiag.

    Matches the paper's S_0 structure.
    """
    S = np.zeros((n, n))
    # main diagonal
    S[0, 0] = 1.0
    for i in range(1, n):
        S[i, i] = 0.5
    # 2-superdiagonal
    for i in range(0, n - 2):
        S[i, i + 2] = -0.5
    return S


def S_lambda(n: int, lam: int) -> np.ndarray:
    """
    Conversion S_lam for lam >= 1:
    C^{(lam)} -> C^{(lam+1)} coefficients.

    Matrix matches the displayed form in Olver-Townsend:
      row0: [1, 0, -lam/(lam+2), 0, ...]
      row i>=1: diag lam/(lam+i), 2-superdiag -lam/(lam+i+2)
    """
    if lam < 1:
        raise ValueError("lam must be >= 1. Use S0 for lam=0.")
    S = np.zeros((n, n))
    S[0, 0] = 1.0
    if n >= 3:
        S[0, 2] = -lam / (lam + 2.0)

    for i in range(1, n):
        S[i, i] = lam / (lam + i)
        if i + 2 < n:
            S[i, i + 2] = -lam / (lam + i + 2.0)
    return S


def S_chain_cheb_to_C(n: int, target_lam: int) -> np.ndarray:
    """
    Build conversion matrix from Chebyshev coefficients to C^{(target_lam)} coefficients:
      C^{(0)}(=T) -> C^{(1)} -> ... -> C^{(target_lam)}.

    For target_lam = 0, returns I.
    For target_lam = 1, returns S0.
    For target_lam = 2, returns S1 @ S0, etc.
    """
    if target_lam == 0:
        return np.eye(n)
    M = S0(n)
    for lam in range(1, target_lam):
        M = S_lambda(n, lam) @ M
    return M


def D_k(n: int, k: int) -> np.ndarray:
    """
    k-th derivative operator mapping Chebyshev coefficients to C^{(k)} coefficients.
    
    From Olver-Townsend (2.5): D_k has entries on the k-th super-diagonal:
      D_k[i, i+k] = 2^{k-1} * (k-1)! * (i + k)   for i = 0, ..., n-1-k
    
    This maps: (D_k u)_i = coefficient of C_i^{(k)} in the k-th derivative of u
    where u has Chebyshev coefficients u_0, u_1, ...
    
    The k-th derivative of T_{i+k} contributes to C_i^{(k)}.
    """
    if k < 0:
        raise ValueError("k must be nonnegative")
    if k == 0:
        return np.eye(n)

    D = np.zeros((n, n))
    scale = (2.0 ** (k - 1)) * float(math.factorial(k - 1))
    for i in range(n - k):
        # D_k[i, i+k] = scale * (i + k)
        D[i, i + k] = scale * float(i + k)
    return D


# -----------------------------
# Multiplication operators
# -----------------------------
def M0_from_cheb_coeffs(a: np.ndarray, n: int, m: int | None = None) -> np.ndarray:
    """
    Build Chebyshev multiplication operator M0[a] (n x n)
    using the Toeplitz + (almost) Hankel form.

    We truncate 'a' to m modes if m is provided.
    """
    if m is None:
        m = min(len(a), n)
    a_trunc = np.zeros(n)
    a_trunc[: min(m, len(a))] = a[: min(m, len(a))]

    # Toeplitz part: symmetric with diag 2*a0, and kth off-diagonal = a_k
    T = np.zeros((n, n))
    a0 = a_trunc[0]
    np.fill_diagonal(T, 2.0 * a0)
    for k in range(1, n):
        val = a_trunc[k]
        if val == 0:
            continue
        i = np.arange(n - k)
        T[i + k, i] = val
        T[i, i + k] = val

    # Almost Hankel part: first row all zeros, H[i,j] = a_{i+j} for i>=1
    H = np.zeros((n, n))
    for i in range(1, n):
        for j in range(0, n):
            idx = i + j
            if idx < n:
                H[i, j] = a_trunc[idx]

    return 0.5 * (T + H)


def M_lambda_from_fun(fun, n: int, lam: int, m: int | None = None) -> np.ndarray:
    """
    Build multiplication operator in C^{(lam)} coefficient space:
      M_lam[a] : C^{(lam)} coeffs -> C^{(lam)} coeffs

    We do this by:
      - building M0[a] in Chebyshev coefficient space from truncated Cheb coeffs of a
      - converting C^{(lam)} <-> Chebyshev via conversion chains (dense prototype)

    Specifically:
      a*u in C^{(lam)}  ==  (Cheb->C^{(lam)}) * M0[a] * (C^{(lam)}->Cheb)

    This is accurate as a function-space operation at the truncation scale,
    and is enough to reproduce the paper's examples.
    """
    a_cheb = cheb_coeffs_from_fun(fun, n)
    M0a = M0_from_cheb_coeffs(a_cheb, n, m=m)

    C_cheb_to_lam = S_chain_cheb_to_C(n, lam)
    # Invert the conversion to map C^{(lam)} coeffs back to Cheb coeffs
    C_lam_to_cheb = solve(C_cheb_to_lam, np.eye(n))

    return C_cheb_to_lam @ M0a @ C_lam_to_cheb


# -----------------------------
# BVP assembly: 2nd order
# -----------------------------
def dirichlet_rows(n: int):
    """
    Rows (1 x n) for u(1) and u(-1) acting on Chebyshev coefficients:
      u(1)  = sum u_k
      u(-1) = sum (-1)^k u_k
    """
    row_p1 = np.ones(n)
    row_m1 = np.array([(-1.0) ** k for k in range(n)])
    return row_p1, row_m1


def diagonal_preconditioner_R(n: int, N: int = 2) -> np.ndarray:
    """
    Paper's diagonal preconditioner for K=N and leading coefficient 1 (or scaled out):
      R = 1/(2^{N-1}(N-1)!) * diag( 1,...,1 (N times), 1/N, 1/(N+1), 1/(N+2), ... )

    We implement the n x n truncation R_n.
    """
    base = 1.0 / ((2.0 ** (N - 1)) * float(math.factorial(N - 1)))
    d = np.ones(n)
    for i in range(N, n):
        d[i] = 1.0 / float(i)  # for N=2: entries 1/2,1/3,1/4,... at i=2,3,4,...
    return np.diag(base * d)


# =============================================================================
# Fast Almost-Banded QR Algorithm (Olver-Townsend Section 3)
# =============================================================================

class AlmostBandedMatrix:
    """
    Efficient storage for almost-banded matrices.
    
    Structure:
      - First K rows are dense (boundary condition rows)
      - Remaining rows are banded with bandwidth p (p sub/super-diagonals)
    
    During QR, fill-in occurs in a predictable triangular pattern.
    We store:
      - bc_rows: (K, n) array for dense boundary rows
      - bands: (2*p+1, n) array for banded part (diagonal storage)
      - fill: list of fill-in entries from QR process
    """
    def __init__(self, A: np.ndarray, K: int, p: int):
        """
        Initialize from dense matrix A.
        K = number of dense boundary rows
        p = half-bandwidth of banded part
        """
        self.n = A.shape[0]
        self.K = K
        self.p = p
        
        # Store boundary rows densely
        self.bc_rows = A[:K, :].copy()
        
        # Store banded part in diagonal format
        # bands[p+i-j, j] = A[i,j] for banded rows (i >= K)
        self.bands = np.zeros((2*p + 1, self.n))
        for i in range(K, self.n):
            for j in range(max(0, i-p), min(self.n, i+p+1)):
                band_idx = p + i - j
                self.bands[band_idx, j] = A[i, j]
        
        # Fill-in storage: dictionary (i,j) -> value
        # for entries outside the original band structure
        self.fill = {}
    
    def get(self, i: int, j: int) -> float:
        """Get element A[i,j]."""
        if i < self.K:
            return self.bc_rows[i, j]
        
        # Check fill-in first
        if (i, j) in self.fill:
            return self.fill[(i, j)]
        
        # Check if in band
        if abs(i - j) <= self.p:
            band_idx = self.p + i - j
            return self.bands[band_idx, j]
        
        return 0.0
    
    def set(self, i: int, j: int, val: float):
        """Set element A[i,j]."""
        if i < self.K:
            self.bc_rows[i, j] = val
            return
        
        # Check if in band
        if abs(i - j) <= self.p:
            band_idx = self.p + i - j
            self.bands[band_idx, j] = val
        else:
            # Store as fill-in
            if abs(val) > 1e-300:
                self.fill[(i, j)] = val
            elif (i, j) in self.fill:
                del self.fill[(i, j)]
    
    def to_dense(self) -> np.ndarray:
        """Convert to dense matrix (for debugging/verification)."""
        A = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                A[i, j] = self.get(i, j)
        return A


def givens_rotation(a: float, b: float) -> tuple[float, float]:
    """
    Compute Givens rotation parameters (c, s) such that:
    [c  s] [a]   [r]
    [-s c] [b] = [0]
    
    Returns (c, s) where c = cos(theta), s = sin(theta).
    """
    if abs(b) < 1e-300:
        return 1.0, 0.0
    if abs(a) < 1e-300:
        return 0.0, np.sign(b)
    
    if abs(b) > abs(a):
        tau = -a / b
        s = 1.0 / np.sqrt(1 + tau * tau)
        c = s * tau
    else:
        tau = -b / a
        c = 1.0 / np.sqrt(1 + tau * tau)
        s = c * tau
    
    return c, s


def qr_almost_banded(A: AlmostBandedMatrix, b: np.ndarray) -> tuple[AlmostBandedMatrix, np.ndarray]:
    """
    QR factorization for almost-banded matrix using Givens rotations.
    
    Transforms A to upper triangular R, applies same rotations to b.
    Returns (R, Q^T b) where R is stored in A's structure.
    
    The algorithm exploits the almost-banded structure:
    1. First eliminate subdiagonal entries in boundary rows (creates fill-in)
    2. Then eliminate subdiagonal entries in banded rows (limited fill-in)
    """
    n = A.n
    K = A.K
    p = A.p
    b = b.copy()
    
    # Column-by-column elimination
    for j in range(n - 1):
        # Determine which rows have nonzero entries in column j below diagonal
        # For boundary rows: could be any row > j
        # For banded rows: only rows in range [j+1, j+p+1] intersected with [K, n)
        
        # Start with rows that might have entries
        if j < K:
            # Still in boundary region - boundary row j might have entries below
            # eliminated by rotating with rows j+1, j+2, ..., min(n-1, j+K+p)
            row_end = min(n, j + K + p + 1)
        else:
            # In banded region - only rows j+1 to j+p+1 might have entries
            row_end = min(n, j + p + 1)
        
        for i in range(j + 1, row_end):
            a_jj = A.get(j, j)
            a_ij = A.get(i, j)
            
            if abs(a_ij) < 1e-14:
                continue
            
            c, s = givens_rotation(a_jj, a_ij)
            
            # Apply Givens rotation to rows j and i
            # Determine column range to update
            if j < K or i < K:
                # At least one row is a boundary row - update all columns
                col_start = j
                col_end = n
            else:
                # Both rows are banded - limited column range
                col_start = j
                col_end = min(n, max(j, i) + p + 1)
            
            for k in range(col_start, col_end):
                a_jk = A.get(j, k)
                a_ik = A.get(i, k)
                A.set(j, k, c * a_jk - s * a_ik)
                A.set(i, k, s * a_jk + c * a_ik)
            
            # Apply to RHS
            b_j, b_i = b[j], b[i]
            b[j] = c * b_j - s * b_i
            b[i] = s * b_j + c * b_i
    
    return A, b


def back_substitution_almost_banded(R: AlmostBandedMatrix, b: np.ndarray) -> np.ndarray:
    """
    Back substitution for upper triangular almost-banded matrix.
    
    Solves R x = b where R is upper triangular.
    Exploits the filled-in band structure for efficiency.
    """
    n = R.n
    K = R.K
    p = R.p
    x = np.zeros(n)
    
    for i in range(n - 1, -1, -1):
        # Sum over entries to the right of diagonal
        s = b[i]
        
        if i < K:
            # Boundary row - might have entries anywhere to the right
            for j in range(i + 1, n):
                s -= R.get(i, j) * x[j]
        else:
            # Banded row with possible fill-in
            # Original band extends to column i + p
            # Fill-in might extend further due to boundary row interactions
            for j in range(i + 1, n):
                r_ij = R.get(i, j)
                if abs(r_ij) > 1e-300:
                    s -= r_ij * x[j]
        
        r_ii = R.get(i, i)
        if abs(r_ii) < 1e-14:
            x[i] = 0.0  # Singular - set to zero
        else:
            x[i] = s / r_ii
    
    return x


def solve_almost_banded_qr(A_dense: np.ndarray, b: np.ndarray, K: int = 2, p: int = None) -> np.ndarray:
    """
    Solve Ax = b using almost-banded QR factorization.
    
    Args:
        A_dense: Dense matrix (will be converted to almost-banded format)
        b: Right-hand side vector
        K: Number of dense boundary rows (default 2 for 2nd order BVP)
        p: Half-bandwidth of banded part (auto-detected if None)
    
    Returns:
        Solution vector x
    """
    n = A_dense.shape[0]
    
    # Auto-detect bandwidth if not provided
    if p is None:
        p = 0
        for i in range(K, n):
            for j in range(n):
                if abs(A_dense[i, j]) > 1e-14:
                    p = max(p, abs(i - j))
        p = min(p + 2, n // 2)  # Add buffer, cap at reasonable size
    
    # Convert to almost-banded format
    A = AlmostBandedMatrix(A_dense, K, p)
    
    # QR factorization
    R, Qtb = qr_almost_banded(A, b)
    
    # Back substitution
    x = back_substitution_almost_banded(R, Qtb)
    
    return x


def solve_bvp_adaptive(
    a2_fun, a1_fun, a0_fun, f_fun,
    u_minus1: float, u_plus1: float,
    m_trunc: int = 80,
    tol: float = 1e-12,
    n_start: int = 64,
    n_max: int = 50000,
    use_preconditioner: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Adaptive solver using almost-banded QR (Olver-Townsend Section 3.4).
    
    Automatically determines optimal truncation n by monitoring the
    residual tail during incremental QR factorization.
    
    Args:
        a2_fun, a1_fun, a0_fun, f_fun: Coefficient functions
        u_minus1, u_plus1: Dirichlet boundary values
        m_trunc: Truncation for multiplication operators
        tol: Tolerance for residual tail
        n_start: Starting number of coefficients
        n_max: Maximum number of coefficients
        use_preconditioner: Whether to use diagonal preconditioner
    
    Returns:
        (u_cheb_coeffs, n_opt): Solution coefficients and optimal truncation
    """
    n = n_start
    
    while n <= n_max:
        # Assemble system
        A, b = assemble_second_order_ultraspherical(
            n, a2_fun, a1_fun, a0_fun, f_fun, m_trunc=m_trunc
        )
        
        # Add boundary conditions
        r_p1, r_m1 = dirichlet_rows(n)
        A[0, :] = r_p1
        b[0] = u_plus1
        A[1, :] = r_m1
        b[1] = u_minus1
        
        # Apply preconditioner if requested
        if use_preconditioner:
            R_diag = diagonal_preconditioner_R(n, N=2)
            A = A @ R_diag
        
        # Solve using almost-banded QR
        # Estimate bandwidth from coefficient truncation
        p = max(m_trunc + 4, 10) if m_trunc else 20
        y = solve_almost_banded_qr(A, b, K=2, p=p)
        
        if use_preconditioner:
            # Transform back: u = R y
            R_diag_vec = np.diag(R_diag)
            u = R_diag_vec * y
        else:
            u = y
        
        # Check convergence via Cauchy criterion
        # Compare with slightly larger n
        if n > n_start:
            # Compute Cauchy error
            n2 = int(1.05 * n)
            A2, b2 = assemble_second_order_ultraspherical(
                n2, a2_fun, a1_fun, a0_fun, f_fun, m_trunc=m_trunc
            )
            r_p1_2, r_m1_2 = dirichlet_rows(n2)
            A2[0, :] = r_p1_2
            b2[0] = u_plus1
            A2[1, :] = r_m1_2
            b2[1] = u_minus1
            
            if use_preconditioner:
                R_diag_2 = diagonal_preconditioner_R(n2, N=2)
                A2 = A2 @ R_diag_2
            
            p2 = max(m_trunc + 4, 10) if m_trunc else 20
            y2 = solve_almost_banded_qr(A2, b2, K=2, p=p2)
            
            if use_preconditioner:
                R_diag_vec_2 = np.diag(R_diag_2)
                u2 = R_diag_vec_2 * y2
            else:
                u2 = y2
            
            # Cauchy error
            m = min(len(u), len(u2))
            err = np.linalg.norm(u2[:m] - u[:m])
            
            if err < tol:
                return u, n
        
        # Increase n
        n = int(1.5 * n)
    
    # Return best solution found
    return u, n


def solve_dirichlet_bvp_fast(
    n: int,
    a2_fun,
    a1_fun,
    a0_fun,
    f_fun,
    u_minus1: float,
    u_plus1: float,
    m_trunc: int | None = None,
    use_preconditioner: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve 2nd-order Dirichlet BVP using fast almost-banded QR.
    
    This is the well-conditioned solver from Olver-Townsend Section 3.
    Uses boundary bordering: first 2 rows are BCs, rows 2:n are ODE.
    
    Returns:
      u_cheb_coeffs (n,),
      A (n,n) bordered system,
      b (n,)
    """
    A_ode, b_ode = assemble_second_order_ultraspherical(
        n, a2_fun, a1_fun, a0_fun, f_fun, m_trunc=m_trunc
    )
    
    # Build bordered system: BCs in rows 0-1, ODE in rows 2:n
    A = np.zeros((n, n))
    b = np.zeros(n)
    
    # Boundary conditions in first 2 rows
    r_p1, r_m1 = dirichlet_rows(n)
    A[0, :] = r_p1
    b[0] = u_plus1
    A[1, :] = r_m1
    b[1] = u_minus1
    
    # ODE equations in rows 2:n (shifted from rows 0:n-2)
    A[2:, :] = A_ode[:n-2, :]
    b[2:] = b_ode[:n-2]
    
    A_orig = A.copy()
    b_orig = b.copy()
    
    # Apply preconditioner
    if use_preconditioner:
        R_diag = diagonal_preconditioner_R(n, N=2)
        A = A @ R_diag
    
    # Estimate bandwidth
    p = max(m_trunc + 4 if m_trunc else 20, 10)
    
    # Solve using almost-banded QR
    y = solve_almost_banded_qr(A, b, K=2, p=p)
    
    if use_preconditioner:
        R_diag_vec = np.diag(R_diag)
        u = R_diag_vec * y
    else:
        u = y
    
    return u, A_orig, b_orig


def assemble_second_order_ultraspherical(
    n: int,
    a2_fun,
    a1_fun,
    a0_fun,
    f_fun,
    m_trunc: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assemble the (n x n) coefficient-space linear system A u = b for:
        a2(x) u'' + a1(x) u' + a0(x) u = f(x)
    with all interior equations expressed in C^{(2)} basis.

    We embed everything as n x n matrices (dense prototype), then you can border BCs.
    """
    # Convert RHS f from Cheb to C^(2)
    f_cheb = cheb_coeffs_from_fun(f_fun, n)
    S_to_2 = S_chain_cheb_to_C(n, 2)
    b = S_to_2 @ f_cheb

    # Derivative operators
    D1 = D_k(n, 1)  # Cheb -> C^(1)
    D2 = D_k(n, 2)  # Cheb -> C^(2)

    # Conversion C^(1) -> C^(2)
    S1 = S_lambda(n, 1)

    # Multiplication operators in relevant bases
    # a0 * u term: multiply in Cheb then convert to C^(2)
    M0_a0 = M0_from_cheb_coeffs(cheb_coeffs_from_fun(a0_fun, n), n, m=m_trunc)
    term0 = S_to_2 @ M0_a0  # (Cheb->C2) * (multiply in Cheb)

    # a1 * u' term: u' in C^(1); multiply in C^(1); convert to C^(2)
    M1_a1 = M_lambda_from_fun(a1_fun, n, lam=1, m=m_trunc)
    term1 = S1 @ (M1_a1 @ D1)

    # a2 * u'' term: u'' in C^(2); multiply in C^(2)
    M2_a2 = M_lambda_from_fun(a2_fun, n, lam=2, m=m_trunc)
    term2 = M2_a2 @ D2

    A = term2 + term1 + term0
    return A, b


def solve_dirichlet_bvp_second_order(
    n: int,
    a2_fun,
    a1_fun,
    a0_fun,
    f_fun,
    u_minus1: float,
    u_plus1: float,
    m_trunc: int | None = None,
    use_preconditioner: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve 2nd-order Dirichlet BVP in coefficient space.
    
    Uses boundary bordering: the first 2 rows are boundary conditions,
    and rows 2:n contain the ODE equations (shifted down from rows 0:n-2).

    Returns:
      u_cheb_coeffs (n,),
      A (n,n) bordered system,
      b (n,)
    """
    A_ode, b_ode = assemble_second_order_ultraspherical(
        n, a2_fun, a1_fun, a0_fun, f_fun, m_trunc=m_trunc
    )

    # Build bordered system: BCs in rows 0-1, ODE in rows 2:n
    # We shift the ODE rows down by 2 to make room for boundary conditions
    A_bc = np.zeros((n, n))
    b_bc = np.zeros(n)
    
    # Boundary conditions in first 2 rows
    r_p1, r_m1 = dirichlet_rows(n)
    A_bc[0, :] = r_p1
    b_bc[0] = u_plus1
    A_bc[1, :] = r_m1
    b_bc[1] = u_minus1
    
    # ODE equations in rows 2:n (shifted from rows 0:n-2 of the ODE system)
    A_bc[2:, :] = A_ode[:n-2, :]
    b_bc[2:] = b_ode[:n-2]

    if use_preconditioner:
        R = diagonal_preconditioner_R(n, N=2)
        # Solve (A R) y = b, then u = R y
        y = solve(A_bc @ R, b_bc)
        u = R @ y
    else:
        u = solve(A_bc, b_bc)

    return u, A_bc, b_bc


# -----------------------------
# Diagnostics / plotting
# -----------------------------
def eval_cheb_series(u_cheb: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate Chebyshev series with coefficients u_cheb at points x."""
    return chebval(x, u_cheb)


def cauchy_error_coeffs(solve_fn, n: int, factor: float = 1.01, **kwargs) -> float:
    n2 = int(np.ceil(factor * n))
    u1, _, _ = solve_fn(n=n, **kwargs)
    u2, _, _ = solve_fn(n=n2, **kwargs)
    m = min(len(u1), len(u2))
    return float(np.linalg.norm(u2[:m] - u1[:m]))


def ensure_figdir():
    os.makedirs(FIGDIR, exist_ok=True)


def ensure_datadir():
    os.makedirs(DATADIR, exist_ok=True)


def save_data(filename: str, **data):
    """Save computed data to .npz file."""
    ensure_datadir()
    filepath = os.path.join(DATADIR, filename)
    np.savez(filepath, **data)
    print(f"    Saved data to {filepath}")


def load_data(filename: str):
    """Load computed data from .npz file. Returns None if not found."""
    filepath = os.path.join(DATADIR, filename)
    if os.path.exists(filepath):
        print(f"    Loading cached data from {filepath}")
        return np.load(filepath)
    return None


# -----------------------------
# Paper experiments (matching Olver-Townsend 2013 Fig 3.1-3.3 style)
# -----------------------------
def experiment_airy(eps: float, n_sol: int = 600, m_trunc: int | None = 80, use_fast: bool = True):
    """
    Airy BVP from the paper (Olver-Townsend 2013, Fig 3.1):
      eps u'' - x u = 0
      u(±1) = Ai(±eps^{-1/3})
      exact: u(x) = Ai(x * eps^{-1/3})
    """
    ensure_figdir()

    # Scaling factor for Airy function argument
    scale = eps ** (-1.0 / 3.0)
    uL = airy(-scale)[0]  # u(-1) = Ai(-eps^{-1/3})
    uR = airy(scale)[0]   # u(+1) = Ai(+eps^{-1/3})

    def a2(x): return eps + 0.0 * x
    def a1(x): return 0.0 * x
    def a0(x): return -x
    def f(x):  return 0.0 * x

    # Solve using fast well-conditioned solver
    if use_fast:
        u_cheb, A, b = solve_dirichlet_bvp_fast(
            n=n_sol,
            a2_fun=a2,
            a1_fun=a1,
            a0_fun=a0,
            f_fun=f,
            u_minus1=uL,
            u_plus1=uR,
            m_trunc=m_trunc,
            use_preconditioner=True,
        )
    else:
        u_cheb, A, b = solve_dirichlet_bvp_second_order(
            n=n_sol,
            a2_fun=a2,
            a1_fun=a1,
            a0_fun=a0,
            f_fun=f,
            u_minus1=uL,
            u_plus1=uR,
            m_trunc=m_trunc,
            use_preconditioner=False,
        )

    # Plot solution vs exact on a fine grid
    xg = np.linspace(-1, 1, 2000)
    u_num = eval_cheb_series(u_cheb, xg)
    u_ex = airy(xg * scale)[0]

    # Figure 3.1 (left): Solution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xg, u_ex, 'k-', linewidth=1.0, label=r"Ai$(x/\varepsilon^{1/3})$")
    ax.set_xlabel(r"$x$", fontsize=12)
    ax.set_ylabel(r"$u(x)$", fontsize=12)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.6, 0.6)
    ax.set_title(rf"Airy equation, $\varepsilon = {eps:g}$", fontsize=12)
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f"airy_solution_eps{eps:g}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Cauchy error vs n (coeff space) - Figure 3.1 (right)
    # Try to load cached data first
    cache_file = f"airy_cauchy_eps{eps:g}_n{n_sol}.npz"
    cached = load_data(cache_file)
    
    if cached is not None:
        ns = cached['ns']
        errs = cached['errs']
    else:
        # Compute Cauchy errors
        def solve_wrapper(n, **kw):
            if use_fast:
                return solve_dirichlet_bvp_fast(n=n, use_preconditioner=True, **kw)
            else:
                return solve_dirichlet_bvp_second_order(n=n, use_preconditioner=False, **kw)
        
        ns = np.unique(np.geomspace(50, n_sol, 60).astype(int))
        errs = []
        for i, n in enumerate(ns):
            if i % 10 == 0:
                print(f"      Computing n={n} ({i+1}/{len(ns)})...")
            err = cauchy_error_coeffs(
                solve_fn=solve_wrapper,
                n=n,
                a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
                u_minus1=uL, u_plus1=uR,
                m_trunc=m_trunc,
            )
            errs.append(err)
        errs = np.array(errs)
        
        # Save computed data
        save_data(cache_file, ns=ns, errs=errs, eps=eps, n_sol=n_sol)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(ns, errs, 'k-', linewidth=1.0)
    ax.set_xlabel(r"$n$", fontsize=12)
    ax.set_ylabel(r"$\|u_{\lceil 1.01n \rceil} - u_n\|_2$", fontsize=12)
    ax.set_title(rf"Cauchy error, $\varepsilon = {eps:g}$", fontsize=12)
    # Set axis to match data range
    ax.set_xlim(0, max(ns) * 1.1)
    ax.set_ylim(1e-15, 1e6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f"airy_cauchy_eps{eps:g}.png"), dpi=200, bbox_inches="tight")
    plt.close()


def experiment_airy_condition_numbers(
    eps_list=(1e-9, 1e-4, 1.0),
    ns=None,
    m_trunc: int | None = 80,
):
    """
    Condition number plot for Airy system A_n (bordered) vs n (Olver-Townsend Fig 3.2).
    """
    ensure_figdir()
    
    if ns is None:
        ns = np.unique(np.geomspace(80, 2000, 12).astype(int))

    # Try to load cached data
    cache_file = f"airy_condition_nmax{max(ns)}.npz"
    cached = load_data(cache_file)
    
    if cached is not None:
        ns = cached['ns']
        all_ks = {str(e): cached[f'ks_eps{e}'] for e in eps_list}
        ks_pre = cached['ks_pre']
    else:
        all_ks = {}
        for idx, eps in enumerate(eps_list):
            print(f"      Computing condition numbers for eps={eps}...")
            scale = eps ** (-1.0 / 3.0)
            uL = airy(-scale)[0]
            uR = airy(scale)[0]

            def a2(x): return eps + 0.0 * x
            def a1(x): return 0.0 * x
            def a0(x): return -x
            def f(x):  return 0.0 * x

            ks = []
            for i, n in enumerate(ns):
                if i % 5 == 0:
                    print(f"        n={n} ({i+1}/{len(ns)})...")
                _, A, b = solve_dirichlet_bvp_second_order(
                    n=n,
                    a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
                    u_minus1=uL, u_plus1=uR,
                    m_trunc=m_trunc,
                    use_preconditioner=False,
                )
                ks.append(cond(A))
            all_ks[str(eps)] = np.array(ks)

        # Preconditioned for eps=1
        print(f"      Computing preconditioned condition numbers...")
        eps = 1.0
        scale = eps ** (-1.0 / 3.0)
        uL = airy(-scale)[0]
        uR = airy(scale)[0]

        def a2(x): return eps + 0.0 * x
        def a1(x): return 0.0 * x
        def a0(x): return -x
        def f(x):  return 0.0 * x

        ks_pre = []
        for n in ns:
            _, A, b = solve_dirichlet_bvp_second_order(
                n=n,
                a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
                u_minus1=uL, u_plus1=uR,
                m_trunc=m_trunc,
                use_preconditioner=False,
            )
            R = diagonal_preconditioner_R(n, N=2)
            ks_pre.append(cond(A @ R))
        ks_pre = np.array(ks_pre)
        
        # Save data
        save_dict = {'ns': ns, 'ks_pre': ks_pre}
        for e in eps_list:
            save_dict[f'ks_eps{e}'] = all_ks[str(e)]
        save_data(cache_file, **save_dict)

    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    markers = ['o', 's', '^']
    colors = ['C0', 'C1', 'C2']
    
    for idx, eps in enumerate(eps_list):
        ks = all_ks[str(eps)]
        ax.semilogy(ns, ks, marker=markers[idx], color=colors[idx], markersize=5, 
                  linewidth=1.0, label=rf"$\varepsilon = {eps:g}$")

    ax.semilogy(ns, ks_pre, 'k--', marker='d', markersize=5, linewidth=1.0, 
              label=r"$\varepsilon = 1$ (precond.)")

    ax.set_xlabel(r"$n$", fontsize=12)
    ax.set_ylabel(r"Condition number", fontsize=12)
    ax.set_title("Condition number vs $n$", fontsize=12)
    ax.legend(fontsize=10, loc='best')
    ax.set_xlim(0, max(ns) * 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "airy_condition_number.png"), dpi=200, bbox_inches="tight")
    plt.close()


def experiment_boundary_layer(eps: float = 1e-7, n_sol: int = 700, m_trunc: int | None = 120, use_fast: bool = True):
    """
    Boundary layer BVP from Olver-Townsend 2013, Eq (3.11), Fig 3.3:
      eps u'' - 2x(cos x - 0.8) u' + (cos x - 0.8) u = 0
      u(-1)=u(1)=1
    
    Interior layers occur at x = ±arccos(0.8) ≈ ±0.6435, width O(eps^{1/4})
    """
    ensure_figdir()

    def a2(x): return eps + 0.0 * x
    def a1(x): return -2.0 * x * (np.cos(x) - 0.8)
    def a0(x): return (np.cos(x) - 0.8)
    def f(x):  return 0.0 * x

    uL, uR = 1.0, 1.0

    # Compute solution using selected solver
    print("      Computing boundary layer solution...")
    if use_fast:
        u_cheb, A, b = solve_dirichlet_bvp_fast(
            n=n_sol,
            a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
            u_minus1=uL, u_plus1=uR,
            m_trunc=m_trunc,
            use_preconditioner=True,
        )
    else:
        u_cheb, A, b = solve_dirichlet_bvp_second_order(
            n=n_sol,
            a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
            u_minus1=uL, u_plus1=uR,
            m_trunc=m_trunc,
            use_preconditioner=True,
        )

    xg = np.linspace(-1, 1, 4000)  # More points to capture sharp layers
    u_num = eval_cheb_series(u_cheb, xg)

    # Figure 3.3 (left): Solution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xg, u_num, 'k-', linewidth=1.0)
    ax.set_xlabel(r"$x$", fontsize=12)
    ax.set_ylabel(r"$u(x)$", fontsize=12)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.2, 1.2)
    ax.set_title(rf"Boundary layer equation, $\varepsilon = {eps:g}$", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f"boundarylayer_solution_eps{eps:g}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Cauchy error - Figure 3.3 (right)
    cache_file = f"boundarylayer_cauchy_eps{eps:g}_n{n_sol}.npz"
    cached = load_data(cache_file)
    
    if cached is not None:
        ns = cached['ns']
        errs = cached['errs']
    else:
        def solve_fast_wrapper(n, **kw):
            if use_fast:
                return solve_dirichlet_bvp_fast(n=n, use_preconditioner=True, **kw)
            else:
                return solve_dirichlet_bvp_second_order(n=n, use_preconditioner=False, **kw)
        
        ns = np.unique(np.geomspace(100, n_sol, 60).astype(int))
        errs = []
        for i, n in enumerate(ns):
            if i % 10 == 0:
                print(f"      Computing n={n} ({i+1}/{len(ns)})...")
            err = cauchy_error_coeffs(
                solve_fn=solve_fast_wrapper,
                n=n,
                a2_fun=a2, a1_fun=a1, a0_fun=a0, f_fun=f,
                u_minus1=uL, u_plus1=uR,
                m_trunc=m_trunc,
            )
            errs.append(err)
        errs = np.array(errs)
        
        # Save computed data
        save_data(cache_file, ns=ns, errs=errs, eps=eps, n_sol=n_sol)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(ns, errs, 'k-', linewidth=1.0)
    ax.set_xlabel(r"$n$", fontsize=12)
    ax.set_ylabel(r"$\|u_{\lceil 1.01n \rceil} - u_n\|_2$", fontsize=12)
    ax.set_title(rf"Cauchy error, $\varepsilon = {eps:g}$", fontsize=12)
    ax.set_xlim(0, max(ns) * 1.1)
    ax.set_ylim(1e-15, 1e6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, f"boundarylayer_cauchy_eps{eps:g}.png"), dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import time
    start = time.time()
    print("Running experiments with fast almost-banded QR solver...")
    print("(This may take 30-60 minutes for large n values)")
    
    # Airy: eps=1e-9 (Fig 3.1 style)
    print("  [1/3] Airy equation (eps=1e-9)...")
    experiment_airy(eps=1e-9, n_sol=15000, m_trunc=80, use_fast=True)
    print(f"       Done in {time.time()-start:.1f}s")

    # Conditioning: eps in {1e-9, 1e-4, 1}, plus preconditioned eps=1 curve
    print("  [2/3] Condition numbers...")
    experiment_airy_condition_numbers(
        eps_list=(1e-9, 1e-4, 1.0),
        ns=np.unique(np.geomspace(80, 8000, 18).astype(int)),
        m_trunc=80,
    )
    print(f"       Done in {time.time()-start:.1f}s")

    # Boundary layer: eps=1e-7 (Fig 3.3 style)
    print("  [3/3] Boundary layer (eps=1e-7)...")
    experiment_boundary_layer(eps=1e-7, n_sol=10000, m_trunc=150, use_fast=True)
    print(f"       Done in {time.time()-start:.1f}s")

    print(f"Wrote figures to ./{FIGDIR}/")