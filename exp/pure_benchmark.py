"""Pure-distribution rows of the OT-ICA benchmark (arXiv v3, App. G).

Port of exp/OT-ICA_rebuttal_main_benchmark.ipynb, cells 0-9 (rebuttal rerun of 28 Oct 2026).
Everything that affects results (generator, seeds, hyperparameters, amari_error,
negentropy_proxy) is copied verbatim. Run from exp/:

    python pure_benchmark.py check-chisq                 # Pure Chi-square == Pure Exponential?
    python pure_benchmark.py otica                       # GPU job: all 120 mixtures, d=30 first
    python pure_benchmark.py baselines                   # CPU job, one core: all 120 mixtures, d=30 first
    python pure_benchmark.py merge                       # shards -> otica/baselines/fastica_runs.csv
    python pure_benchmark.py port-check baselines|otica  # rerun Continuous Only, d=10, trial 0

Both jobs are resumable (finished mixtures are skipped) and take --tasks to run a subset:
task index i in 0..119 is TASKS[i] = (dim, config, trial), ordered d=30, 20, 10; e.g. --tasks 80 is
(10, 'Pure Laplace', 0) and --tasks 0-39 is all of d=30.
"""
import os, sys

# Baselines run single-threaded: set the BLAS thread limits before numpy is imported.
if len(sys.argv) > 1 and sys.argv[1] in ("baselines", "port-check") and "otica" not in sys.argv[2:]:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"

import argparse, glob, platform, socket, subprocess, time, warnings
import numpy as np, pandas as pd

DIMS = [30, 20, 10]   # slowest first
CONFIGS = ['Pure Laplace', 'Pure Uniform', 'Pure Student-t', 'Pure Exponential']
TRIALS = range(10)
N = 10_000
TASKS = [(d, c, t) for d in DIMS for c in CONFIGS for t in TRIALS]
OUT_DEFAULT = "results/rebuttal_pure_benchmark"
REF = "results/rebuttal_main_benchmark"
HERE = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# Verbatim from the notebook (cells 1-6)
# =============================================================================
def amari_error(W, A):
    """
    W : estimated unmixing (d×d)
    A : true mixing (d×d)
    Returns scalar ∈ [0, d-1]; 0 = perfect separation.
    """
    if W is None or np.any(np.isnan(W)):
        return np.nan
    P = np.abs(W @ A)
    n = P.shape[0]
    row_terms = np.sum(P / np.max(P, axis=1, keepdims=True), axis=1) - 1.0
    col_terms = np.sum(P / np.max(P, axis=0, keepdims=True), axis=0) - 1.0
    return (np.sum(row_terms) + np.sum(col_terms)) / (2.0 * n)


def jade_ica(X):
    """JADE (Cardoso & Souloumiac 1993). X: (d, n) raw data. Returns total unmixing W (d, d)."""
    d, n = X.shape

    # 1. Whiten
    C = X @ X.T / n
    evals, evecs = np.linalg.eigh(C)
    evals = np.maximum(evals, 1e-10)
    W_white = (1.0 / np.sqrt(evals))[:, None] * evecs.T
    Xw = W_white @ X

    # 2. Build d(d+1)/2 fourth-order cumulant matrices
    Qset = []
    for i in range(d):
        for j in range(i, d):
            xij = Xw[i] * Xw[j]
            Q   = (xij[None, :] * Xw) @ Xw.T / n
            if i == j:
                Q -= np.eye(d)
                Q[i, i] -= 2.0
            else:
                Q[i, j] -= 1.0
                Q[j, i] -= 1.0
            Qset.append((Q + Q.T) / 2.0)

    # 3. Joint diagonalisation via vectorised Jacobi sweeps (all M matrices at once)
    Qstack = np.array(Qset)   # (M, d, d)
    V = np.eye(d)

    for _sweep in range(100):
        changed = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                g    = Qstack[:, p, p] - Qstack[:, q, q]
                h    = 2.0 * Qstack[:, p, q]
                ton  = float(np.dot(g, g) - np.dot(h, h))
                toff = float(2.0 * np.dot(g, h))
                denom = ton + np.sqrt(ton**2 + toff**2 + 1e-30)
                if abs(toff) < 1e-12 * (abs(denom) + 1e-12):
                    continue
                theta = 0.5 * np.arctan2(-toff, denom)
                c, s  = np.cos(theta), np.sin(theta)
                if abs(s) < 1e-12:
                    continue
                changed = True
                pr = c * Qstack[:, p, :] - s * Qstack[:, q, :]
                qr = s * Qstack[:, p, :] + c * Qstack[:, q, :]
                Qstack[:, p, :] = pr
                Qstack[:, q, :] = qr
                pc = c * Qstack[:, :, p] - s * Qstack[:, :, q]
                qc = s * Qstack[:, :, p] + c * Qstack[:, :, q]
                Qstack[:, :, p] = pc
                Qstack[:, :, q] = qc
                Vp = c * V[p, :] - s * V[q, :]
                Vq = s * V[p, :] + c * V[q, :]
                V[p, :] = Vp;  V[q, :] = Vq
        if not changed:
            break

    return V @ W_white


def infomax_ica(X, n_restarts=5, seed_offset=0):
    """Extended InfoMax: unconstrained natural gradient (ortho=False), extended density model."""
    from picard import picard
    for seed in range(seed_offset, seed_offset + n_restarts):
        try:
            K, W, _ = picard(
                X, fun='tanh', ortho=False, extended=True,
                max_iter=1000, tol=1e-8, random_state=seed, whiten=True
            )
            return W @ K
        except Exception:
            continue
    return None


def picard_ica(X, n_restarts=3, seed_offset=0):
    """Picard ICA (Ablin et al. 2018): orthogonal (ortho=True), extended density model."""
    from picard import picard
    for seed in range(seed_offset, seed_offset + n_restarts):
        try:
            K, W, _ = picard(
                X, fun='tanh', ortho=True, extended=True,
                max_iter=1000, tol=1e-8, random_state=seed, whiten=True
            )
            return W @ K
        except Exception:
            continue
    return None


def generate_mixture(n_dim, n_samples, config_type, seed=None):
    if seed is not None:
        np.random.seed(seed)

    def gen_laplace():     return np.random.laplace(0, 1/np.sqrt(2), n_samples)
    def gen_bernoulli():   return np.random.choice([-1., 1.], n_samples)
    def gen_uniform():     return np.random.uniform(-np.sqrt(3), np.sqrt(3), n_samples)
    def gen_student_t():   s = np.random.standard_t(3, n_samples); return s / np.std(s)
    def gen_poisson():     s = np.random.poisson(3, n_samples); return (s - s.mean()) / s.std()
    def gen_binomial():    s = np.random.binomial(10, .5, n_samples); return (s - s.mean()) / s.std()
    def gen_chisquare():   s = np.random.chisquare(2, n_samples); return (s - s.mean()) / s.std()
    def gen_exponential(): s = np.random.exponential(1, n_samples); return (s - s.mean()) / s.std()

    pools = {
        'Full Hybrid':             [gen_laplace, gen_bernoulli, gen_uniform, gen_student_t,
                                    gen_poisson, gen_binomial, gen_chisquare, gen_exponential],
        'Continuous Only':         [gen_laplace, gen_uniform, gen_student_t,
                                    gen_chisquare, gen_exponential],
        'Discrete Only':           [gen_bernoulli, gen_poisson, gen_binomial],
        'Strictly Super-Gaussian': [gen_laplace, gen_student_t, gen_chisquare, gen_exponential],
        'Zero Gaussian':           [gen_laplace, gen_bernoulli, gen_uniform, gen_student_t,
                                    gen_poisson, gen_binomial, gen_chisquare, gen_exponential],
        # Pure single-distribution configs (no Gaussian component)
        'Pure Laplace':            [gen_laplace],
        'Pure Uniform':            [gen_uniform],
        'Pure Student-t':          [gen_student_t],
        'Pure Bernoulli':          [gen_bernoulli],
        'Pure Poisson':            [gen_poisson],
        'Pure Binomial':           [gen_binomial],
        'Pure Chi-square':         [gen_chisquare],
        'Pure Exponential':        [gen_exponential],
    }

    active_pool = pools[config_type]
    sources = []
    is_pure = config_type == 'Zero Gaussian' or config_type.startswith('Pure ')
    if not is_pure:
        sources.append(np.random.normal(0, 1, n_samples))
        n_to_gen = n_dim - 1
    else:
        n_to_gen = n_dim

    for _ in range(n_to_gen):
        sources.append(np.random.choice(active_pool)())

    S = np.stack(sources)
    np.random.shuffle(S)

    cond_num = 1000.0
    while cond_num > 100:
        A = np.random.randn(n_dim, n_dim)
        cond_num = np.linalg.cond(A)
    return A @ S, A


_zq, _wq = np.polynomial.hermite_e.hermegauss(200)
C_GAUSS = float(np.sum(_wq * np.log(np.cosh(_zq))) / np.sqrt(2 * np.pi))  # E[log cosh(nu)], nu ~ N(0,1)

def negentropy_proxy(Y):
    """FastICA's own objective for components Y (d x N): sum_i (E log cosh y_i - E log cosh nu)^2."""
    Y = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    return float(np.sum((np.mean(np.log(np.cosh(Y)), axis=1) - C_GAUSS) ** 2))


# =============================================================================
# Per-mixture runs (bodies of run_baselines / run_otica, cells 7 and 9)
# =============================================================================
def run_baselines(dim, trial, config):
    """FastICA (all 50 runs recorded), JADE, InfoMax, Picard on one mixture. CPU only."""
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning
    X, A = generate_mixture(dim, N, config, seed=trial)
    key = dict(Dim=dim, Config=config, Trial=trial)
    rows, fast_rows = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for r in range(50):
            t0 = time.perf_counter()
            try:
                f = FastICA(n_components=dim, max_iter=10000, tol=1e-4, random_state=trial * 1000 + r).fit(X.T)
                err, J, it = amari_error(f.components_, A), negentropy_proxy(f.transform(X.T).T), f.n_iter_
            except Exception:
                err, J, it = np.nan, np.nan, np.nan
            fast_rows.append({**key, "Run": r, "Amari": err, "J": J, "n_iter": it, "Time": time.perf_counter() - t0})
    for name, fit in (("JADE", lambda: jade_ica(X)),
                      ("InfoMax", lambda: infomax_ica(X, n_restarts=5, seed_offset=trial * 17)),
                      ("Picard", lambda: picard_ica(X, n_restarts=3, seed_offset=trial * 23))):
        t0 = time.perf_counter()
        try:
            W = fit(); err = amari_error(W, A) if W is not None else np.nan
        except Exception:
            err = np.nan
        rows.append({**key, "Method": name, "Amari": err, "Time": time.perf_counter() - t0})
    return rows, fast_rows


def run_otica(dim, trial, config, device):
    import torch
    from wasserstein_ica import WassersteinICA
    X, A = generate_mixture(dim, N, config, seed=trial)
    torch.manual_seed(trial)
    t0 = time.perf_counter()
    ica = WassersteinICA(torch.tensor(X, dtype=torch.float32, device=device)); ica.whiten()
    ex = []
    for _ in range(dim):
        prev = torch.stack(ex) if ex else None
        w, _ = ica.optimize_wasserstein2(prev_components=prev, max_iter=200,
                                         n_restarts=min(dim * 4, 150), dither_sigma=0.01)
        ex.append(w)
    t1 = time.perf_counter()
    W = ica.optimize_symmetric(n_components=dim, max_iter=400, lr=0.25, init_w=torch.stack(ex),
                               optimizer='stiefel', dither_sigma=0.01, batch_size=1024)
    if device == "cuda": torch.cuda.synchronize()
    t2 = time.perf_counter()
    err = amari_error(W.cpu().numpy() @ ica.W_white.cpu().numpy(), A)
    return {"Dim": dim, "Config": config, "Trial": trial, "Method": "OT-ICA", "Amari": err,
            "Time": t2 - t0, "Time_deflation": t1 - t0, "Time_stiefel": t2 - t1, "Device": device}


# =============================================================================
# Bookkeeping
# =============================================================================
def append_rows(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)

def done_keys(path):
    if not os.path.exists(path): return set()
    return set(map(tuple, pd.read_csv(path)[["Dim", "Config", "Trial"]].itertuples(index=False)))

def write_atomic(path, rows):
    tmp = f"{path}.tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)

def shard_name(dim, config, trial):
    return f"d{dim}_{config.replace(' ', '_')}_t{trial}.csv"

def parse_tasks(spec):
    if spec is None: return list(range(len(TASKS)))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out

def log(path, msg):
    with open(path, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

def run_info(job, device=None):
    import sklearn, picard
    try:
        commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "../src"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit, dirty = "unknown", ""
    lines = [f"job: {job}",
             f"commit: {commit}" + (" (src/ has uncommitted changes)" if dirty else ""),
             f"host: {socket.gethostname()}",
             f"slurm_job_id: {os.environ.get('SLURM_JOB_ID', '-')}",
             f"python: {platform.python_version()}", f"numpy: {np.__version__}",
             f"scikit-learn: {sklearn.__version__}", f"picard: {picard.__version__}", f"pandas: {pd.__version__}",
             f"threads: OMP={os.environ.get('OMP_NUM_THREADS', '-')} MKL={os.environ.get('MKL_NUM_THREADS', '-')} "
             f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS', '-')}"]
    if device is not None:
        import torch
        lines += [f"torch: {torch.__version__}", f"device: {device}",
                  f"gpu: {torch.cuda.get_device_name(0) if device == 'cuda' else '-'}",
                  f"torch_threads: {torch.get_num_threads()}"]
    return "\n".join(lines) + "\n"


# =============================================================================
# Commands
# =============================================================================
def check_chisq():
    """Pure Chi-square must reproduce Pure Exponential (chisquare(2) == 2*Exponential(1) in numpy's legacy RNG)."""
    bad = []
    for d in DIMS:
        for t in TRIALS:
            Xc, Ac = generate_mixture(d, N, 'Pure Chi-square', seed=t)
            Xe, Ae = generate_mixture(d, N, 'Pure Exponential', seed=t)
            if not (np.allclose(Xc, Xe) and np.allclose(Ac, Ae)):
                bad.append((d, t))
    msg = ("chi-square/Exponential check: PASS (X and A allclose for all 30 (d, trial) pairs)" if not bad
           else f"chi-square/Exponential check: FAIL for (d, trial) = {bad}")
    print(msg)
    return msg, not bad


def cmd_otica(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device != "cuda":
        print(f"WARNING: no CUDA device, running on {device}; timings will not be comparable.")
    shards = f"{args.out}/shards"; os.makedirs(f"{shards}/info", exist_ok=True)
    f_ot = f"{shards}/otica.csv"
    tag = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
    with open(f"{shards}/info/otica_{tag}.txt", "w") as fh:
        fh.write(run_info("otica", device))
    print(run_info("otica", device))
    done = done_keys(f_ot)
    for i in parse_tasks(args.tasks):
        dim, config, trial = TASKS[i]
        if (dim, config, trial) in done: continue
        row = run_otica(dim, trial, config, device)
        append_rows(f_ot, [row])
        log(f"{args.out}/progress_otica.log",
            f"task={i} d={dim} {config} trial={trial} amari={row['Amari']:.3f} t={row['Time']:.0f}s")


def cmd_baselines(args):
    shards = f"{args.out}/shards"
    for sub in ("baselines", "fastica_runs", "info"):
        os.makedirs(f"{shards}/{sub}", exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
    with open(f"{shards}/info/baselines_{tag}.txt", "w") as fh:
        fh.write(run_info("baselines"))
    for i in parse_tasks(args.tasks):
        dim, config, trial = TASKS[i]
        name = shard_name(dim, config, trial)
        if os.path.exists(f"{shards}/baselines/{name}") and os.path.exists(f"{shards}/fastica_runs/{name}"):
            continue
        t0 = time.perf_counter()
        rows, fast_rows = run_baselines(dim, trial, config)
        write_atomic(f"{shards}/fastica_runs/{name}", fast_rows)
        write_atomic(f"{shards}/baselines/{name}", rows)   # written last: marks the mixture done
        log(f"{args.out}/progress_baselines.log",
            f"task={i} d={dim} {config} trial={trial} t={time.perf_counter() - t0:.0f}s")


def cmd_merge(args):
    shards = f"{args.out}/shards"
    want = {TASKS[i] for i in parse_tasks(args.tasks)}
    ot = pd.read_csv(f"{shards}/otica.csv") if os.path.exists(f"{shards}/otica.csv") else pd.DataFrame()
    base = [pd.read_csv(p) for p in sorted(glob.glob(f"{shards}/baselines/*.csv"))]
    fast = [pd.read_csv(p) for p in sorted(glob.glob(f"{shards}/fastica_runs/*.csv"))]
    base = pd.concat(base) if base else pd.DataFrame(columns=["Dim", "Config", "Trial"])
    fast = pd.concat(fast) if fast else pd.DataFrame(columns=["Dim", "Config", "Trial"])
    keys = lambda df: set(map(tuple, df[["Dim", "Config", "Trial"]].itertuples(index=False))) if len(df) else set()
    missing = {"otica": want - keys(ot), "baselines": want - keys(base), "fastica_runs": want - keys(fast)}
    if len(ot) and ot.duplicated(["Dim", "Config", "Trial"]).any():
        sys.exit("otica shard has duplicate keys; inspect it before merging")
    if any(missing.values()):
        for k, v in missing.items():
            if v: print(f"{k}: {len(v)} mixtures missing, e.g. {sorted(v)[:5]}")
        sys.exit("Not merged: results are incomplete.")
    if len(base) != 3 * len(want) or len(fast) != 50 * len(want):
        sys.exit(f"Unexpected row counts: baselines {len(base)}, fastica_runs {len(fast)}")

    sel = lambda df: df[[k in want for k in map(tuple, df[["Dim", "Config", "Trial"]].itertuples(index=False))]]
    srt = lambda df, by: sel(df).sort_values(by, kind="stable").reset_index(drop=True)
    srt(ot, ["Dim", "Config", "Trial"]).to_csv(f"{args.out}/otica.csv", index=False)
    srt(base, ["Dim", "Config", "Trial"]).to_csv(f"{args.out}/baselines.csv", index=False)
    srt(fast, ["Dim", "Config", "Trial", "Run"]).to_csv(f"{args.out}/fastica_runs.csv", index=False)

    chisq_msg, _ = check_chisq()
    infos = [open(p).read() for p in sorted(glob.glob(f"{shards}/info/*.txt"))]
    ot_info = [s for s in infos if s.startswith("job: otica")]
    bl_info = [s for s in infos if not s.startswith("job: otica")]
    with open(f"{args.out}/run_info.txt", "w") as fh:
        fh.write(f"Pure-distribution benchmark rerun (arXiv v3, App. G); merged {time.strftime('%Y-%m-%d %H:%M')}\n")
        fh.write(f"configs: {CONFIGS}; dims: {sorted(DIMS)}; trials: 0-9; N={N}; mixtures: {len(want)}\n")
        fh.write(f"{chisq_msg}\n\n")
        fh.write("== OT-ICA job(s) ==\n" + "\n".join(ot_info) + "\n")
        fh.write("== Baseline job(s) ==\n" + "\n".join(bl_info) + "\n")
    print(f"Merged {len(want)} mixtures into {args.out}/ (otica {len(ot)} rows, baselines {len(base)}, "
          f"fastica_runs {len(fast)}); wrote run_info.txt")


def cmd_port_check(args):
    """Rerun Continuous Only, d=10, trial 0 and compare with the 28 Oct results. Writes nothing."""
    dim, config, trial = 10, 'Continuous Only', 0
    q = lambda df: df[(df.Dim == dim) & (df.Config == config) & (df.Trial == trial)]
    if args.part == "baselines":
        rows, fast_rows = run_baselines(dim, trial, config)
        new_f = pd.DataFrame(fast_rows).set_index("Run"); old_f = q(pd.read_csv(f"{REF}/fastica_runs.csv")).set_index("Run")
        for c in ("Amari", "J", "n_iter"):
            dev = np.max(np.abs(new_f[c].values - old_f.loc[new_f.index, c].values))
            print(f"FastICA {c}: max |new - old| over 50 runs = {dev:.3e}")
        new_b = pd.DataFrame(rows).set_index("Method"); old_b = q(pd.read_csv(f"{REF}/baselines.csv")).set_index("Method")
        for m in new_b.index:
            print(f"{m}: new {new_b.Amari[m]:.10f}  old {old_b.Amari[m]:.10f}  |diff| {abs(new_b.Amari[m] - old_b.Amari[m]):.3e}")
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        row = run_otica(dim, trial, config, device)
        old = q(pd.read_csv(f"{REF}/otica.csv")).iloc[0]
        print(f"OT-ICA on {device}: new Amari {row['Amari']:.6f} (t={row['Time']:.1f}s)  "
              f"old {old.Amari:.6f} (t={old.Time:.1f}s on {old.Device})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-chisq")
    s = sub.add_parser("otica"); s.add_argument("--out", default=OUT_DEFAULT); s.add_argument("--tasks")
    s = sub.add_parser("baselines"); s.add_argument("--out", default=OUT_DEFAULT); s.add_argument("--tasks")
    s = sub.add_parser("merge"); s.add_argument("--out", default=OUT_DEFAULT); s.add_argument("--tasks")
    s = sub.add_parser("port-check"); s.add_argument("part", choices=["baselines", "otica"])
    args = p.parse_args()
    if args.cmd == "check-chisq":
        sys.exit(0 if check_chisq()[1] else 1)
    {"otica": cmd_otica, "baselines": cmd_baselines, "merge": cmd_merge, "port-check": cmd_port_check}[args.cmd](args)


if __name__ == "__main__":
    main()
