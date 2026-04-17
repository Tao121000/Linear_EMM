import os
import numpy as np
import matplotlib.pyplot as plt

RAD2DEG = 180.0 / np.pi
MARGIN_DEG = 5.0


def _find_data_file(filename, extra_dirs=None):
    """Find saved npz robustly under common working directories."""
    if extra_dirs is None:
        extra_dirs = []

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, filename),
        os.path.join(here, "EMM", filename),
        os.path.join(here, "Linearization", filename),
        os.path.join(os.getcwd(), filename),
        os.path.join(os.getcwd(), "EMM", filename),
        os.path.join(os.getcwd(), "Linearization", filename),
    ]

    for d in extra_dirs:
        candidates.append(os.path.join(d, filename))

    for p in candidates:
        if os.path.exists(p):
            return p

    raise FileNotFoundError(f"Cannot find {filename}. Checked:\n" + "\n".join(candidates))


def _load_run(npz_path):
    data = np.load(npz_path)
    time = data["time"]
    dt = float(data["dt"]) if "dt" in data.files else (float(np.median(np.diff(time))) if len(time) > 1 else 0.1)
    
    run_dict = {
        "time": time,
        "states": data["states"],
        "inputs": data["inputs"],
        "sigma": data["sigma_seqs"],
        "dt": dt,
    }
    
    # 加载额外保存的评估指标 (如果有的话)
    # 加载额外保存的评估指标 (如果有的话)
    meta_keys = ['total_quadratic_cost', 'total_stage_cost', 'total_terminal_cost', 
                 'total_uncertainty_sum', 'horizon', 'gp_L1', 'gp_L2', 'gp_sf2_1', 'gp_sf2_2', 'gp_noise']
    
    for k in meta_keys:
        if k in data.files:
            run_dict[k] = data[k]
        else:
            run_dict[k] = "N/A"
            
    return run_dict

def print_metrics_comparison(emm_data, lin_data):
    """打印两者的指标表格对比"""
    print("\n" + "="*80)
    print(f"{'指标对比 (Metrics Comparison)':^80}")
    print("="*80)
    print(f"{'Metric':<30} | {'EMM (Analytic)':<22} | {'Linearization':<22}")
    print("-" * 80)
    
    def fmt(val):
        if isinstance(val, (int, float, np.float32, np.float64)):
            return f"{val:.4f}"
        if isinstance(val, np.ndarray):
            return np.array2string(val, precision=4, separator=', ')
        return str(val)
        
    keys_to_compare = [
        ('Prediction Horizon (N)', 'horizon'),
        ('Total Quadratic Cost', 'total_quadratic_cost'),
        ('Total Stage Cost', 'total_stage_cost'),
        ('Total Terminal Cost (P)', 'total_terminal_cost'),
        ('Terminal Uncertainty (deg)', 'total_uncertainty_sum'),
        ('GP Model 1 Length Scale (L1)', 'gp_L1'),
        ('GP Model 2 Length Scale (L2)', 'gp_L2'),
        ('GP Model 1 Variance (sf2)', 'gp_sf2_1'),
        ('GP Model 2 Variance (sf2)', 'gp_sf2_2'),
        ('GP Noise Variance', 'gp_noise')
    ]
    
    for label, k in keys_to_compare:
        val_e = emm_data.get(k, "N/A")
        val_l = lin_data.get(k, "N/A")
        print(f"{label:<30} | {fmt(val_e):<22} | {fmt(val_l):<22}")
        
    print("="*80 + "\n")


def _reference_deg_from_time(time):
    """Rebuild the same reference used in EMM/Linearization scripts."""
    dt_ramp = 2.0
    xp = [0, 2, 2 + dt_ramp, 8, 8 + dt_ramp, 16, 16 + dt_ramp, 25, 25 + dt_ramp, 32, 32 + dt_ramp, 40, 40 + dt_ramp]
    fp = [0, 0, 40, 40, 0, 0, 40, 40, 0, 0, 10, 10, 0]
    return np.interp(time, xp, fp)


def _max_sigma_line_over_time(sigma_deg, n_time):
    """
    Keep only the largest uncertainty line from sigma_seqs time-plot style.
    sigma_seqs shape is typically (steps, horizon+1), where each column is one line over time.
    """
    sigma = np.asarray(sigma_deg)
    if sigma.ndim == 2:
        n = min(n_time, sigma.shape[0])
        sigma_cut = sigma[:n, :]
        max_each_line = np.max(sigma_cut, axis=0)
        idx = int(np.argmax(max_each_line))
        return sigma_cut[:, idx], idx
    if sigma.ndim == 1:
        n = min(n_time, sigma.shape[0])
        return sigma[:n], 0
    sigma_1d = np.atleast_1d(sigma.squeeze())
    n = min(n_time, sigma_1d.shape[0])
    return sigma_1d[:n], 0


def _sigma_step_series(sigma_deg, step_idx):
    """
    Extract one horizon-index sigma series over closed-loop time.
    step_idx=1 means the actually executed first predicted step.
    step_idx=-1 means the terminal predicted step.
    """
    sigma = np.asarray(sigma_deg)
    if sigma.ndim == 2:
        idx = step_idx if step_idx >= 0 else sigma.shape[1] + step_idx
        idx = max(0, min(idx, sigma.shape[1] - 1))
        return sigma[:, idx], idx
    sigma_1d = np.atleast_1d(sigma.squeeze())
    return sigma_1d, 0


def plot_compare(emm_data, lin_data):
    t_e = emm_data["time"]
    t_l = lin_data["time"]

    x_e_deg = emm_data["states"][:, 0] * RAD2DEG
    x_l_deg = lin_data["states"][:, 0] * RAD2DEG

    u_e_deg = emm_data["inputs"] * RAD2DEG
    u_l_deg = lin_data["inputs"] * RAD2DEG

    s_e_deg = emm_data["sigma"] * RAD2DEG
    s_l_deg = lin_data["sigma"] * RAD2DEG

    # Avoid mismatch length issues for time-domain curves
    nxe = min(len(t_e), len(x_e_deg))
    nxl = min(len(t_l), len(x_l_deg))
    nue = min(len(t_e), len(u_e_deg))
    nul = min(len(t_l), len(u_l_deg))

    fig, axs = plt.subplots(3, 1, figsize=(11, 12), sharex=False)

    # 1) Pitch comparison + dual constraints + violation shading
    ax = axs[0]
    ref_e_deg = _reference_deg_from_time(t_e[:nxe])
    ref_l_deg = _reference_deg_from_time(t_l[:nxl])

    lower_e = ref_e_deg - MARGIN_DEG
    upper_e = ref_e_deg + MARGIN_DEG
    lower_l = ref_l_deg - MARGIN_DEG
    upper_l = ref_l_deg + MARGIN_DEG

    ax.plot(t_e[:nxe], ref_e_deg, "k--", linewidth=2, label="Reference")
    ax.plot(t_e[:nxe], lower_e, "r--", linewidth=1.2, alpha=0.75, label="Constraint Bounds (+/-10 deg)")
    ax.plot(t_e[:nxe], upper_e, "r--", linewidth=1.2, alpha=0.75)

    ax.plot(t_e[:nxe], x_e_deg[:nxe], color="tab:blue", linewidth=2, label="EMM Pitch")
    ax.plot(t_l[:nxl], x_l_deg[:nxl], color="tab:orange", linewidth=2, label="Linearization Pitch")

    # Same shading style as Linearization plotting logic
    ax.fill_between(
        t_e[:nxe], x_e_deg[:nxe], lower_e,
        where=(x_e_deg[:nxe] < lower_e),
        facecolor="tab:blue", alpha=0.20, interpolate=True,
        label="EMM Violation",
    )
    ax.fill_between(
        t_e[:nxe], x_e_deg[:nxe], upper_e,
        where=(x_e_deg[:nxe] > upper_e),
        facecolor="tab:blue", alpha=0.20, interpolate=True,
    )

    ax.fill_between(
        t_l[:nxl], x_l_deg[:nxl], lower_l,
        where=(x_l_deg[:nxl] < lower_l),
        facecolor="tab:orange", alpha=0.20, interpolate=True,
        label="Linearization Violation",
    )
    ax.fill_between(
        t_l[:nxl], x_l_deg[:nxl], upper_l,
        where=(x_l_deg[:nxl] > upper_l),
        facecolor="tab:orange", alpha=0.20, interpolate=True,
    )

    violation_e = np.maximum(lower_e - x_e_deg[:nxe], 0.0) + np.maximum(x_e_deg[:nxe] - upper_e, 0.0)
    violation_l = np.maximum(lower_l - x_l_deg[:nxl], 0.0) + np.maximum(x_l_deg[:nxl] - upper_l, 0.0)
    print(f"EMM total violation: {np.sum(violation_e):.4f} [deg]")
    print(f"Linearization total violation: {np.sum(violation_l):.4f} [deg]")

    ax.set_ylabel("Pitch [deg]")
    ax.set_title("Pitch Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # 2) Input comparison
    ax = axs[1]
    ax.step(t_e[:nue], u_e_deg[:nue], where="post", color="tab:blue", linewidth=1.8, label="EMM Input")
    ax.step(t_l[:nul], u_l_deg[:nul], where="post", color="tab:orange", linewidth=1.8, label="Linearization Input")
    ax.axhline(20, color="r", linestyle=":", alpha=0.4)
    ax.axhline(-20, color="r", linestyle=":", alpha=0.4)
    ax.set_ylabel("Rudder [deg]")
    ax.set_title("Control Input Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # 3) Uncertainty comparison: executed first step and terminal predicted step
    ax = axs[2]
    sigma_e_first, idx_e_first = _sigma_step_series(s_e_deg, 1)
    sigma_e_terminal, idx_e_terminal = _sigma_step_series(s_e_deg, -1)
    sigma_l_first, idx_l_first = _sigma_step_series(s_l_deg, 1)
    sigma_l_terminal, idx_l_terminal = _sigma_step_series(s_l_deg, -1)

    ax.plot(
        t_e[:len(sigma_e_first)],
        sigma_e_first,
        color="tab:blue",
        linewidth=2.0,
        label=f"EMM first-step $\\sigma$ (h={idx_e_first})",
    )
    ax.plot(
        t_e[:len(sigma_e_terminal)],
        sigma_e_terminal,
        color="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label=f"EMM terminal $\\sigma$ (h={idx_e_terminal})",
    )
    ax.plot(
        t_l[:len(sigma_l_first)],
        sigma_l_first,
        color="tab:orange",
        linewidth=2.0,
        label=f"Linearization first-step $\\sigma$ (h={idx_l_first})",
    )
    ax.plot(
        t_l[:len(sigma_l_terminal)],
        sigma_l_terminal,
        color="tab:orange",
        linestyle="--",
        linewidth=2.0,
        label=f"Linearization terminal $\\sigma$ (h={idx_l_terminal})",
    )

    ax.set_ylabel("Uncertainty [deg]")
    ax.set_xlabel("Time [s]")
    ax.set_title("Uncertainty Comparison (First Executed Step vs Terminal Prediction)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.show()


def main():
    emm_path = _find_data_file("EMM_mpc_data.npz")
    lin_path = _find_data_file("Linear_mpc_data.npz")

    print(f"Loading EMM data: {emm_path}")
    print(f"Loading Linearization data: {lin_path}")

    emm = _load_run(emm_path)
    lin = _load_run(lin_path)
    
    # 打印提取保存的超参数和cost
    print_metrics_comparison(emm, lin)
    
    plot_compare(emm, lin)


if __name__ == "__main__":
    main()
