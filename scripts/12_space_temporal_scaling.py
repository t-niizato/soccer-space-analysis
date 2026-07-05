from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))

from src.powerlaw import empirical_ccdf


def autocorrelation_fft(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)

    n = len(x)
    f = np.fft.fft(x, n=2 * n)
    acf = np.fft.ifft(f * np.conjugate(f))[:n].real
    acf /= acf[0]

    return np.arange(n), acf


def power_spectrum(x, dt):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)

    n = len(x)

    freq = np.fft.rfftfreq(n, d=dt)
    fft = np.fft.rfft(x)
    psd = (np.abs(fft) ** 2) / n

    mask = freq > 0
    return freq[mask], psd[mask]


def fit_loglog_slope(x, y, x_min=None, x_max=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)

    if x_min is not None:
        mask &= x >= x_min
    if x_max is not None:
        mask &= x <= x_max

    xx = np.log10(x[mask])
    yy = np.log10(y[mask])

    slope, intercept = np.polyfit(xx, yy, 1)
    
    yhat = slope * xx + intercept
    ss_res = np.sum((yy - yhat) ** 2)
    ss_tot = np.sum((yy - np.mean(yy)) ** 2)

    r2 = 1 - ss_res / ss_tot

    return {
        "slope": slope,
        "intercept": intercept,
        "beta": -slope,
        "r2": r2,
        "n_used": len(xx),
        "x_min": x_min,
        "x_max": x_max,
    }


def dfa(x, scales):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)

    y = np.cumsum(x)

    Fs = []

    for s in scales:
        s = int(s)
        if s < 4:
            continue

        n_seg = len(y) // s
        if n_seg < 2:
            continue

        rms = []

        for i in range(n_seg):
            seg = y[i * s:(i + 1) * s]
            t = np.arange(s)

            coef = np.polyfit(t, seg, 1)
            trend = np.polyval(coef, t)

            rms.append(np.sqrt(np.mean((seg - trend) ** 2)))

        Fs.append((s, np.mean(rms)))

    out = pd.DataFrame(Fs, columns=["scale", "F"])
    return out


def main():
    match_id = 1886347

    start_frame = 10
    end_frame = 59060
    step = 10
    fps = 25

    dt = step / fps

    in_csv = (
        PROJECT_DIR
        / "cache"
        / f"{match_id}_largest_space_lifetime_{start_frame}_{end_frame}_step{step}.csv"
    )

    # ここは実際の時系列CSV名に合わせて必要なら変更
    # 必要な列の想定:
    # frame, largest_area, owner_id
    ts_csv = (
        PROJECT_DIR
        / "cache"
        / f"{match_id}_largest_space_owner_{start_frame}_{end_frame}_step{step}.csv"
    )

    if not ts_csv.exists():
        raise FileNotFoundError(
            f"timeseries csv not found:\n{ts_csv}\n"
            "frame, largest_area, owner_id を含むCSVを先に作ってください。"
        )

    df = pd.read_csv(ts_csv)

    required = {"frame", "time_sec", "voronoi_area", "player_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")

    df = df.sort_values("frame").reset_index(drop=True)

    area = df["voronoi_area"].to_numpy(dtype=float)
    frame = df["frame"].to_numpy()
    t_sec = df["time_sec"].to_numpy(dtype=float)

    mask = np.isfinite(area)
    area = area[mask]
    frame = frame[mask]

    t_sec = (frame - frame[0]) / fps

    print("n samples:", len(area))
    print("area min/median/max:", np.min(area), np.median(area), np.max(area))
    print("area percentiles:", np.percentile(area, [5, 25, 50, 75, 95]))

    fig_dir = PROJECT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    cache_dir = PROJECT_DIR / "cache"
    cache_dir.mkdir(exist_ok=True)

    # ===== 1. time series =====
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_sec, area, linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Largest space area")
    ax.set_title("Largest-space area time series")

    out_ts = (
        fig_dir
        / f"{match_id}_largest_space_area_timeseries_{start_frame}_{end_frame}_step{step}.png"
    )
    fig.savefig(out_ts, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== 2. increment =====
    d_area = np.diff(area)
    abs_d_area = np.abs(d_area)

    inc_df = pd.DataFrame({
        "frame": frame[1:],
        "time_sec": t_sec[1:],
        "d_area": d_area,
        "abs_d_area": abs_d_area,
    })

    out_inc_csv = (
        cache_dir
        / f"{match_id}_largest_space_area_increment_{start_frame}_{end_frame}_step{step}.csv"
    )
    inc_df.to_csv(out_inc_csv, index=False)

    x_ccdf, y_ccdf = empirical_ccdf(abs_d_area[abs_d_area > 0])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step(x_ccdf, y_ccdf, where="post", linewidth=1.2)
    ax.plot(x_ccdf, y_ccdf, "o", markersize=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|Δ largest-space area|")
    ax.set_ylabel("P(X >= x)")
    ax.set_title("CCDF of largest-space area increments")

    out_inc_fig = (
        fig_dir
        / f"{match_id}_largest_space_area_increment_ccdf_{start_frame}_{end_frame}_step{step}.png"
    )
    fig.savefig(out_inc_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== 3. PSD =====
    freq, psd = power_spectrum(area, dt=dt)

    psd_df = pd.DataFrame({
        "freq": freq,
        "psd": psd,
    })

    out_psd_csv = (
        cache_dir
        / f"{match_id}_largest_space_area_psd_{start_frame}_{end_frame}_step{step}.csv"
    )
    psd_df.to_csv(out_psd_csv, index=False)

    # fitting range は最初は経験的に設定
    # dt=0.4s なので Nyquist は 1.25Hz
    fit_psd = fit_loglog_slope(
        freq,
        psd,
        x_min=0.005,
        x_max=0.2,
    )

    beta = fit_psd["beta"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(freq, psd, linewidth=1.0)

    f_fit = np.logspace(
        np.log10(fit_psd["x_min"]),
        np.log10(fit_psd["x_max"]),
        100,
    )
    psd_fit = 10 ** fit_psd["intercept"] * f_fit ** fit_psd["slope"]

    ax.plot(
        f_fit,
        psd_fit,
        linestyle="--",
        linewidth=2,
        label=f"fit: beta={beta:.2f}",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density")
    ax.set_title("PSD of largest-space area")
    ax.legend()

    info = (
        f"beta = {beta:.3f}\n"
        f"fit range = {fit_psd['x_min']}–{fit_psd['x_max']} Hz\n"
        f"n = {fit_psd['n_used']}"
    )

    ax.text(
        0.05,
        0.05,
        info,
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
        va="bottom",
    )

    out_psd_fig = (
        fig_dir
        / f"{match_id}_largest_space_area_psd_{start_frame}_{end_frame}_step{step}.png"
    )
    fig.savefig(out_psd_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

        # ===== 3b. PSD of increment =====
    freq_inc, psd_inc = power_spectrum(d_area, dt=dt)

    psd_inc_df = pd.DataFrame({
        "freq": freq_inc,
        "psd": psd_inc,
    })

    out_psd_inc_csv = (
        cache_dir
        / f"{match_id}_largest_space_area_increment_psd_{start_frame}_{end_frame}_step{step}.csv"
    )
    psd_inc_df.to_csv(out_psd_inc_csv, index=False)

    fit_psd_inc = fit_loglog_slope(
        freq_inc,
        psd_inc,
        x_min=0.005,
        x_max=0.2,
    )

    beta_inc = fit_psd_inc["beta"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(freq_inc, psd_inc, linewidth=1.0)

    f_fit = np.logspace(
        np.log10(fit_psd_inc["x_min"]),
        np.log10(fit_psd_inc["x_max"]),
        100,
    )
    psd_fit = 10 ** fit_psd_inc["intercept"] * f_fit ** fit_psd_inc["slope"]

    ax.plot(
        f_fit,
        psd_fit,
        linestyle="--",
        linewidth=2,
        label=f"fit: beta={beta_inc:.2f}",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density")
    ax.set_title("PSD of largest-space area increments")
    ax.legend()

    info = (
        f"beta = {beta_inc:.3f}\n"
        f"R2 = {fit_psd_inc['r2']:.3f}\n"
        f"fit range = {fit_psd_inc['x_min']}–{fit_psd_inc['x_max']} Hz\n"
        f"n = {fit_psd_inc['n_used']}"
    )

    ax.text(
        0.05,
        0.05,
        info,
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
        va="bottom",
    )

    out_psd_inc_fig = (
        fig_dir
        / f"{match_id}_largest_space_area_increment_psd_{start_frame}_{end_frame}_step{step}.png"
    )

    fig.savefig(out_psd_inc_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== 4. ACF =====
    lag, acf = autocorrelation_fft(area)
    lag_sec = lag * dt

    acf_df = pd.DataFrame({
        "lag": lag,
        "lag_sec": lag_sec,
        "acf": acf,
    })

    out_acf_csv = (
        cache_dir
        / f"{match_id}_largest_space_area_acf_{start_frame}_{end_frame}_step{step}.csv"
    )
    acf_df.to_csv(out_acf_csv, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    max_lag_sec = 300
    m = lag_sec <= max_lag_sec

    ax.plot(lag_sec[m], acf[m], linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("ACF of largest-space area")

    out_acf_fig = (
        fig_dir
        / f"{match_id}_largest_space_area_acf_{start_frame}_{end_frame}_step{step}.png"
    )
    fig.savefig(out_acf_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== 5. DFA =====
    scales = np.unique(np.logspace(np.log10(4), np.log10(len(area) // 4), 30).astype(int))
    dfa_df = dfa(area, scales)

    out_dfa_csv = (
        cache_dir
        / f"{match_id}_largest_space_area_dfa_{start_frame}_{end_frame}_step{step}.csv"
    )
    dfa_df.to_csv(out_dfa_csv, index=False)

    fit_dfa = fit_loglog_slope(
        dfa_df["scale"].to_numpy(),
        dfa_df["F"].to_numpy(),
        x_min=10,
        x_max=len(area) // 10,
    )

    H = fit_dfa["slope"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(dfa_df["scale"] * dt, dfa_df["F"], "o-", markersize=4)

    s_fit = np.logspace(
        np.log10(fit_dfa["x_min"]),
        np.log10(fit_dfa["x_max"]),
        100,
    )
    F_fit = 10 ** fit_dfa["intercept"] * s_fit ** fit_dfa["slope"]

    ax.plot(
        s_fit * dt,
        F_fit,
        linestyle="--",
        linewidth=2,
        label=f"H={H:.2f}",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Scale (s)")
    ax.set_ylabel("DFA fluctuation F(s)")
    ax.set_title("DFA of largest-space area")
    ax.legend()

    info = (
        f"H = {H:.3f}\n"
        f"fit range = {fit_dfa['x_min'] * dt:.2f}–{fit_dfa['x_max'] * dt:.2f} s\n"
        f"n = {fit_dfa['n_used']}"
    )

    ax.text(
        0.05,
        0.05,
        info,
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
        va="bottom",
    )

    out_dfa_fig = (
        fig_dir
        / f"{match_id}_largest_space_area_dfa_{start_frame}_{end_frame}_step{step}.png"
    )
    fig.savefig(out_dfa_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ===== summary =====
    out_summary = (
        fig_dir
        / f"{match_id}_largest_space_temporal_scaling_summary_"
        f"{start_frame}_{end_frame}_step{step}.txt"
    )

    out_summary.write_text(
        "Largest-space temporal scaling analysis\n"
        "======================================\n\n"

        "Basic information\n"
        "-----------------\n"
        f"match_id = {match_id}\n"
        f"step = {step}\n"
        f"fps = {fps}\n"
        f"dt = {dt:.3f} s\n"
        f"n_samples = {len(area)}\n\n"

        "Largest-space area statistics\n"
        "-----------------------------\n"
        f"min = {np.min(area):.3f}\n"
        f"median = {np.median(area):.3f}\n"
        f"mean = {np.mean(area):.3f}\n"
        f"std = {np.std(area):.3f}\n"
        f"max = {np.max(area):.3f}\n\n"

        "Increment statistics\n"
        "--------------------\n"
        f"mean = {np.mean(abs_d_area):.3f}\n"
        f"median = {np.median(abs_d_area):.3f}\n"
        f"std = {np.std(abs_d_area):.3f}\n"
        f"95 percentile = {np.percentile(abs_d_area,95):.3f}\n"
        f"99 percentile = {np.percentile(abs_d_area,99):.3f}\n"
        f"max = {np.max(abs_d_area):.3f}\n\n"

        "Power spectrum\n"
        "--------------\n"
        f"beta = {fit_psd['beta']:.4f}\n"
        f"slope = {fit_psd['slope']:.4f}\n"
        f"fit range = {fit_psd['x_min']} - {fit_psd['x_max']} Hz\n"
        f"n_fit = {fit_psd['n_used']}\n\n"

            "Increment power spectrum\n"
        "------------------------\n"
        f"beta = {fit_psd_inc['beta']:.4f}\n"
        f"slope = {fit_psd_inc['slope']:.4f}\n"
        f"R2 = {fit_psd_inc['r2']:.4f}\n"
        f"fit range = {fit_psd_inc['x_min']} - {fit_psd_inc['x_max']} Hz\n"
        f"n_fit = {fit_psd_inc['n_used']}\n\n"

        "DFA\n"
        "---\n"
        f"H = {fit_dfa['slope']:.4f}\n"
        f"fit range = {fit_dfa['x_min']*dt:.2f} - {fit_dfa['x_max']*dt:.2f} s\n"
        f"n_fit = {fit_dfa['n_used']}\n",
        encoding="utf-8",
    )

    print("\nsaved:")
    print(out_ts)
    print(out_inc_csv)
    print(out_inc_fig)
    print(out_psd_csv)
    print(out_psd_fig)
    print(out_psd_inc_csv)
    print(out_psd_inc_fig)
    print(out_acf_csv)
    print(out_acf_fig)
    print(out_dfa_csv)
    print(out_dfa_fig)
    print(out_summary)


if __name__ == "__main__":
    main()