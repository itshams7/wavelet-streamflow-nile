"""
Leakage-controlled validation for the Nile streamflow project.

Run from the repository root:
    pip install -r requirements.txt
    python analysis/corrected_evaluation.py

Design:
- Keep the original observed discharge as the sole prediction target.
- Split chronologically by target date.
- Build wavelet features independently inside each 12-month input window.
  No future observation is used to transform a training or test window.
- Fit feature and target scalers on training samples only.
- Evaluate raw-input MLP, wavelet-filtered-input MLP, and persistence
  against the same observed test targets.
- For missing-input experiments, mask predictors only. Original observed
  target values remain untouched as ground truth. Imputation is causal
  (forward fill, then a training-only median fallback).
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results" / "corrected_evaluation"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

STATIONS = ["Khartoum", "Sennar", "Roseires", "Dongola", "Malakal"]
HORIZONS = [1, 3, 6, 12]
LOOKBACK = 12
TRAIN_FRACTION = 0.80
RANDOM_STATE = 42


def load_station(name):
    path = DATA_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the GRDC station file in data/."
        )
    frame = pd.read_csv(path, sep=";", comment="#", na_values=[-999.000, "-999.000"])
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    date_col = next(c for c in frame.columns if "yyyy-mm-dd" in c or c == "date")
    original_col = next(c for c in frame.columns if "original" in c)
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame[original_col] = pd.to_numeric(frame[original_col], errors="coerce")
    frame = frame[[date_col, original_col]].dropna(subset=[date_col]).sort_values(date_col)
    frame = frame.rename(columns={date_col: "date", original_col: "discharge"})
    frame = frame.drop_duplicates("date").reset_index(drop=True)
    return frame


def wavelet_filter_window(window):
    """Denoise one historical window only; never sees the forecast target."""
    x = np.asarray(window, dtype=float)
    if len(x) < 8 or not np.all(np.isfinite(x)):
        return x.copy()
    wavelet = pywt.Wavelet("db2")  # db2 supports a level-1 transform on a 12-month window
    level = min(1, pywt.dwt_max_level(len(x), wavelet.dec_len))
    if level < 1:
        return x.copy()
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    detail = coeffs[-1]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(max(len(x), 2)))
    filtered = coeffs.copy()
    filtered[-1] = pywt.threshold(detail, threshold, mode="soft")
    reconstructed = pywt.waverec(filtered, wavelet, mode="symmetric")
    return reconstructed[:len(x)]


def make_samples(values, dates, horizon, split_index):
    X_raw, X_wave, y, target_idx = [], [], [], []
    for target in range(LOOKBACK + horizon - 1, len(values)):
        start = target - horizon - LOOKBACK + 1
        end = target - horizon + 1
        window = values[start:end]
        target_value = values[target]
        if len(window) != LOOKBACK or not np.all(np.isfinite(window)):
            continue
        if not np.isfinite(target_value):
            continue
        X_raw.append(window)
        X_wave.append(wavelet_filter_window(window))
        y.append(target_value)
        target_idx.append(target)
    return (np.asarray(X_raw), np.asarray(X_wave), np.asarray(y),
            np.asarray(target_idx, dtype=int))


def fit_predict(X_train, y_train, X_test):
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=RANDOM_STATE,
        early_stopping=False,
        tol=1e-5,
    )
    model.fit(x_scaler.transform(X_train), y_scaler.transform(y_train.reshape(-1, 1)).ravel())
    prediction_scaled = model.predict(x_scaler.transform(X_test))
    return y_scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()


def scores(observed, predicted):
    return {
        "nse": float(1 - np.sum((observed - predicted) ** 2) /
                     np.sum((observed - np.mean(observed)) ** 2)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "mae": float(mean_absolute_error(observed, predicted)),
        "r2": float(r2_score(observed, predicted)),
    }


def run_forecasting():
    rows = []
    for station in STATIONS:
        frame = load_station(station)
        values = frame["discharge"].to_numpy(dtype=float)
        split_idx = int(len(values) * TRAIN_FRACTION)
        for horizon in HORIZONS:
            X_raw, X_wave, y, target_idx = make_samples(
                values, frame["date"].to_numpy(), horizon, split_idx
            )
            train = target_idx < split_idx
            test = target_idx >= split_idx
            if train.sum() < 50 or test.sum() < 10:
                warnings.warn(f"Insufficient samples for {station}, horizon={horizon}")
                continue

            y_train, y_test = y[train], y[test]
            raw_pred = fit_predict(X_raw[train], y_train, X_raw[test])
            wave_pred = fit_predict(X_wave[train], y_train, X_wave[test])
            persistence_pred = X_raw[test, -1]

            for model_name, prediction in [
                ("Persistence", persistence_pred),
                ("Raw-input MLP", raw_pred),
                ("Wavelet-window MLP", wave_pred),
            ]:
                row = {
                    "station": station,
                    "horizon_months": horizon,
                    "model": model_name,
                    "n_train": int(train.sum()),
                    "n_test": int(test.sum()),
                    "test_start": str(frame["date"].iloc[split_idx].date()),
                }
                row.update(scores(y_test, prediction))
                rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "forecast_metrics.csv", index=False)
    if not result.empty:
        plot_forecast_results(result)
    return result


def plot_forecast_results(result):
    one = result[result["horizon_months"] == 1]
    pivot = one.pivot(index="station", columns="model", values="nse")
    ax = pivot.plot(kind="bar", figsize=(11, 6), width=0.78)
    ax.set_ylabel("Nash-Sutcliffe Efficiency (NSE)")
    ax.set_xlabel("")
    ax.set_title("One-month forecasting: common observed-discharge target")
    ax.axhline(0, linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corrected_one_month_nse.png", dpi=220)
    plt.close()

    horizons = result[result["model"] == "Wavelet-window MLP"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for station, group in horizons.groupby("station"):
        group = group.sort_values("horizon_months")
        ax.plot(group["horizon_months"], group["nse"], marker="o", label=station)
    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel("NSE against original observed discharge")
    ax.set_title("Wavelet-window MLP across forecast horizons")
    ax.set_xticks(HORIZONS)
    ax.grid(alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corrected_multihorizon_nse.png", dpi=220)
    plt.close()


def causal_impute(window, fallback):
    """Forward-fill within a historical window; no backward/future filling."""
    s = pd.Series(np.asarray(window, dtype=float))
    return s.ffill().fillna(fallback).to_numpy(dtype=float)


def run_missing_input_experiment(repeats=3):
    """
    Simulated missingness affects historical predictors only.
    The forecast target remains the original observed discharge value.
    Results are averaged over repeated masks and are not gap-reconstruction
    accuracy scores.
    """
    rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    for station in STATIONS:
        frame = load_station(station)
        values = frame["discharge"].to_numpy(dtype=float)
        split_idx = int(len(values) * TRAIN_FRACTION)
        for horizon in [1]:
            X_raw, X_wave, y, target_idx = make_samples(
                values, frame["date"].to_numpy(), horizon, split_idx
            )
            train = target_idx < split_idx
            test = target_idx >= split_idx
            if train.sum() < 50 or test.sum() < 10:
                continue
            fallback = float(np.nanmedian(values[:split_idx]))
            for pct in [0.10, 0.20, 0.30, 0.40]:
                for mode in ["random", "contiguous"]:
                    rep_scores = []
                    for rep in range(repeats):
                        raw_windows = X_raw.copy()
                        for row_idx in range(len(raw_windows)):
                            n_mask = int(round(LOOKBACK * pct))
                            if n_mask == 0:
                                continue
                            if mode == "random":
                                cols = rng.choice(LOOKBACK, n_mask, replace=False)
                            else:
                                start = int(rng.integers(0, LOOKBACK - n_mask + 1))
                                cols = np.arange(start, start + n_mask)
                            raw_windows[row_idx, cols] = np.nan

                        imputed = np.vstack([
                            causal_impute(w, fallback) for w in raw_windows
                        ])
                        wave_windows = np.vstack([
                            wavelet_filter_window(w) for w in imputed
                        ])
                        pred_raw = fit_predict(imputed[train], y[train], imputed[test])
                        pred_wave = fit_predict(wave_windows[train], y[train], wave_windows[test])
                        rep_scores.append((
                            scores(y[test], pred_raw)["nse"],
                            scores(y[test], pred_wave)["nse"],
                        ))
                    arr = np.asarray(rep_scores)
                    rows.append({
                        "station": station,
                        "missing_pct": int(pct * 100),
                        "pattern": mode,
                        "repeats": repeats,
                        "raw_mlp_nse_mean": float(arr[:, 0].mean()),
                        "raw_mlp_nse_sd": float(arr[:, 0].std(ddof=1)) if repeats > 1 else 0.0,
                        "wavelet_mlp_nse_mean": float(arr[:, 1].mean()),
                        "wavelet_mlp_nse_sd": float(arr[:, 1].std(ddof=1)) if repeats > 1 else 0.0,
                        "target": "original observed discharge",
                    })
    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "missing_input_metrics.csv", index=False)
    return result


def main():
    print("Loading GRDC station records and running leakage-controlled validation.")
    print("Original observed discharge is the common target for every model.")
    forecast = run_forecasting()
    print("\nFORECAST RESULTS")
    print(forecast.to_string(index=False) if not forecast.empty else "No valid forecast results.")
    robustness = run_missing_input_experiment()
    print("\nMISSING-INPUT RESULTS")
    print(robustness.to_string(index=False) if not robustness.empty else "No robustness results.")
    print(f"\nOutputs saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()
