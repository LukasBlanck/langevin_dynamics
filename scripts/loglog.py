# threshold_scaling.py
#
# Investigate whether different energy thresholds share
# a common propagation scaling law.
#
# For each threshold:
#   1. Detect all spatial threshold crossings.
#   2. Calculate their arithmetic mean.
#   3. Calculate their population variance.
#   4. Plot both quantities as functions of time.
#
# The crossing between sites 0 and 1 is excluded,
# matching the original analysis.
#

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ENERGY_THRESHOLDS = [
    1.1,
    1.2,
    1.3,
    1.4,
    1.5,
    1.6
]


# ============================================================
# THRESHOLD STATISTICS
# ============================================================

def threshold_statistics(
    heat_values,
    spatial_values,
    threshold,
):
    """
    Calculate the arithmetic mean and population variance
    of all spatial threshold-border positions.

    Parameters
    ----------
    heat_values : ndarray, shape (N_sites, N_times)
        Ensemble-averaged local energy.

    spatial_values : ndarray, shape (N_sites,)
        Spatial coordinates.

    threshold : float
        Energy threshold.

    Returns
    -------
    mean : ndarray, shape (N_times,)
        Arithmetic mean of border positions.

    variance : ndarray, shape (N_times,)
        Population variance of border positions.

    count : ndarray, shape (N_times,)
        Number of detected borders.
    """

    heat_values = np.asarray(heat_values)
    spatial_values = np.asarray(
        spatial_values,
        dtype=float,
    )

    n_sites, n_times = heat_values.shape

    # --------------------------------------------------------
    # 1. Identify active sites
    # --------------------------------------------------------

    active = (
        np.isfinite(heat_values)
        & (heat_values >= threshold)
    )

    # --------------------------------------------------------
    # 2. Identify threshold crossings
    # --------------------------------------------------------

    crossings = active[:-1, :] != active[1:, :]

    # Exclude the crossing between sites 0 and 1.
    first_pair = (
        (spatial_values[:-1] == 0)
        & (spatial_values[1:] == 1)
    )

    crossings[first_pair, :] = False

    # Exclude crossings involving nonfinite values.
    finite_pairs = (
        np.isfinite(heat_values[:-1, :])
        & np.isfinite(heat_values[1:, :])
    )

    crossings &= finite_pairs

    # --------------------------------------------------------
    # 3. Calculate border positions
    # --------------------------------------------------------

    border_positions = (
        spatial_values[:-1]
        + spatial_values[1:]
    ) / 2.0

    # --------------------------------------------------------
    # 4. Calculate mean and variance
    # --------------------------------------------------------

    mean = np.full(n_times, np.nan)
    variance = np.full(n_times, np.nan)

    count = crossings.sum(axis=0)

    for t in range(n_times):

        positions = border_positions[
            crossings[:, t]
        ]

        if positions.size == 0:
            continue

        mean[t] = np.mean(positions)

        variance[t] = np.var(
            positions,
            ddof=0,
        )

    return mean, variance, count


# ============================================================
# PLOTTING
# ============================================================

def plot_threshold_scaling(
    path,
    variable=None,
    thresholds=None,
    loglog=False,
    time_threshold=None,
    output=None,
):
    """
    Plot mean and variance of threshold-border positions
    for several energy thresholds.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    if thresholds is None:
        thresholds = ENERGY_THRESHOLDS

    with xr.open_dataset(
        path,
        decode_times=False,
    ) as ds:

        # ----------------------------------------------------
        # 1. Select variable
        # ----------------------------------------------------

        if variable is None:

            data_vars = list(ds.data_vars)

            if len(data_vars) != 1:
                raise ValueError(
                    "Specify --variable when the NetCDF "
                    "file contains multiple data variables."
                )

            variable = data_vars[0]

        if variable not in ds:
            raise KeyError(
                f"Variable '{variable}' not found."
            )

        da = ds[variable]

        if "time" not in da.dims:
            raise ValueError(
                "Selected variable has no time dimension."
            )

        spatial_dims = [
            dim for dim in da.dims
            if dim != "time"
        ]

        if len(spatial_dims) != 1:
            raise ValueError(
                "Expected a variable with dimensions "
                "(time, site) or (site, time)."
            )

        spatial_dim = spatial_dims[0]

        # ----------------------------------------------------
        # 2. Optional time restriction
        # ----------------------------------------------------

        if time_threshold is not None:

            da = da.where(
                da["time"] < time_threshold,
                drop=True,
            )

        # ----------------------------------------------------
        # 3. Extract data
        # ----------------------------------------------------

        heat = da.transpose(
            spatial_dim,
            "time",
        )

        heat_values = np.asarray(
            heat.values
        )

        time_values = np.asarray(
            da["time"].values
        )

        spatial_values = np.asarray(
            da[spatial_dim].values
        )

        if time_values.size == 0:
            raise ValueError(
                "No time values remain after filtering."
            )

        # ----------------------------------------------------
        # 4. Create figure
        # ----------------------------------------------------

        fig, (ax_mean, ax_var) = plt.subplots(
            2,
            1,
            figsize=(10, 8),
            sharex=True,
        )

        colors = plt.cm.viridis(
            np.linspace(
                0.1,
                0.9,
                len(thresholds),
            )
        )

        # ----------------------------------------------------
        # 5. Process every threshold
        # ----------------------------------------------------

        for threshold, color in zip(
            thresholds,
            colors,
        ):

            mean, variance, count = (
                threshold_statistics(
                    heat_values,
                    spatial_values,
                    threshold,
                )
            )

            # Exclude invalid values on logarithmic axes.
            if loglog:

                valid_mean = (
                    np.isfinite(mean)
                    & (mean > 0)
                    & (time_values > 0)
                )

                valid_var = (
                    np.isfinite(variance)
                    & (variance > 0)
                    & (time_values > 0)
                )

            else:

                valid_mean = np.isfinite(mean)

                valid_var = np.isfinite(variance)

            # Mean
            ax_mean.plot(
                time_values[valid_mean],
                mean[valid_mean],
                color=color,
                linewidth=1.5,
                label=fr"$E_{{th}}={threshold:g}$",
            )

            # Variance
            ax_var.plot(
                time_values[valid_var],
                variance[valid_var],
                color=color,
                linewidth=1.5,
                label=fr"$E_{{th}}={threshold:g}$",
            )

            print(
                f"Threshold {threshold:g}: "
                f"{np.count_nonzero(count)} "
                f"time points with crossings"
            )

        # ----------------------------------------------------
        # 6. Axis scaling
        # ----------------------------------------------------

        if loglog:

            ax_mean.set_xscale("log")
            ax_mean.set_yscale("log")

            ax_var.set_xscale("log")
            ax_var.set_yscale("log")

        # ----------------------------------------------------
        # 7. Labels
        # ----------------------------------------------------

        ax_mean.set_ylabel(
            r"Mean border position $\mu_\theta(t)$"
        )

        ax_var.set_ylabel(
            r"Border-position variance $\sigma_\theta^2(t)$"
        )

        ax_var.set_xlabel("Time")

        ax_mean.set_title(
            "Arithmetic mean of threshold-border positions"
        )

        ax_var.set_title(
            "Variance of threshold-border positions"
        )

        for ax in (ax_mean, ax_var):

            ax.grid(
                True,
                which="both",
                alpha=0.3,
            )

            ax.legend(
                loc="best",
                fontsize=9,
            )

        fig.suptitle(
            f"Energy-threshold scaling analysis\n"
            f"{variable}",
            fontsize=13,
        )

        fig.tight_layout()

        # ----------------------------------------------------
        # 8. Save or display
        # ----------------------------------------------------

        if output:

            fig.savefig(
                output,
                dpi=300,
                bbox_inches="tight",
            )

            print(
                f"Saved plot to {output}"
            )

        else:

            plt.show()


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare threshold-border mean and variance "
            "for several energy thresholds."
        )
    )

    parser.add_argument(
        "path",
        help="Path to NetCDF file.",
    )

    parser.add_argument(
        "--variable",
        "-v",
        default=None,
        help="Energy variable to analyze.",
    )

    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=ENERGY_THRESHOLDS,
        help=(
            "Energy thresholds. "
            "Default: values defined in ENERGY_THRESHOLDS."
        ),
    )

    parser.add_argument(
        "--loglog",
        action="store_true",
        help="Use logarithmic x- and y-axes.",
    )

    parser.add_argument(
        "--time-threshold",
        type=float,
        default=None,
        help="Only analyze times below this value.",
    )

    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output image path.",
    )

    args = parser.parse_args()

    plot_threshold_scaling(
        path=args.path,
        variable=args.variable,
        thresholds=args.thresholds,
        loglog=args.loglog,
        time_threshold=args.time_threshold,
        output=args.output,
    )


if __name__ == "__main__":
    main()