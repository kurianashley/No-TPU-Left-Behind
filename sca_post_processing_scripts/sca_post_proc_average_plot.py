"""
sca_post_proc_average_plot.py
=============================
Standalone Python plotting and analysis script for SCA trace sets.

Design
------
* Reads pre-existing aligned waveform TRS and TVLA TVAL TRS files.
* Does NOT call Inspector or run any alignment or TVLA stages.
* Fails immediately (FileNotFoundError) if either required input file is missing.
* Generates mean and TVLA plot-window figures for each active descriptor.

Dependencies
------------
  numpy, matplotlib, trsfile  (pip install numpy matplotlib trsfile)

Usage
-----
  Edit TRS_DIR_MAIN and the descriptor below, then run:
      python sca_post_proc_average_plot.py
"""

####################################################################
# IMPORTS
####################################################################
import os
import sys
import math
import csv
import json
import re
import logging
import traceback
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe on headless machines
matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.size"] = 50
matplotlib.rcParams["font.weight"] = "bold"
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Calibri", "Arial", "DejaVu Sans"]
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import trsfile
from trsfile import Header, Trace

####################################################################
# USER SETTINGS
####################################################################
TRS_DIR_MAIN = r"sample_trace/"

# ------------------------------------------------------------------
# TRS DESCRIPTOR LIST  (EDIT THIS)
#
# Each dict drives one plotting run.
#
# Required keys
# -------------
#   name                        Human-readable label used in log output and
#                               default output directory names.
#   aligned_input_trs           Path to the aligned waveform TRS (must contain
#                               TVLA:SET_INDEX trace parameters).
#                               Relative paths are resolved against TRS_DIR_MAIN.
#   tvla_tval_input_trs         Path to the Inspector TVLA TVAL output TRS
#                               (single trace containing per-sample t-values).
#                               Relative paths are resolved against TRS_DIR_MAIN.
#   enable_plotting             Set False to skip this entry without error.
#
# Window keys
# -----------
#   plot_window_start           Absolute sample index of the first sample to plot.
#   plot_window_num_samples     Number of samples to include in the plot window.
#   plot_win_<N>_start          Optional multi-window alternative to
#                               plot_window_start, where <N> is 1, 2, 3, ...
#   plot_win_<N>_num_samples    Optional multi-window alternative to
#                               plot_window_num_samples.
#                               Example:
#                                 plot_win_1_start=1000
#                                 plot_win_1_num_samples=7000
#                                 plot_win_2_start=25000
#                                 plot_win_2_num_samples=12000
#                               If any plot_win_<N>_* keys are present, they
#                               take precedence over the legacy single-window
#                               plot_window_* keys.
# Reading limits  (optional, defaults shown)
# ------------------------------------------
#   plot_first_trace_index      First trace index to read (default 0).
#   mean_waveform_n             Number of traces per class used to build the
#                               plot-window mean traces for both the Fixed and
#                               Random sets. Accepts either a positive integer
#                               or the string "all" to use every available
#                               trace from that class. (default 20_000)
#
# Plot controls  (optional, defaults shown)
# -----------------------------------------
#   plot_tvla_threshold         Threshold line drawn on TVLA plots (default 4.5).
#   plot_win_for_tvla           Optional window label whose plot window should
#                               be used for scalar TVLA metrics such as TVLA
#                               peak. Example: "plot_win_2". When omitted,
#                               metrics are computed for every plotted window.
#   plot_win_time_x_axis_unit   Optional descriptor-level default for all plot
#                               windows.
#                               Allowed: "auto_us_ms", "us", or "ms".
#                               "auto_us_ms" chooses ms for windows >= 1 ms,
#                               otherwise us.
#   plot_win_<N>_time_x_axis_unit
#                               Optional per-window override for plot_win_<N>.
#                               Example: plot_win_2_time_x_axis_unit="us".
#   plot_window_time_x_axis_unit
#                               Optional legacy single-window equivalent.
#   plot_win_<N>_time_per_sample_s
#   plot_win_<N>_time_per_sample_ms
#   plot_win_<N>_time_per_sample_us
#   plot_win_<N>_time_per_sample_ns
#                               Optional per-window sample-to-time override.
#                               Use only when the aligned TRS metadata does not
#                               contain a valid SCALE_X. Example:
#                                 plot_win_1_time_per_sample_us=1.0
#                               Descriptor-level defaults are also supported:
#                                 plot_win_time_per_sample_us=1.0
#                               Legacy single-window keys are also supported:
#                                 plot_window_time_per_sample_us=1.0
#   plot_win_x_y_major_tick_bins
#                               Optional descriptor-level default for all plot
#                               windows: [x_major_bins, y_major_bins].
#                               Example: [30, 8].
#   plot_win_<N>_x_y_major_tick_bins
#                               Optional per-window override for plot_win_<N>.
#                               Example: plot_win_2_x_y_major_tick_bins=[40, 12].
#   plot_window_x_y_major_tick_bins
#                               Optional legacy single-window equivalent.
#   plot_output_dir             Output directory.  None = auto-derive from the
#                               descriptor name (fallback: aligned_input_trs stem).
# ------------------------------------------------------------------
# TRS DESCRIPTOR LIST
#
# Each descriptor drives one plotting run. Relative TRS paths are resolved
# against TRS_DIR_MAIN. The single example below matches the 50-trace MNIST
# MLP run used by sca_post_proc_static_align_tvla.py.
# ------------------------------------------------------------------
TRS_DESCRIPTOR = [
    {
        "name":                             "ns_bl_mnist_784_100_10_etpu_exp1_run1_50_full",
        "aligned_input_trs":                "ns_bl_mnist_784_100_10_etpu_exp1_run1_50 + StaticAlign_input_layer2.trs",
        "tvla_tval_input_trs":              "ns_bl_mnist_784_100_10_etpu_exp1_run1_50 + StaticAlign_input_layer2 + Tvla T-test.trs",
        "enable_plotting":                  True,
        "enable_tvla_window_rms_score":     True,
        "plot_first_trace_index":           0,
        "mean_waveform_n":                  50,
        "plot_tvla_threshold":              4.5,
        "plot_win_for_tvla":                "plot_win_1",
        "plot_win_1_start":                 348283,
        "plot_win_1_num_samples":           13831,
        "plot_win_1_x_y_major_tick_bins":   [10, 8],
        "plot_win_1_time_x_axis_unit":      "us",
        "plot_win_1_time_per_sample_ns":    0.8,
        "plot_output_dir":                  None,
    },
]

####################################################################
# INTERNAL SETTINGS
####################################################################
# X-axis plots are always rendered in time units.
# Default time x-axis unit policy when no per-window descriptor option is provided.
# Allowed values:
#   "auto_us_ms" : use milliseconds for windows >= 1 ms, otherwise microseconds
#   "us"         : always plot time in microseconds
#   "ms"         : always plot time in milliseconds
GLOBAL_DEFAULT_TIME_X_AXIS_UNIT = "auto_us_ms"
GLOBAL_X_AXIS_MAJOR_TICK_BINS = 25
GLOBAL_Y_AXIS_MAJOR_TICK_BINS = 10

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT_STEM = Path(__file__).stem
LOG_DIR = SCRIPT_DIR / "sca_post_proc_logs"
LOG_DIR.mkdir(exist_ok=True)
PLOTS_DIR = SCRIPT_DIR / "sca_post_proc_plots"
PLOTS_DIR.mkdir(exist_ok=True)
LOG_FILE = str(LOG_DIR / f"{SCRIPT_STEM}.log")
SUMMARY_CSV_FILE = os.path.join(
    PLOTS_DIR,
    "tvla_window_score_summary.csv",
)

####################################################################
# LOGGING
#####################################################################
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("post_proc_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


logger = setup_logging()


def log_banner(title: str) -> None:
    line = "=" * 78
    logger.info(line)
    logger.info(title)
    logger.info(line)


####################################################################
# PATH RESOLUTION
####################################################################
def resolve_plot_paths(d: dict) -> dict:
    """
    Returns a copy of *d* with all path fields resolved to absolute paths.
    Relative paths for aligned_input_trs and tvla_tval_input_trs are resolved
    against TRS_DIR_MAIN. If TRS_DIR_MAIN is itself relative, it is interpreted
    relative to this script's directory so the script behaves consistently
    regardless of the shell working directory. plot_output_dir is derived from
    the descriptor name (fallback: aligned TRS stem) when left as None.
    """
    d = dict(d)
    trs_root = str(TRS_DIR_MAIN)
    if not os.path.isabs(trs_root):
        trs_root = os.path.join(str(SCRIPT_DIR), trs_root)

    for key in ("aligned_input_trs", "tvla_tval_input_trs"):
        raw = d[key]
        if not os.path.isabs(raw):
            raw = os.path.join(trs_root, raw)
        d[key] = os.path.abspath(os.path.normpath(raw))

    if d.get("plot_output_dir") is None:
        stem = Path(d["aligned_input_trs"]).stem
        raw_label = str(d.get("name") or stem).strip()
        safe_label = "".join(
            ch if ch not in '<>:"/\\|?*' else "_"
            for ch in raw_label
        ).rstrip(" .")
        if not safe_label:
            safe_label = stem
        d["plot_output_dir"] = str(
            PLOTS_DIR / safe_label
        )

    d["plot_output_dir"] = os.path.abspath(os.path.normpath(d["plot_output_dir"]))
    return d



def parse_x_y_major_tick_bins(raw_value, descriptor_name: str, key_name: str) -> Tuple[int, int]:
    """
    Parses a descriptor tick-bin option of the form [x_bins, y_bins].

    The values control MaxNLocator(nbins=...) for the plotted x/y major ticks.
    They must be positive integers.
    """
    if raw_value is None:
        return int(GLOBAL_X_AXIS_MAJOR_TICK_BINS), int(GLOBAL_Y_AXIS_MAJOR_TICK_BINS)

    if not isinstance(raw_value, (list, tuple)) or len(raw_value) != 2:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}={raw_value!r}. "
            "Expected a two-element list/tuple: [x_major_tick_bins, y_major_tick_bins]."
        )

    try:
        x_bins = int(raw_value[0])
        y_bins = int(raw_value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}={raw_value!r}. "
            "Both x and y major tick bin values must be integers."
        ) from exc

    if x_bins < 2:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}[0]={x_bins}. "
            "x major tick bins must be >= 2."
        )
    if y_bins < 2:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}[1]={y_bins}. "
            "y major tick bins must be >= 2."
        )

    return x_bins, y_bins


def resolve_window_x_y_major_tick_bins(
    d: dict,
    window_index: Optional[int] = None,
) -> dict:
    """
    Resolves the x/y major tick-bin configuration for one plot window.

    Supported descriptor keys:
      - plot_win_x_y_major_tick_bins = [x_bins, y_bins]
          Descriptor-level default for every plot window.
      - plot_win_<N>_x_y_major_tick_bins = [x_bins, y_bins]
          Per-window override for multi-window descriptors.
      - plot_window_x_y_major_tick_bins = [x_bins, y_bins]
          Legacy single-window equivalent.

    Precedence:
      per-window key > legacy single-window key > descriptor-level key > globals.
    """
    descriptor_name = d.get("name", "<unnamed>")

    candidate_keys = []
    if window_index is not None:
        candidate_keys.append(f"plot_win_{int(window_index)}_x_y_major_tick_bins")
    else:
        candidate_keys.append("plot_window_x_y_major_tick_bins")

    # Also allow the legacy single-window key to be used as a descriptor default.
    candidate_keys.append("plot_window_x_y_major_tick_bins")
    candidate_keys.append("plot_win_x_y_major_tick_bins")

    for key_name in candidate_keys:
        if key_name in d and d.get(key_name) is not None:
            x_bins, y_bins = parse_x_y_major_tick_bins(
                d.get(key_name),
                descriptor_name=descriptor_name,
                key_name=key_name,
            )
            return {
                "x_major_tick_bins": x_bins,
                "y_major_tick_bins": y_bins,
                "tick_bins_source": key_name,
            }

    return {
        "x_major_tick_bins": int(GLOBAL_X_AXIS_MAJOR_TICK_BINS),
        "y_major_tick_bins": int(GLOBAL_Y_AXIS_MAJOR_TICK_BINS),
        "tick_bins_source": "global_defaults",
    }


def normalize_time_x_axis_unit_policy(
    raw_value,
    descriptor_name: str,
    key_name: str,
) -> str:
    """Normalizes a time x-axis unit policy to auto_us_ms, us, or ms."""
    value = str(raw_value).strip().lower()
    if value in {"auto", "auto_us_ms", "us_ms", "ms_us"}:
        return "auto_us_ms"
    if value in {"microsecond", "microseconds", "µs", "us"}:
        return "us"
    if value in {"millisecond", "milliseconds", "ms"}:
        return "ms"
    raise ValueError(
        f"Descriptor {descriptor_name!r} has invalid {key_name}={raw_value!r}. "
        "Expected one of: 'auto_us_ms', 'us', or 'ms'."
    )


def resolve_window_time_x_axis_unit(
    d: dict,
    window_index: Optional[int] = None,
) -> dict:
    """
    Resolves the time x-axis unit policy for one plot window.

    Supported descriptor keys:
      - plot_win_time_x_axis_unit = "auto_us_ms" | "us" | "ms"
      - plot_win_<N>_time_x_axis_unit = "auto_us_ms" | "us" | "ms"
      - plot_window_time_x_axis_unit = "auto_us_ms" | "us" | "ms"

    Precedence:
      per-window key > legacy single-window key > descriptor-level key > global default.
    """
    descriptor_name = d.get("name", "<unnamed>")
    candidate_keys = []
    if window_index is not None:
        candidate_keys.append(f"plot_win_{int(window_index)}_time_x_axis_unit")
    else:
        candidate_keys.append("plot_window_time_x_axis_unit")

    candidate_keys.append("plot_window_time_x_axis_unit")
    candidate_keys.append("plot_win_time_x_axis_unit")

    for key_name in candidate_keys:
        if key_name in d and d.get(key_name) is not None:
            return {
                "time_x_axis_unit_policy": normalize_time_x_axis_unit_policy(
                    d.get(key_name),
                    descriptor_name=descriptor_name,
                    key_name=key_name,
                ),
                "time_x_axis_unit_source": key_name,
            }

    return {
        "time_x_axis_unit_policy": normalize_time_x_axis_unit_policy(
            GLOBAL_DEFAULT_TIME_X_AXIS_UNIT,
            descriptor_name=descriptor_name,
            key_name="GLOBAL_DEFAULT_TIME_X_AXIS_UNIT",
        ),
        "time_x_axis_unit_source": "global_default",
    }



def parse_time_per_sample_seconds(
    raw_value,
    descriptor_name: str,
    key_name: str,
    unit_name: str,
) -> float:
    """Parses an explicit sample-period override and returns seconds/sample."""
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}={raw_value!r}. "
            "The sample-period override must be a positive number."
        ) from exc

    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"Descriptor {descriptor_name!r} has invalid {key_name}={raw_value!r}. "
            "The sample-period override must be finite and > 0."
        )

    unit_to_seconds = {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
    }
    return value * unit_to_seconds[unit_name]


def resolve_window_time_per_sample_override(
    d: dict,
    window_index: Optional[int] = None,
) -> dict:
    """
    Resolves an optional explicit sample-to-time scale for one plot window.

    This is only needed when the aligned TRS file does not contain a usable
    Header.SCALE_X value. Supported keys are:
      - plot_win_<N>_time_per_sample_s/ms/us/ns
      - plot_window_time_per_sample_s/ms/us/ns
      - plot_win_time_per_sample_s/ms/us/ns
    """
    descriptor_name = d.get("name", "<unnamed>")
    unit_suffixes = ("s", "ms", "us", "ns")

    candidate_keys = []
    if window_index is not None:
        for unit in unit_suffixes:
            candidate_keys.append((f"plot_win_{int(window_index)}_time_per_sample_{unit}", unit))
    else:
        for unit in unit_suffixes:
            candidate_keys.append((f"plot_window_time_per_sample_{unit}", unit))

    for unit in unit_suffixes:
        candidate_keys.append((f"plot_window_time_per_sample_{unit}", unit))
    for unit in unit_suffixes:
        candidate_keys.append((f"plot_win_time_per_sample_{unit}", unit))

    for key_name, unit_name in candidate_keys:
        if key_name in d and d.get(key_name) is not None:
            return {
                "time_per_sample_seconds_override": parse_time_per_sample_seconds(
                    d.get(key_name),
                    descriptor_name=descriptor_name,
                    key_name=key_name,
                    unit_name=unit_name,
                ),
                "time_per_sample_source": key_name,
            }

    return {
        "time_per_sample_seconds_override": None,
        "time_per_sample_source": None,
    }

def extract_plot_windows(d: dict) -> list[dict]:
    """
    Returns the plotting windows configured for a descriptor.

    Supported formats:
      1. Legacy single-window keys:
           plot_window_start
           plot_window_num_samples
      2. Multi-window keys:
           plot_win_<N>_start
           plot_win_<N>_num_samples

    If any multi-window keys are present, they take precedence over the legacy
    single-window keys.
    """
    multi_windows = {}
    for key, value in d.items():
        match = re.fullmatch(r"plot_win_(\d+)_(start|num_samples)", str(key))
        if match is None:
            continue
        index = int(match.group(1))
        field = match.group(2)
        multi_windows.setdefault(index, {})[field] = value

    if multi_windows:
        windows = []
        for index in sorted(multi_windows):
            fields = multi_windows[index]
            if "start" not in fields or "num_samples" not in fields:
                raise ValueError(
                    f"Descriptor {d.get('name', '<unnamed>')!r} has incomplete multi-window "
                    f"definition for plot_win_{index}: expected both start and num_samples."
                )
            start = int(fields["start"])
            num_samples = int(fields["num_samples"])
            if start < 0:
                raise ValueError(f"plot_win_{index}_start must be >= 0, got {start}")
            if num_samples <= 0:
                raise ValueError(f"plot_win_{index}_num_samples must be > 0, got {num_samples}")
            tick_bins = resolve_window_x_y_major_tick_bins(d, window_index=index)
            time_unit = resolve_window_time_x_axis_unit(d, window_index=index)
            time_scale_override = resolve_window_time_per_sample_override(d, window_index=index)
            windows.append(
                {
                    "window_index": index,
                    "window_label": f"plot_win_{index}",
                    "window_start": start,
                    "window_num_samples": num_samples,
                    "uses_multi_window_keys": True,
                    "x_major_tick_bins": tick_bins["x_major_tick_bins"],
                    "y_major_tick_bins": tick_bins["y_major_tick_bins"],
                    "tick_bins_source": tick_bins["tick_bins_source"],
                    "time_x_axis_unit_policy": time_unit["time_x_axis_unit_policy"],
                    "time_x_axis_unit_source": time_unit["time_x_axis_unit_source"],
                    "time_per_sample_seconds_override": time_scale_override["time_per_sample_seconds_override"],
                    "time_per_sample_source": time_scale_override["time_per_sample_source"],
                }
            )
        return windows

    if "plot_window_start" not in d or "plot_window_num_samples" not in d:
        raise ValueError(
            f"Descriptor {d.get('name', '<unnamed>')!r} must define either the legacy "
            "plot_window_start/plot_window_num_samples pair or one or more "
            "plot_win_<N>_start/plot_win_<N>_num_samples pairs."
        )

    start = int(d["plot_window_start"])
    num_samples = int(d["plot_window_num_samples"])
    if start < 0:
        raise ValueError(f"plot_window_start must be >= 0, got {start}")
    if num_samples <= 0:
        raise ValueError(f"plot_window_num_samples must be > 0, got {num_samples}")

    tick_bins = resolve_window_x_y_major_tick_bins(d, window_index=None)
    time_unit = resolve_window_time_x_axis_unit(d, window_index=None)
    time_scale_override = resolve_window_time_per_sample_override(d, window_index=None)
    return [
        {
            "window_index": None,
            "window_label": "plot_window",
            "window_start": start,
            "window_num_samples": num_samples,
            "uses_multi_window_keys": False,
            "x_major_tick_bins": tick_bins["x_major_tick_bins"],
            "y_major_tick_bins": tick_bins["y_major_tick_bins"],
            "tick_bins_source": tick_bins["tick_bins_source"],
            "time_x_axis_unit_policy": time_unit["time_x_axis_unit_policy"],
            "time_x_axis_unit_source": time_unit["time_x_axis_unit_source"],
            "time_per_sample_seconds_override": time_scale_override["time_per_sample_seconds_override"],
            "time_per_sample_source": time_scale_override["time_per_sample_source"],
        }
    ]


def resolve_plot_win_for_tvla(
    d: dict,
    windows: list[dict],
) -> Optional[str]:
    """
    Returns the descriptor-selected plot window label used for scalar TVLA
    metrics, or None when every window should compute its own metrics.
    """
    selected_label = d.get("plot_win_for_tvla")
    if selected_label is None:
        return None

    selected_label = str(selected_label).strip()
    valid_labels = {window["window_label"] for window in windows}
    if selected_label not in valid_labels:
        raise ValueError(
            f"Descriptor {d.get('name', '<unnamed>')!r} has plot_win_for_tvla={selected_label!r}, "
            f"but valid window labels are {sorted(valid_labels)}"
        )
    return selected_label


####################################################################
# FAIL-FAST VALIDATION
####################################################################
def validate_plot_inputs(d: dict) -> None:
    """
    Verifies that both required TRS files exist.
    Raises FileNotFoundError immediately if either is missing.
    """
    name = d.get("name", "<unnamed>")
    for key in ("aligned_input_trs", "tvla_tval_input_trs"):
        path = d[key]
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[{name}] Required plotting input not found: {path}"
            )
    windows = extract_plot_windows(d)
    for window in windows:
        resolve_time_x_axis_unit(
            total_span_seconds=1e-3,
            unit_policy=window.get("time_x_axis_unit_policy", GLOBAL_DEFAULT_TIME_X_AXIS_UNIT),
        )
    resolve_plot_win_for_tvla(d, windows)


####################################################################
# TRS READING HELPERS
####################################################################
def trace_is_fixed(trace_obj: Trace) -> bool:
    """
    Returns True when *trace_obj* belongs to the Fixed TVLA set and False when
    it belongs to the Random set.
    """
    params = trace_obj.parameters if hasattr(trace_obj, "parameters") else {}
    found_key = None
    found = None
    for key in params:
        if "tvla" in str(key).lower() and "set" in str(key).lower():
            found_key = key
            found = str(params[key]).strip().lower()
            break
    if found is None:
        raise ValueError(
            "Could not find a TVLA set label parameter in trace parameters.\n"
            f"Available parameters: {list(params.keys())}"
        )

    raw_param = params[found_key]
    if hasattr(raw_param, "value"):
        pval = raw_param.value
        numeric = pval[0] if hasattr(pval, "__len__") else pval
        return int(numeric) == 1
    return found in ("fixed", "1", "true", "yes")


def parse_mean_waveform_n(raw_value) -> Optional[int]:
    """
    Normalizes the mean-waveform descriptor setting.

    Returns
    -------
    int
        Positive traces-per-class limit.
    None
        Use all available traces in each class.
    """
    if isinstance(raw_value, str):
        value = raw_value.strip().lower()
        if value == "all":
            return None
        raw_value = value

    try:
        value_int = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"mean_waveform_n must be a positive integer or 'all', got {raw_value!r}"
        ) from exc

    if value_int < 1:
        raise ValueError(f"mean_waveform_n must be >= 1, got {value_int}")
    return value_int


def source_file_signature(path: str) -> dict:
    """Returns a lightweight signature used to validate cache freshness."""
    return {
        "path": os.path.abspath(path),
        "size": os.path.getsize(path),
        "mtime_ns": os.stat(path).st_mtime_ns,
    }


def get_class_count_cache_path(trs_path: str) -> str:
    """Returns the cache path for aligned-trace Fixed/Random class counts."""
    p = Path(trs_path)
    return str(p.parent / (p.stem + " + ClassCounts.json"))


def load_class_count_cache(trs_path: str) -> Optional[dict]:
    """
    Loads cached Fixed/Random class counts when the cache matches the current
    aligned TRS file signature.
    """
    cache_path = get_class_count_cache_path(trs_path)
    if not os.path.isfile(cache_path):
        return None

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("source_signature") != source_file_signature(trs_path):
            logger.info(f"    Class-count cache stale, rebuilding: {os.path.basename(cache_path)}")
            return None
        logger.info(f"    Class-count cache hit: {os.path.basename(cache_path)}")
        return payload
    except Exception as exc:
        logger.warning(
            f"    Class-count cache unreadable, rebuilding: {os.path.basename(cache_path)} ({exc})"
        )
        return None


def save_class_count_cache(trs_path: str, n_fixed: int, n_random: int, total_traces: int) -> None:
    """Saves Fixed/Random class counts for faster repeat plotting runs."""
    cache_path = get_class_count_cache_path(trs_path)
    payload = {
        "source_signature": source_file_signature(trs_path),
        "total_traces": int(total_traces),
        "n_fixed": int(n_fixed),
        "n_random": int(n_random),
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    logger.info(f"    Saved class-count cache: {os.path.basename(cache_path)}")


def get_total_traces_in_trs(trs_path: str) -> int:
    """Returns the trace count for a TRS file."""
    with trsfile.open(trs_path, "r") as trs:
        return len(trs)


def parse_tvla_title_counts(
    title_text: str,
    aligned_total_traces: Optional[int] = None,
) -> Optional[dict]:
    """
    Parses Fixed/Random class counts from a TVLA trace title.

    Supported examples:
      T-value Fixed vs Random (Traces: 49598_vs_49667)
      T-value Fixed vs Random (Traces: 49598)

    When only one count is present, it is treated as the Fixed count and
    Random is inferred as aligned_total_traces - Fixed.
    """
    title_clean = " ".join(str(title_text or "").split())
    if not title_clean:
        return None

    pair_match = re.search(r"Traces?\s*:\s*(\d+)\s*(?:_vs_|vs|,|/)\s*(\d+)", title_clean, re.IGNORECASE)
    if pair_match is not None:
        n_fixed = int(pair_match.group(1))
        n_random = int(pair_match.group(2))
        if aligned_total_traces is not None and (n_fixed + n_random) != int(aligned_total_traces):
            inferred_random = int(aligned_total_traces) - n_fixed
            if inferred_random < 0:
                raise ValueError(
                    f"TVLA title counts exceed aligned total traces: "
                    f"fixed={n_fixed}, random={n_random}, aligned_total_traces={aligned_total_traces}, "
                    f"title={title_clean!r}"
                )
            return {
                "n_fixed": n_fixed,
                "n_random": inferred_random,
                "source": "tvla_title_pair_fixed_plus_total",
                "title_text": title_clean,
                "title_random_raw": n_random,
            }
        return {
            "n_fixed": n_fixed,
            "n_random": n_random,
            "source": "tvla_title_pair",
            "title_text": title_clean,
        }

    single_match = re.search(r"Traces?\s*:\s*(\d+)", title_clean, re.IGNORECASE)
    if single_match is not None and aligned_total_traces is not None:
        n_fixed = int(single_match.group(1))
        n_random = int(aligned_total_traces) - n_fixed
        if n_random < 0:
            raise ValueError(
                f"TVLA title implied negative random count: fixed={n_fixed}, "
                f"aligned_total_traces={aligned_total_traces}, title={title_clean!r}"
            )
        return {
            "n_fixed": n_fixed,
            "n_random": n_random,
            "source": "tvla_title_fixed_only",
            "title_text": title_clean,
        }

    return None


def extract_tvla_trace_title_counts(
    tval_trs_path: str,
    aligned_trs_path: str,
) -> Optional[dict]:
    """
    Reads the TVLA trace title and extracts Fixed/Random counts when present.
    Falls back to None when the title does not expose usable counts.
    """
    name = os.path.basename(tval_trs_path)
    logger.info(f"  Inspecting TVLA TRS title for class counts: {name}")

    with trsfile.open(tval_trs_path, "r") as trs:
        if len(trs) < 1:
            return None
        trace_title = str(getattr(trs[0], "title", "") or "").strip()

    if not trace_title:
        logger.info("    TVLA trace title is empty; cannot extract class counts.")
        return None

    logger.info(f"    TVLA trace title: {trace_title}")
    aligned_total_traces = get_total_traces_in_trs(aligned_trs_path)
    parsed = parse_tvla_title_counts(
        title_text=trace_title,
        aligned_total_traces=aligned_total_traces,
    )
    if parsed is None:
        logger.info("    TVLA trace title did not contain parseable class counts.")
        return None

    logger.info(
        f"    Parsed counts from TVLA title ({parsed['source']}): "
        f"n_fixed={parsed['n_fixed']}  n_random={parsed['n_random']}"
    )
    if parsed["source"] == "tvla_title_pair_fixed_plus_total":
        logger.info(
            "    TVLA title pair did not match the aligned trace total; "
            f"using Fixed count ({parsed['n_fixed']}) and inferring Random as "
            f"aligned_total_traces - Fixed = {aligned_total_traces} - {parsed['n_fixed']} = {parsed['n_random']} "
            f"(raw title random token was {parsed['title_random_raw']})."
        )
    if parsed["source"] == "tvla_title_fixed_only":
        logger.info(
            f"    Inferred Random count from aligned trace total ({aligned_total_traces}) - "
            f"Fixed count ({parsed['n_fixed']})."
        )

    parsed["total_traces"] = aligned_total_traces
    return parsed


def compute_window_class_means(
    trs_path: str,
    win_start: int,
    win_length: int,
    mean_waveform_n,
    known_class_counts: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Streams an aligned waveform TRS once, counts Fixed/Random traces, and
    computes windowed class means for each set.
    """
    mean_limit = parse_mean_waveform_n(mean_waveform_n)
    requested_label = "all" if mean_limit is None else str(mean_limit)
    logger.info(
        f"  Reading aligned waveform TRS for plot-window class means "
        f"(mean_waveform_n={requested_label}) ..."
    )

    fixed_sum: Optional[np.ndarray] = None
    random_sum: Optional[np.ndarray] = None
    n_fixed_total = 0
    n_random_total = 0
    n_fixed_used = 0
    n_random_used = 0
    effective_win_length = win_length
    counts_source = None
    counts_cache = None
    if known_class_counts is not None:
        n_fixed_total = int(known_class_counts["n_fixed"])
        n_random_total = int(known_class_counts["n_random"])
        counts_source = str(known_class_counts.get("source", "provided"))
        logger.info(
            f"    Using class counts from {counts_source}: "
            f"n_fixed={n_fixed_total}  n_random={n_random_total}"
        )
    else:
        counts_cache = load_class_count_cache(trs_path)
        if counts_cache is not None:
            n_fixed_total = int(counts_cache["n_fixed"])
            n_random_total = int(counts_cache["n_random"])
            counts_source = "class_count_cache"

    with trsfile.open(trs_path, "r") as trs:
        total = len(trs)
        logger.info(f"    Total aligned traces : {total}")
        log_interval = max(1, total // 20)
        quota_notice_emitted = False

        for i, trace_obj in enumerate(trs):
            is_fixed = trace_is_fixed(trace_obj)
            need_samples = mean_limit is None

            if is_fixed:
                if counts_source is None:
                    n_fixed_total += 1
                if mean_limit is not None and n_fixed_used < mean_limit:
                    need_samples = True
            else:
                if counts_source is None:
                    n_random_total += 1
                if mean_limit is not None and n_random_used < mean_limit:
                    need_samples = True

            if need_samples:
                raw_samples = trace_obj.samples
                total_samples = len(raw_samples)
                if win_start >= total_samples:
                    raise ValueError(
                        f"Plot window start {win_start} is outside trace length {total_samples}"
                    )

                s_end = min(win_start + win_length, total_samples)
                windowed = np.array(raw_samples[win_start:s_end], dtype=np.float64)
                if fixed_sum is None and random_sum is None:
                    effective_win_length = len(windowed)
                    fixed_sum = np.zeros(effective_win_length, dtype=np.float64)
                    random_sum = np.zeros(effective_win_length, dtype=np.float64)
                    if effective_win_length < win_length:
                        logger.info(
                            f"  WARNING: window length truncated from {win_length} to "
                            f"{effective_win_length} by available samples."
                        )
                elif len(windowed) != effective_win_length:
                    raise ValueError(
                        "Inconsistent trace lengths inside aligned_input_trs while "
                        f"reading plot window: expected {effective_win_length}, got {len(windowed)}"
                    )

                if is_fixed:
                    fixed_sum += windowed
                    n_fixed_used += 1
                else:
                    random_sum += windowed
                    n_random_used += 1

            if (
                not quota_notice_emitted
                and mean_limit is not None
                and n_fixed_used >= mean_limit
                and n_random_used >= mean_limit
            ):
                quota_notice_emitted = True
                if counts_source is None:
                    logger.info(
                        f"    Collected requested mean traces after {i + 1} traces; "
                        "continuing scan to count total n_fixed/n_random and save cache."
                    )
                else:
                    logger.info(
                        f"    Collected requested mean traces after {i + 1} traces; "
                        "class counts came from cache, so stopping early."
                    )
                    break

            if (i + 1) % log_interval == 0 or (i + 1) == total:
                msg = (
                    f"    Window-mean progress: {i + 1}/{total} traces read "
                    f"({100 * (i + 1) // total}%)"
                )
                logger.info(msg)
                print(msg, flush=True)

    if counts_source is None:
        save_class_count_cache(
            trs_path=trs_path,
            n_fixed=n_fixed_total,
            n_random=n_random_total,
            total_traces=total,
        )
        counts_source = "aligned_scan"
    elif counts_cache is None:
        save_class_count_cache(
            trs_path=trs_path,
            n_fixed=n_fixed_total,
            n_random=n_random_total,
            total_traces=total,
        )

    if fixed_sum is None or random_sum is None:
        raise ValueError(f"No traces read from {trs_path}")
    if n_fixed_total == 0 or n_random_total == 0:
        raise ValueError(
            f"Both Fixed and Random traces are required. "
            f"Found n_fixed={n_fixed_total}, n_random={n_random_total} in {trs_path}"
        )
    if n_fixed_used == 0 or n_random_used == 0:
        raise ValueError(
            f"mean_waveform_n selected no traces for one class. "
            f"Used fixed={n_fixed_used}, random={n_random_used}"
        )

    logger.info(
        f"  Alignment-file class counts : n_fixed={n_fixed_total}  n_random={n_random_total}"
    )
    logger.info(
        f"  Mean traces used            : fixed={n_fixed_used}  random={n_random_used}"
    )

    fixed_mean = (fixed_sum / n_fixed_used).astype(np.float32)
    random_mean = (random_sum / n_random_used).astype(np.float32)
    stats = {
        "n_fixed_total": n_fixed_total,
        "n_random_total": n_random_total,
        "n_fixed_used": n_fixed_used,
        "n_random_used": n_random_used,
        "effective_win_length": effective_win_length,
        "mean_waveform_n_label": requested_label,
        "counts_source": counts_source,
    }
    return fixed_mean, random_mean, stats


def load_tval_vector(
    tval_trs_path: str,
    first_sample_index: int = 0,
    number_of_samples: Optional[int] = None,
) -> np.ndarray:
    """
    Reads the t-value vector from a TVLA TVAL TRS file (Inspector output).
    The file must contain exactly one trace whose samples are the per-sample t-values.
    """
    name = os.path.basename(tval_trs_path)
    logger.info(f"  Reading TVAL TRS: {name}")
    with trsfile.open(tval_trs_path, "r") as trs:
        n = len(trs)
        logger.info(f"    Traces in TVAL file: {n}")
        if n < 1:
            raise ValueError(f"TVAL TRS is empty: {tval_trs_path}")
        if n > 1:
            logger.info(f"    WARNING: {n} traces found; using trace 0.")
        tval_trace = trs[0]
    raw_samples = tval_trace.samples
    total_samples = len(raw_samples)
    s_start = first_sample_index
    s_end = total_samples if number_of_samples is None else min(s_start + number_of_samples, total_samples)
    tval = np.array(raw_samples[s_start:s_end], dtype=np.float64)
    logger.info(f"    TVAL length : {len(tval)}")
    return tval


def metadata_scalar(value: Any) -> Any:
    """
    Unwraps common trsfile parameter wrapper values.

    This intentionally stays shallow. The script only needs DISPLAY_HINT-style
    axis fields, so a broad recursive object crawler is unnecessary here.
    """
    if value is None:
        return None

    for attr in ("value", "raw_value"):
        if hasattr(value, attr):
            value = getattr(value, attr)
            break

    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]

    return value


def metadata_items(container: Any) -> list[tuple[str, Any]]:
    """Returns named items from common dict-like/object TRS metadata containers."""
    if container is None:
        return []

    if hasattr(container, "items"):
        try:
            return [(str(k), metadata_scalar(v)) for k, v in container.items()]
        except Exception:
            pass

    if hasattr(container, "keys"):
        try:
            return [(str(k), metadata_scalar(container[k])) for k in container.keys()]
        except Exception:
            pass

    try:
        return [(str(k), metadata_scalar(v)) for k, v in vars(container).items()]
    except Exception:
        return []


def metadata_get(container: Any, *wanted_names: str) -> Any:
    """
    Case/spacing-insensitive lookup for one of several metadata field names.
    Checks direct items first, then simple object attributes.
    """
    wanted = {re.sub(r"[\s_\-:.]", "", name).upper() for name in wanted_names}

    for name, value in metadata_items(container):
        if re.sub(r"[\s_\-:.]", "", name).upper() in wanted:
            return value

    for name in wanted_names:
        for attr in (name, name.lower(), name.upper()):
            if hasattr(container, attr):
                try:
                    return metadata_scalar(getattr(container, attr))
                except Exception:
                    pass

    return None


def extract_display_hint_axis_metadata(trace_set_parameters: Any) -> dict:
    """
    Extracts optional DISPLAY_HINT axis metadata without recursive introspection.

    The previous version walked arbitrary nested objects through several helper
    functions. For this plotting script, the useful cases are simple:
      - fields directly on trace_set_parameters
      - fields inside DISPLAY_HINT
      - fields inside TVLA
      - flattened names such as DISPLAY_HINT.X_SCALE or TVLA_X_SCALE
    """
    if trace_set_parameters is None:
        return {}

    display_hint = metadata_get(trace_set_parameters, "DISPLAY_HINT", "DisplayHint", "display_hint")
    tvla_group = metadata_get(trace_set_parameters, "TVLA", "tvla")
    roots = [trace_set_parameters, display_hint, tvla_group]

    aliases = {
        "x_label": ("X_LABEL", "LABEL_X", "DISPLAY_HINT.X_LABEL", "TVLA.X_LABEL", "TVLA_X_LABEL"),
        "x_scale": ("X_SCALE", "SCALE_X", "DISPLAY_HINT.X_SCALE", "TVLA.X_SCALE", "TVLA_X_SCALE"),
        "x_offset": ("X_OFFSET", "OFFSET_X", "DISPLAY_HINT.X_OFFSET", "TVLA.X_OFFSET", "TVLA_X_OFFSET"),
        "y_label": ("Y_LABEL", "LABEL_Y", "DISPLAY_HINT.Y_LABEL", "TVLA.Y_LABEL", "TVLA_Y_LABEL"),
        "y_scale": ("Y_SCALE", "SCALE_Y", "DISPLAY_HINT.Y_SCALE", "TVLA.Y_SCALE", "TVLA_Y_SCALE"),
    }

    result = {}
    for out_key, names in aliases.items():
        value = None
        for root in roots:
            value = metadata_get(root, *names)
            if value is not None:
                break
        if value is not None:
            result[out_key] = value

    return result


def load_trs_axis_sources(trs_path: str) -> tuple[dict, dict]:
    """Loads standard TRS headers and the small subset of DISPLAY_HINT metadata used for axes."""
    with trsfile.open(trs_path, "r") as trs:
        headers = dict(trs.get_headers())
        display_hint = extract_display_hint_axis_metadata(
            getattr(trs, "trace_set_parameters", None)
        )
    return headers, display_hint


def infer_original_waveform_trs_path(trs_path: str) -> Optional[str]:
    """
    For files named '<original> + StaticAlign_....trs', use '<original>.trs' as
    a lightweight axis-metadata fallback when it exists.
    """
    path = Path(trs_path)
    if " + " not in path.stem:
        return None

    original_stem = path.stem.split(" + ", 1)[0].strip()
    if not original_stem:
        return None

    candidate = path.with_name(original_stem + path.suffix)
    return str(candidate) if candidate.exists() else None


def resolve_time_x_axis_unit(
    total_span_seconds: float,
    unit_policy: str = "auto_us_ms",
) -> tuple[str, float]:
    """
    Resolves the display unit for time-mode x-axes.

    The x-axis is intentionally restricted to either microseconds or
    milliseconds so exported plots never switch to seconds or nanoseconds.
    """
    normalized_policy = normalize_time_x_axis_unit_policy(
        unit_policy,
        descriptor_name="<axis_metadata>",
        key_name="time_x_axis_unit_policy",
    )
    if normalized_policy == "us":
        return "us", 1e6
    if normalized_policy == "ms":
        return "ms", 1e3
    if float(total_span_seconds) >= 1e-3:
        return "ms", 1e3
    return "us", 1e6


def safe_float_or_none(value) -> Optional[float]:
    """Returns a finite float or None when conversion fails."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def y_scale_is_usable(y_scale: Optional[float]) -> bool:
    """Returns True when a waveform y-scale is finite and nonzero."""
    return y_scale is not None and math.isfinite(float(y_scale)) and float(y_scale) != 0.0


def resolve_waveform_y_scale(
    raw_display_hint_y_scale,
    raw_header_y_scale,
) -> tuple[float, str]:
    """
    Resolves the waveform y-axis scale with DISPLAY_HINT taking precedence.

    Priority:
      1. DISPLAY_HINT.Y_SCALE when finite and nonzero
      2. TRS Header.SCALE_Y when finite and nonzero
      3. unity fallback
    """
    display_hint_y_scale = safe_float_or_none(raw_display_hint_y_scale)
    header_y_scale = safe_float_or_none(raw_header_y_scale)

    if y_scale_is_usable(display_hint_y_scale):
        return float(display_hint_y_scale), "display_hint_y_scale"

    if raw_display_hint_y_scale is not None:
        logger.warning(
            f"  DISPLAY_HINT Y_SCALE ignored: {raw_display_hint_y_scale!r} "
            "is not a usable nonzero numeric scale."
        )

    if y_scale_is_usable(header_y_scale):
        return float(header_y_scale), "trs_header_scale_y"

    if raw_header_y_scale is not None:
        logger.warning(
            f"  TRS Header.SCALE_Y ignored: {raw_header_y_scale!r} "
            "is not a usable nonzero numeric scale."
        )

    return 1.0, "unity_fallback"


def trs_scale_x_is_usable_time_scale(
    x_scale: Optional[float],
    x_label_normalized: str,
) -> tuple[bool, str]:
    """
    Decides whether TRS Header.SCALE_X is safe to use as seconds/sample.

    Many aligned/exported TRS files either omit SCALE_X or leave it as 1.0.
    Treating 1.0 as seconds/sample makes side-channel plots explode into huge
    x-axis values. This function accepts SCALE_X only when it looks like a real
    sampling interval.
    """
    if x_scale is None:
        return False, "SCALE_X missing or not numeric"
    if not math.isfinite(float(x_scale)) or float(x_scale) <= 0.0:
        return False, f"SCALE_X invalid ({x_scale!r})"

    x_scale = abs(float(x_scale))
    time_like_labels = {"s", "sec", "secs", "second", "seconds"}
    sample_like_labels = {"sample", "samples", "sample index", "index"}

    # Side-channel sample periods should be much smaller than 10 ms/sample.
    # This intentionally rejects the common metadata fallback SCALE_X=1.0.
    if x_scale >= 1e-2:
        return False, f"SCALE_X={x_scale:g} is too large to be a plausible sample period"

    if x_label_normalized in time_like_labels:
        return True, "TRS metadata LABEL_X indicates seconds and SCALE_X is plausible"

    if not x_label_normalized:
        return True, "TRS metadata SCALE_X is plausible even though LABEL_X is empty"

    if x_label_normalized in sample_like_labels:
        return True, "TRS metadata SCALE_X is plausible; LABEL_X is sample-like"

    return True, "TRS metadata SCALE_X is plausible"


def load_waveform_axis_metadata(
    trs_path: str,
    reference_num_samples: int,
    time_x_axis_unit_policy: str = "auto_us_ms",
    time_per_sample_seconds_override: Optional[float] = None,
    time_per_sample_source: Optional[str] = None,
) -> dict:
    """
    Loads axis metadata from a waveform TRS and derives user-friendly plot
    labels/scales for the mean-waveform panel.

    The preferred sample-to-time source is TRS Header.SCALE_X. If SCALE_X is
    missing or looks like a placeholder such as 1.0, the function uses a
    per-window descriptor override when provided. Otherwise it fails fast
    instead of silently falling back to sample index.
    """
    headers, display_hint = load_trs_axis_sources(trs_path)
    fallback_trs_path = infer_original_waveform_trs_path(trs_path)
    fallback_headers = {}
    fallback_display_hint = {}
    if fallback_trs_path is not None:
        try:
            fallback_headers, fallback_display_hint = load_trs_axis_sources(fallback_trs_path)
            logger.info(f"  Axis metadata fallback   : {fallback_trs_path}")
        except Exception as exc:
            logger.warning(
                f"  Axis metadata fallback   : failed to read {fallback_trs_path} ({exc})"
            )
            fallback_headers = {}
            fallback_display_hint = {}

    display_hint_x_label = str(display_hint.get("x_label") or "").strip()
    display_hint_x_scale = safe_float_or_none(display_hint.get("x_scale"))
    display_hint_x_offset = safe_float_or_none(display_hint.get("x_offset"))
    display_hint_y_label = str(display_hint.get("y_label") or "").strip()
    raw_display_hint_y_scale = display_hint.get("y_scale")
    fallback_display_hint_y_label = str(fallback_display_hint.get("y_label") or "").strip()
    raw_fallback_display_hint_y_scale = fallback_display_hint.get("y_scale")

    x_label_raw = display_hint_x_label or str(headers.get(Header.LABEL_X) or "").strip()
    raw_x_scale = (
        display_hint_x_scale
        if display_hint_x_scale is not None
        else headers.get(Header.SCALE_X)
    )
    raw_x_offset = (
        display_hint_x_offset
        if display_hint_x_offset is not None
        else headers.get(Header.OFFSET_X)
    )
    x_scale_from_trs = safe_float_or_none(raw_x_scale)
    x_offset = safe_float_or_none(raw_x_offset)
    if x_offset is None:
        x_offset = 0.0

    y_label_raw = (
        display_hint_y_label
        or str(headers.get(Header.LABEL_Y) or "").strip()
        or fallback_display_hint_y_label
        or str(fallback_headers.get(Header.LABEL_Y) or "").strip()
    )
    raw_header_y_scale = headers.get(Header.SCALE_Y)
    if raw_display_hint_y_scale is None and raw_header_y_scale is None:
        if raw_fallback_display_hint_y_scale is not None:
            raw_display_hint_y_scale = raw_fallback_display_hint_y_scale
        elif fallback_headers.get(Header.SCALE_Y) is not None:
            raw_header_y_scale = fallback_headers.get(Header.SCALE_Y)
    y_scale, y_scale_source = resolve_waveform_y_scale(
        raw_display_hint_y_scale=raw_display_hint_y_scale,
        raw_header_y_scale=raw_header_y_scale,
    )
    x_display_factor = 1.0
    x_axis_label = "Time"
    x_label_normalized = x_label_raw.lower()
    x_scale_seconds = 1.0
    time_unit_name = None
    time_scale_source = None

    metadata_ok, metadata_reason = trs_scale_x_is_usable_time_scale(
        x_scale_from_trs,
        x_label_normalized,
    )

    if metadata_ok:
        x_scale_seconds = abs(float(x_scale_from_trs))
        time_scale_source = "trs_metadata_scale_x"
        logger.info(
            f"  Time scale source        : TRS SCALE_X={x_scale_seconds:.12g} s/sample "
            f"({metadata_reason})"
        )
    elif time_per_sample_seconds_override is not None:
        x_scale_seconds = float(time_per_sample_seconds_override)
        time_scale_source = str(time_per_sample_source or "descriptor_override")
        logger.warning(
            f"  TRS SCALE_X ignored      : {metadata_reason}; using "
            f"{time_scale_source}={x_scale_seconds:.12g} s/sample"
        )
    else:
        raise ValueError(
            f"TRS metadata for {trs_path} does not provide a usable time scale "
            f"({metadata_reason}). Add plot_win_<N>_time_per_sample_us/ms/ns "
            "to the descriptor so the x-axis can be plotted in time."
        )

    total_span_seconds = max(reference_num_samples, 1) * abs(x_scale_seconds)
    time_unit_name, x_display_factor = resolve_time_x_axis_unit(
        total_span_seconds,
        unit_policy=time_x_axis_unit_policy,
    )
    x_axis_label = f"Time ({time_unit_name})"

    y_unit_normalized = y_label_raw.strip().lower()
    if y_unit_normalized in {"v", "volt", "volts"}:
        y_axis_label = "Voltage (V)"
    elif y_label_raw:
        y_axis_label = y_label_raw
    else:
        y_axis_label = "Amplitude"

    logger.info(
        f"  Waveform y-scale source  : {y_scale_source} -> Y_SCALE={y_scale:.12g}"
    )

    return {
        "x_scale": x_scale_seconds,
        "x_offset": x_offset,
        "x_display_factor": x_display_factor,
        "x_axis_label": x_axis_label,
        "time_x_axis_unit": time_unit_name,
        "time_x_axis_unit_policy": time_x_axis_unit_policy,
        "time_scale_source": time_scale_source,
        "trs_raw_x_scale": raw_x_scale,
        "trs_raw_x_label": x_label_raw,
        "display_hint_raw_y_scale": raw_display_hint_y_scale,
        "trs_raw_y_scale": raw_header_y_scale,
        "y_scale": y_scale,
        "y_scale_source": y_scale_source,
        "y_unit": y_label_raw,
        "y_axis_label": y_axis_label,
    }


####################################################################
# PLOTTING HELPERS
####################################################################
_PLOT_DPI = 180
_FIG_W = 16
_FIG_H = 6
_SVG_SIZE_SCALE = 1.5
_SVG_HEIGHT_SCALE = 1.35
_SVG_LINEWIDTH_SCALE = 2.0
_PLOT_TEXT_SIZE = 50
_TITLE_FONT_SIZE = 50
_TITLE_FONT_WEIGHT = "bold"
_PRIMARY_TRACE_LINE_WIDTH = 2.0
_SECONDARY_LINE_WIDTH = 3.0
_AXIS_STRUCTURE_LINE_WIDTH = 3.0

# SVG/Office/Visio-friendly tick settings.
# Increase/decrease these values to control tick-mark length.
# Direction="in" keeps ticks inside the axes rectangle.
_MAJOR_TICK_LENGTH = 18
_MINOR_TICK_LENGTH = 9
_TICK_LABEL_PAD = 8




def is_svg_output(out_path: str) -> bool:
    """Returns True for SVG output paths."""
    return str(out_path).lower().endswith(".svg")


def figure_size_for_output(out_path: str, base_w: float, base_h: float) -> tuple[float, float]:
    """
    Returns figure size adjusted for SVG/Office/Visio-friendly export.
    SVGs are scaled larger so thick fonts/ticks remain editable and readable.
    """
    if is_svg_output(out_path):
        return float(base_w) * _SVG_SIZE_SCALE, float(base_h) * _SVG_HEIGHT_SCALE
    return float(base_w), float(base_h)


def line_width_for_output(out_path: str, base_lw: float) -> float:
    """Returns line width adjusted for SVG output."""
    if is_svg_output(out_path):
        return float(base_lw) * _SVG_LINEWIDTH_SCALE
    return float(base_lw)


def set_safe_x_limits(ax: plt.Axes, x_values: np.ndarray) -> None:
    """Sets x-limits safely even for constant or tiny x arrays."""
    x_arr = np.asarray(x_values, dtype=np.float64)
    if x_arr.size == 0:
        return

    xmin = float(np.nanmin(x_arr))
    xmax = float(np.nanmax(x_arr))

    if not math.isfinite(xmin) or not math.isfinite(xmax):
        return

    if xmin == xmax:
        pad = max(abs(xmin) * 0.01, 1.0)
        ax.set_xlim(xmin - pad, xmax + pad)
    else:
        ax.set_xlim(xmin, xmax)


def set_safe_y_limits(ax: plt.Axes, y_values: np.ndarray, pad_fraction: float = 0.10) -> None:
    """Sets padded y-limits safely even for flat data."""
    y_arr = np.asarray(y_values, dtype=np.float64)
    y_arr = y_arr[np.isfinite(y_arr)]
    if y_arr.size == 0:
        return

    ymin = float(np.min(y_arr))
    ymax = float(np.max(y_arr))

    if ymin == ymax:
        pad = max(abs(ymin) * 0.05, 1.0)
    else:
        pad = float(pad_fraction) * (ymax - ymin)

    ax.set_ylim(ymin - pad, ymax + pad)


def disable_svg_line_clipping(ax: plt.Axes) -> None:
    """
    Prevents plotted lines from being clipped at the axes boundary in SVG output.
    Useful when importing SVGs into Office/Visio.
    """
    for line in ax.lines:
        line.set_clip_on(False)


def style_axis_structure(ax: plt.Axes) -> None:
    """Applies consistent thick axis/spine styling."""
    for spine in ax.spines.values():
        spine.set_linewidth(_AXIS_STRUCTURE_LINE_WIDTH)

    ax.tick_params(
        which="both",
        width=_AXIS_STRUCTURE_LINE_WIDTH,
    )


def save_plot_figure(fig: plt.Figure, out_path: str) -> None:
    """Saves a matplotlib figure with SVG-friendly options."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if is_svg_output(out_path):
        fig.savefig(
            out_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.05,
        )
    else:
        fig.savefig(
            out_path,
            dpi=_PLOT_DPI,
            bbox_inches="tight",
            pad_inches=0.05,
        )

def axis_from_sample_index(abs_start: int, length: int, axis_meta: dict) -> np.ndarray:
    """Returns a time-domain x-axis array derived from sample indices."""
    sample_idx = np.arange(abs_start, abs_start + length, dtype=np.float64)
    return (
        (sample_idx + axis_meta["x_offset"])
        * axis_meta["x_scale"]
        * axis_meta["x_display_factor"]
    )


def apply_time_axis_ticks(
    ax: plt.Axes,
    x_major_tick_bins: Optional[int] = None,
) -> None:
    """Applies simple major-only time-axis ticks."""
    nbins = max(2, int(x_major_tick_bins if x_major_tick_bins is not None else GLOBAL_X_AXIS_MAJOR_TICK_BINS))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(
        axis="x",
        which="major",
        labelsize=_PLOT_TEXT_SIZE,
        bottom=True,
        top=False,
        direction="in",
        length=_MAJOR_TICK_LENGTH,
        width=_AXIS_STRUCTURE_LINE_WIDTH,
        pad=_TICK_LABEL_PAD,
    )
    ax.tick_params(axis="x", which="minor", bottom=False, top=False, length=0)


def apply_linear_y_axis_ticks(
    ax: plt.Axes,
    y_major_tick_bins: Optional[int] = None,
) -> None:
    """Applies simple major-only linear y-axis ticks."""
    nbins = max(2, int(y_major_tick_bins if y_major_tick_bins is not None else GLOBAL_Y_AXIS_MAJOR_TICK_BINS))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.tick_params(
        axis="y",
        which="major",
        labelsize=_PLOT_TEXT_SIZE,
        left=True,
        right=False,
        direction="in",
        length=_MAJOR_TICK_LENGTH,
        width=_AXIS_STRUCTURE_LINE_WIDTH,
        pad=_TICK_LABEL_PAD,
    )
    ax.tick_params(axis="y", which="minor", left=False, right=False, length=0)


def apply_tvla_y_axis_limits(
    ax: plt.Axes,
    tval: np.ndarray,
    threshold: float,
    y_major_tick_bins: Optional[int] = None,
) -> None:
    """Sets a nonnegative TVLA y-range and applies simple major ticks."""
    tval_arr = np.maximum(np.asarray(tval, dtype=np.float64), 0.0)
    threshold_abs = abs(float(threshold))
    peak_value = threshold_abs if tval_arr.size == 0 else max(float(np.max(tval_arr)), threshold_abs)
    upper = peak_value + max(1.0, 0.06 * max(peak_value, 1.0))
    ax.set_ylim(0.0, upper)
    apply_linear_y_axis_ticks(ax, y_major_tick_bins=y_major_tick_bins)


def tvla_for_display(tval: np.ndarray) -> np.ndarray:
    """Returns TVLA values clamped to the nonnegative range for plotting."""
    return np.maximum(np.asarray(tval, dtype=np.float64), 0.0)


def plot_mean_only(
    mean_waveform: np.ndarray,
    x_values: np.ndarray,
    x_axis_label: str,
    mean_y_axis_label: str,
    out_path: str,
    title: str,
    x_major_tick_bins: Optional[int] = None,
    y_major_tick_bins: Optional[int] = None,
) -> None:
    """Single-panel mean-waveform figure."""
    fig_w, fig_h = figure_size_for_output(out_path, _FIG_W, _FIG_H)
    primary_lw = line_width_for_output(out_path, _PRIMARY_TRACE_LINE_WIDTH)
    fig, ax_mean = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=_PLOT_DPI)
    fig.suptitle(title, fontsize=_TITLE_FONT_SIZE, fontweight=_TITLE_FONT_WEIGHT)

    ax_mean.plot(
        x_values,
        mean_waveform,
        color="#1E88E5",
        linewidth=primary_lw,
        label="mean waveform",
    )
    ax_mean.set_xlabel(x_axis_label, fontsize=_PLOT_TEXT_SIZE, fontweight=_TITLE_FONT_WEIGHT)
    ax_mean.set_ylabel(mean_y_axis_label, fontsize=_PLOT_TEXT_SIZE, fontweight=_TITLE_FONT_WEIGHT)
    set_safe_x_limits(ax_mean, x_values)
    set_safe_y_limits(ax_mean, mean_waveform, pad_fraction=0.12)
    disable_svg_line_clipping(ax_mean)
    apply_time_axis_ticks(ax_mean, x_major_tick_bins=x_major_tick_bins)
    apply_linear_y_axis_ticks(ax_mean, y_major_tick_bins=y_major_tick_bins)
    style_axis_structure(ax_mean)
    ax_mean.grid(False)
    ax_mean.xaxis.grid(False, which="both")
    ax_mean.yaxis.grid(False, which="both")

    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    save_plot_figure(fig, out_path)
    plt.close(fig)
    logger.info(f"    Saved: {os.path.basename(out_path)}")


def plot_tvla_only(
    tval: np.ndarray,
    x_values: np.ndarray,
    x_axis_label: str,
    threshold: float,
    out_path: str,
    title: str,
    x_major_tick_bins: Optional[int] = None,
    y_major_tick_bins: Optional[int] = None,
) -> None:
    """Single-panel TVLA figure."""
    tval_plot = tvla_for_display(tval)
    fig_w, fig_h = figure_size_for_output(out_path, _FIG_W, _FIG_H)
    primary_lw = line_width_for_output(out_path, _PRIMARY_TRACE_LINE_WIDTH)
    secondary_lw = line_width_for_output(out_path, _SECONDARY_LINE_WIDTH)
    fig, ax_tvla = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=_PLOT_DPI)
    fig.suptitle(title, fontsize=_TITLE_FONT_SIZE, fontweight=_TITLE_FONT_WEIGHT)

    ax_tvla.plot(
        x_values,
        tval_plot,
        color="#26C6DA",
        linewidth=primary_lw,
        label="t(j)",
        clip_on=False,
        solid_capstyle="butt",
    )
    ax_tvla.axhline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=secondary_lw,
        label=f"+{threshold}",
        clip_on=False,
    )
    ax_tvla.set_xlabel(x_axis_label, fontsize=_PLOT_TEXT_SIZE, fontweight=_TITLE_FONT_WEIGHT)
    ax_tvla.set_ylabel("t-value", fontsize=_PLOT_TEXT_SIZE, fontweight=_TITLE_FONT_WEIGHT)
    set_safe_x_limits(ax_tvla, x_values)
    disable_svg_line_clipping(ax_tvla)
    apply_tvla_y_axis_limits(
        ax_tvla,
        tval_plot,
        threshold,
        y_major_tick_bins=y_major_tick_bins,
    )
    apply_time_axis_ticks(ax_tvla, x_major_tick_bins=x_major_tick_bins)
    style_axis_structure(ax_tvla)
    ax_tvla.grid(False)
    ax_tvla.xaxis.grid(False, which="both")
    ax_tvla.yaxis.grid(False, which="both")

    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    save_plot_figure(fig, out_path)
    plt.close(fig)
    logger.info(f"    Saved: {os.path.basename(out_path)}")


def compute_tvla_window_scores(
    tval_window: np.ndarray,
    threshold: float,
) -> dict:
    """Computes scalar leakage scores from one TVLA plot window."""
    del threshold
    if len(tval_window) == 0:
        return {}
    tval_arr = np.asarray(tval_window, dtype=np.float64)
    return {"tvla_window_peak": float(np.max(np.abs(tval_arr)))}


def summary_display_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float, np.floating, np.integer)):
        return f"{float(value):.10g}"
    return str(value)


def log_and_save_tvla_score_summary_csv(summary_rows: list, csv_path: str) -> None:
    """
    Logs a compact descriptor-level summary table for the computed TVLA window
    scores and saves the same table as CSV.
    """
    if not summary_rows:
        logger.info("No TVLA score summary rows to report.")
        return

    headers = [
        ("name", "name"),
        ("plot_window_label", "plot_window"),
        ("plot_window_start", "win_start"),
        ("plot_window_num_samples", "win_samples"),
        ("n_fixed_total", "n_fixed"),
        ("n_random_total", "n_random"),
        ("tvla_display_num_samples", "tvla_n_samples"),
        ("x_major_tick_bins", "x_tick_bins"),
        ("y_major_tick_bins", "y_tick_bins"),
        ("time_x_axis_unit_resolved", "time_x_unit"),
        ("time_x_axis_unit_policy", "time_x_policy"),
        ("time_scale_source", "time_scale_source"),
        ("tvla_window_peak", "tvla_peak"),
    ]

    display_rows = [
        {key: summary_display_value(row.get(key)) for key, _ in headers}
        for row in summary_rows
    ]
    widths = {
        key: max(len(label), max(len(display_row[key]) for display_row in display_rows))
        for key, label in headers
    }

    def format_row(row_dict: dict) -> str:
        return " | ".join(row_dict[key].ljust(widths[key]) for key, _ in headers)

    log_banner("WINDOW TVLA SCORE SUMMARY")
    header_row = {key: label for key, label in headers}
    separator = "-+-".join("-" * widths[key] for key, _ in headers)
    logger.info(format_row(header_row))
    logger.info(separator)
    for row in display_rows:
        logger.info(format_row(row))

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([label for _, label in headers])
        for row in display_rows:
            writer.writerow([row[key] for key, _ in headers])
    logger.info(f"Summary CSV saved: {csv_path}")


####################################################################
# MAIN PLOTTING STAGE
####################################################################
def run_plotting_window(
    d: dict,
    window_info: dict,
    multi_window_mode: bool,
    plot_win_for_tvla: Optional[str],
) -> dict:
    name = d.get("name", "<unnamed>")
    window_label = window_info["window_label"]
    compute_tvla_metrics = (
        plot_win_for_tvla is None or window_label == plot_win_for_tvla
    )

    win_start = int(window_info["window_start"])
    win_length = int(window_info["window_num_samples"])
    x_major_tick_bins = int(window_info.get("x_major_tick_bins", GLOBAL_X_AXIS_MAJOR_TICK_BINS))
    y_major_tick_bins = int(window_info.get("y_major_tick_bins", GLOBAL_Y_AXIS_MAJOR_TICK_BINS))
    tick_bins_source = window_info.get("tick_bins_source", "global_defaults")
    time_x_axis_unit_policy = str(window_info.get("time_x_axis_unit_policy", GLOBAL_DEFAULT_TIME_X_AXIS_UNIT))
    time_x_axis_unit_source = window_info.get("time_x_axis_unit_source", "global_default")
    time_per_sample_seconds_override = window_info.get("time_per_sample_seconds_override")
    time_per_sample_source = window_info.get("time_per_sample_source")
    win_end = win_start + win_length
    threshold = d.get("plot_tvla_threshold", 4.5)
    mean_waveform_n = d.get("mean_waveform_n", d.get("mean_waveform_n_fixed", 20_000))

    logger.info(f"  Window   [{window_label}] : abs [{win_start}, {win_end})  length {win_length}")
    logger.info(
        f"  Major tick bins         : x={x_major_tick_bins}  y={y_major_tick_bins} "
        f"(source={tick_bins_source})"
    )
    logger.info(
        f"  Time x-axis unit policy : {time_x_axis_unit_policy} "
        f"(source={time_x_axis_unit_source})"
    )
    if time_per_sample_seconds_override is not None:
        logger.info(
            f"  Time/sample override    : {time_per_sample_seconds_override:.12g} s/sample "
            f"(source={time_per_sample_source})"
        )

    out_dir = d["plot_output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    logger.info(f"  Output dir : {out_dir}")

    axis_meta = load_waveform_axis_metadata(
        d["aligned_input_trs"],
        win_length,
        time_x_axis_unit_policy=time_x_axis_unit_policy,
        time_per_sample_seconds_override=time_per_sample_seconds_override,
        time_per_sample_source=time_per_sample_source,
    )
    logger.info(
        f"  Time x-axis unit resolved: {time_x_axis_unit_policy} "
        f"-> {axis_meta['x_axis_label']} "
        f"using {axis_meta.get('time_scale_source')}"
    )
    tvla_title_counts = extract_tvla_trace_title_counts(
        tval_trs_path=d["tvla_tval_input_trs"],
        aligned_trs_path=d["aligned_input_trs"],
    )

    fixed_mean_raw, _, class_stats = compute_window_class_means(
        trs_path=d["aligned_input_trs"],
        win_start=win_start,
        win_length=win_length,
        mean_waveform_n=mean_waveform_n,
        known_class_counts=tvla_title_counts,
    )
    if class_stats["effective_win_length"] < win_length:
        logger.info(
            f"  WARNING: average window length ({class_stats['effective_win_length']}) < requested "
            f"window ({win_length}); truncating plot window to available samples."
        )
        win_length = int(class_stats["effective_win_length"])
        win_end = win_start + win_length
    fixed_mean_waveform = fixed_mean_raw[:win_length] * axis_meta["y_scale"]
    logger.info(f"  Windowed class-mean length : {len(fixed_mean_waveform)}")

    tval_raw = load_tval_vector(
        tval_trs_path=d["tvla_tval_input_trs"],
        first_sample_index=win_start,
        number_of_samples=win_length,
    )
    if len(tval_raw) < win_length:
        logger.info(f"  WARNING: TVAL length ({len(tval_raw)}) < window ({win_length}); padding.")
        tval = np.zeros(win_length, dtype=np.float64)
        tval[:len(tval_raw)] = tval_raw
    else:
        tval = tval_raw[:win_length]

    tvla_window_scores = {}
    if compute_tvla_metrics:
        tvla_window_scores = compute_tvla_window_scores(
            tval_window=tval,
            threshold=threshold,
        )
        if tvla_window_scores:
            logger.info(f"  TVLA window scores      : Peak={tvla_window_scores['tvla_window_peak']:.6g}")
    else:
        logger.info(
            f"  TVLA window scores      : skipped for [{window_label}] "
            f"(plot_win_for_tvla={plot_win_for_tvla})"
        )

    x_win = axis_from_sample_index(win_start, win_length, axis_meta)
    plot_x_axis_label = axis_meta["x_axis_label"]
    prefix = f"{window_label}_" if multi_window_mode else ""

    p3_svg = os.path.join(out_dir, f"{prefix}02_fixed_mean_window.svg")
    plot_mean_only(
        mean_waveform=fixed_mean_waveform,
        x_values=x_win,
        x_axis_label=plot_x_axis_label,
        mean_y_axis_label=axis_meta["y_axis_label"],
        out_path=p3_svg,
        title=f"Plot window - fixed mean - {name}",
        x_major_tick_bins=x_major_tick_bins,
        y_major_tick_bins=y_major_tick_bins,
    )

    p4_svg = os.path.join(out_dir, f"{prefix}03_tvla_window.svg")
    plot_tvla_only(
        tval=tval,
        x_values=x_win,
        x_axis_label=plot_x_axis_label,
        threshold=threshold,
        out_path=p4_svg,
        title=f"Plot window - TVLA - {name}",
        x_major_tick_bins=x_major_tick_bins,
        y_major_tick_bins=y_major_tick_bins,
    )
    logger.info(f"  Plotting complete for [{name} :: {window_label}]")
    return {
        "name": name,
        "aligned_input_trs": d["aligned_input_trs"],
        "compute_tvla_metrics": compute_tvla_metrics,
        "plot_window_label": window_label,
        "plot_window_start": win_start,
        "plot_window_num_samples": win_length,
        "n_fixed_total": class_stats["n_fixed_total"],
        "n_random_total": class_stats["n_random_total"],
        "tvla_display_num_samples": len(tval),
        "x_major_tick_bins": x_major_tick_bins,
        "y_major_tick_bins": y_major_tick_bins,
        "tick_bins_source": tick_bins_source,
        "time_x_axis_unit_policy": time_x_axis_unit_policy,
        "time_x_axis_unit_source": time_x_axis_unit_source,
        "time_x_axis_unit_resolved": axis_meta.get("time_x_axis_unit"),
        "time_scale_source": axis_meta.get("time_scale_source"),
        "time_per_sample_seconds_override": time_per_sample_seconds_override,
        "tvla_window_peak": tvla_window_scores.get("tvla_window_peak"),
    }


def run_plotting_one(d: dict) -> list[dict]:
    name = d.get("name", "<unnamed>")
    log_banner(f"PLOTTING: {name}")

    windows = extract_plot_windows(d)
    plot_win_for_tvla = resolve_plot_win_for_tvla(d, windows)
    multi_window_mode = len(windows) > 1 or windows[0]["uses_multi_window_keys"]
    logger.info(f"  Plot windows configured : {len(windows)}")
    logger.info(
        "  TVLA metric window      : "
        f"{plot_win_for_tvla if plot_win_for_tvla is not None else 'all plotted windows'}"
    )
    if windows[0]["uses_multi_window_keys"]:
        logger.info("  Window source          : plot_win_<N>_start / plot_win_<N>_num_samples")
    else:
        logger.info("  Window source          : plot_window_start / plot_window_num_samples")

    summary_rows = []
    for window_info in windows:
        logger.info(
            f"  Starting {window_info['window_label']} "
            f"(start={window_info['window_start']}, samples={window_info['window_num_samples']})"
        )
        row = run_plotting_window(d, window_info, multi_window_mode, plot_win_for_tvla)
        if row["compute_tvla_metrics"]:
            summary_rows.append(row)

    return summary_rows


####################################################################
# MAIN
####################################################################
def main() -> None:
    log_banner("sca_post_proc_average_plot.py - standalone plotting")
    logger.info(f"Log file  : {LOG_FILE}")
    logger.info(f"TRS_DIR_MAIN : {TRS_DIR_MAIN}")
    logger.info("Global X-axis domain : time")
    logger.info(f"Global default time x-axis unit : {GLOBAL_DEFAULT_TIME_X_AXIS_UNIT}")
    logger.info(f"Global X major tick bins : {GLOBAL_X_AXIS_MAJOR_TICK_BINS}")
    logger.info(f"Global Y major tick bins : {GLOBAL_Y_AXIS_MAJOR_TICK_BINS}")
    logger.info(f"Descriptor entries : {len(TRS_DESCRIPTOR)}")
    if not TRS_DESCRIPTOR:
        logger.info("Nothing to do because no descriptor entries are active.")
        return

    # ---- Step 1: resolve and validate all entries before any plotting ----
    log_banner("STEP 1 - Path resolution and fail-fast validation")
    resolved = []
    for i, d in enumerate(TRS_DESCRIPTOR):
        name = d.get("name", f"entry_{i}")
        if not d.get("enable_plotting", True):
            logger.info(f"[{name}] enable_plotting=False - skipped")
            resolved.append(None)
            continue
        try:
            rd = resolve_plot_paths(d)
            validate_plot_inputs(rd)
            logger.info(f"[{name}] OK - inputs validated")
            resolved.append(rd)
        except FileNotFoundError as exc:
            logger.error(str(exc))
            raise

    # ---- Step 2: run plotting for each enabled entry ----
    log_banner("STEP 2 - Plotting")
    n_ok = n_skip = n_fail = 0
    summary_rows = []

    for i, rd in enumerate(resolved):
        if rd is None:
            n_skip += 1
            continue
        name = rd.get("name", f"entry_{i}")
        try:
            summary_rows.extend(run_plotting_one(rd))
            n_ok += 1
        except Exception as exc:
            logger.error(f"[{name}] FAILED: {exc}")
            logger.error(traceback.format_exc())
            n_fail += 1

    log_and_save_tvla_score_summary_csv(summary_rows, SUMMARY_CSV_FILE)

    log_banner("DONE")
    logger.info(f"Completed  : {n_ok}")
    logger.info(f"Skipped    : {n_skip}")
    logger.info(f"Failed     : {n_fail}")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()





