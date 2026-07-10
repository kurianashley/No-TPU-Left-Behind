"""
Automated post-processing for SCA trace sets.

This script runs two Inspector operations on each entry in TRS_DESCRIPTOR:
1. Static Align on a waveform TRS.
2. TVLA T-test on either the aligned output or a user-specified TVLA input TRS.

The script is intended as a paper-facing template for reproducible post-processing.
Edit TRS_DIR_MAIN and the example descriptors below to match a local trace layout.
"""

####################################################################
# IMPORTS
####################################################################
import sys
import os
import copy
import tempfile
import threading
import time
import traceback
import logging
import datetime
from itertools import islice
from typing import Optional

import riscure.inspector
import trsfile
from riscure.inspector import SourceOperation, SinkOperation
from trsfile import Header

####################################################################
# USER SETTINGS
####################################################################
TRS_DIR_MAIN = r"sample_trace/"

# ---------------------------------------------------------------------
# TRS DESCRIPTOR LIST
#
# Each descriptor can enable static alignment, TVLA, or both.
# Relative paths are resolved against TRS_DIR_MAIN.
#
# Required fields:
#   input_trs
#   enable_static_align
#   enable_tvla
#
# Static Align fields:
#   align_pattern_first_sample
#   align_pattern_num_samples
#   align_shift_max
#   align_threshold
#   align_output_trs
#   align_output_suffix
#   align_internal_reference
#   align_ref_trace_index
#   align_ext_ref_file
#   align_first_trace_index
#   align_number_of_traces
#   align_sample_window_mode
#   align_cropped_output_trs
#   align_first_sample_index
#   align_number_of_samples
#
# TVLA fields:
#   tvla_reference_set
#   tvla_input_trs
#   tvla_tval_output_trs
#   tvla_report_interval
#   tvla_evolution_plot
#   tvla_evol_output_trs
#
# The six descriptors below preserve the original experiment paths and
# alignment settings so the script can be run directly for validation.
# Each case is capped at 50 traces to keep the verification run lightweight.
# ---------------------------------------------------------------------
TRS_DESCRIPTOR = [
    {
        "input_trs":                    "ns_bl_mnist_784_100_10_etpu_exp1_run1_50.trs",
        "enable_static_align":          True,
        "enable_tvla":                  True,
        "align_pattern_first_sample":   354169,
        "align_pattern_num_samples":    2222,
        "align_shift_max":              80000,
        "align_threshold":              0.5,
        "align_output_trs":             None,
        "align_output_suffix":          " + StaticAlign_input_layer2",
        "align_internal_reference":     True,
        "align_ref_trace_index":        1,
        "align_ext_ref_file":           None,
        "align_first_trace_index":      0,
        "align_number_of_traces":       50,
        "align_sample_window_mode":     "crop_then_align",
        "align_cropped_output_trs":     None,
        "align_first_sample_index":     0,
        "align_number_of_samples":      1_000_000,
        "tvla_reference_set":           "Fixed",
        "tvla_input_trs":               None,
        "tvla_tval_output_trs":         None,
        "tvla_report_interval":         0,
        "tvla_evolution_plot":          False,
        "tvla_evol_output_trs":         None,
    },
]

####################################################################
# INTERNAL SETTINGS
####################################################################
# Sentinel value used in descriptor fields to leave the corresponding
# Inspector reader setting unchanged.
USE_DEFAULT = "USE_DEFAULT"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_STEM = os.path.splitext(os.path.basename(__file__))[0]

LOG_DIR = os.path.join(SCRIPT_DIR, "sca_post_proc_logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"{SCRIPT_STEM}.log")

def setup_logging() -> logging.Logger:
    """
    Sets up logging configuration for the script.

    Creates a logger with INFO level, writing to both a file (LOG_FILE) and stdout.
    The log format includes timestamp, level, and message.
    """
    logger = logging.getLogger("post_proc")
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
    """
    Logs a formatted stage header for major script phases.

    Prints a bordered title to highlight progress in the log.
    """
    line = "=" * 78
    logger.info(line)
    logger.info(title)
    logger.info(line)


####################################################################
# NAMING HELPERS
####################################################################
def derive_output_trs_path(input_trs: str, suffix: str) -> str:
    """
    Derives an absolute output .trs path from input_trs by inserting suffix
    before the extension.  The output is placed next to the input file.

    Example:
        input_trs = "/data/traces/foo.trs", suffix = " + StaticAlign"
        -> "/data/traces/foo + StaticAlign.trs"
    """
    base = os.path.basename(input_trs)
    stem = base[:-4] if base.lower().endswith(".trs") else base
    return os.path.join(os.path.dirname(os.path.abspath(input_trs)), stem + suffix + ".trs")


def uniquify_output_path(path: str) -> str:
    """
    Returns *path* when it does not exist, otherwise appends " (2)", " (3)",
    etc. before the extension until a free filename is found.
    """
    candidate = os.path.abspath(path)
    if not os.path.exists(candidate):
        return candidate

    root, ext = os.path.splitext(candidate)
    index = 2
    while True:
        candidate = f"{root} ({index}){ext}"
        if not os.path.exists(candidate):
            return candidate
        index += 1


def format_duration(seconds: Optional[float]) -> str:
    """
    Formats a duration in seconds as HH:MM:SS.
    """
    if seconds is None or seconds < 0:
        return "unknown"

    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_bytes(num_bytes: int) -> str:
    """
    Formats a byte count using binary units for readable log output.
    """
    size = float(max(num_bytes, 0))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0

    return f"{int(num_bytes)} B"


def resolve_descriptor_trs_path(path: Optional[str]) -> Optional[str]:
    """
    Resolves a TRS path from a descriptor entry.

    Relative paths are anchored to TRS_DIR_MAIN. If TRS_DIR_MAIN is itself
    relative, it is interpreted relative to this script's directory so the
    script behaves consistently regardless of the shell working directory.
    Absolute paths are preserved. Returns None unchanged.
    """
    if path is None:
        return None
    base_dir = TRS_DIR_MAIN
    if not os.path.isabs(base_dir):
        base_dir = os.path.join(SCRIPT_DIR, base_dir)
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return os.path.abspath(os.path.normpath(path))


def prepare_descriptor_paths(d: dict) -> dict:
    """
    Resolve descriptor paths and populate any output paths left as None.

    Relative paths are anchored to TRS_DIR_MAIN. Output paths are converted to
    absolute paths so Inspector can locate them reliably even when its working
    directory differs from the Python process.
    """
    d = dict(d)
    d["input_trs"] = resolve_descriptor_trs_path(d["input_trs"])

    align_output_suffix = d.get("align_output_suffix", " + StaticAlign")
    if align_output_suffix is None:
        align_output_suffix = " + StaticAlign"
    elif not isinstance(align_output_suffix, str) or not align_output_suffix:
        raise ValueError(
            f"align_output_suffix must be a non-empty string or None, got {align_output_suffix!r}"
        )

    if d.get("enable_static_align", True) and d.get("align_output_trs") is None:
        d["align_output_trs"] = uniquify_output_path(
            derive_output_trs_path(d["input_trs"], align_output_suffix)
        )
    elif d.get("align_output_trs") is not None:
        d["align_output_trs"] = uniquify_output_path(
            resolve_descriptor_trs_path(d["align_output_trs"])
        )

    if d.get("enable_static_align", True):
        align_mode = d.get("align_sample_window_mode", "full_then_crop")
        has_sample_window = (
            d.get("align_first_sample_index", USE_DEFAULT) != USE_DEFAULT
            or d.get("align_number_of_samples", USE_DEFAULT) != USE_DEFAULT
        )
        if align_mode == "crop_then_align" and has_sample_window:
            if d.get("align_cropped_output_trs") is not None:
                d["align_cropped_output_trs"] = uniquify_output_path(
                    resolve_descriptor_trs_path(d["align_cropped_output_trs"])
                )
        else:
            d["align_cropped_output_trs"] = None

    if d.get("tvla_input_trs") is None:
        d["tvla_input_trs"] = (
            d["align_output_trs"] if d.get("enable_static_align", True) else d["input_trs"]
        )
    else:
        d["tvla_input_trs"] = os.path.abspath(
            resolve_descriptor_trs_path(d["tvla_input_trs"])
        )

    if d.get("tvla_tval_output_trs") is None:
        d["tvla_tval_output_trs"] = uniquify_output_path(
            derive_output_trs_path(d["tvla_input_trs"], " + Tvla T-test")
        )
    else:
        d["tvla_tval_output_trs"] = uniquify_output_path(
            os.path.abspath(resolve_descriptor_trs_path(d["tvla_tval_output_trs"]))
        )

    if d.get("tvla_evol_output_trs") is None:
        d["tvla_evol_output_trs"] = uniquify_output_path(
            derive_output_trs_path(d["tvla_input_trs"], "_tvla_evol")
        )
    else:
        d["tvla_evol_output_trs"] = uniquify_output_path(
            os.path.abspath(resolve_descriptor_trs_path(d["tvla_evol_output_trs"]))
        )

    return d

####################################################################
# TRACE-WINDOW HELPERS
####################################################################
def clamp_reader_trace_window(
    trs_path: str,
    first_trace_index,
    number_of_traces,
    label: str,
) -> tuple:
    """
    Resolves TRS reader trace limits against the actual trace count.

    Inspector's TRSFileTraceReader treats firstTraceIndex as zero-based and
    numberOfTraces as a count.  For a file with 100000 traces, valid indices are
    0..99999; requesting firstTraceIndex=1 and numberOfTraces=100000 would make
    Inspector try to read index 100000.  Clamp that count before launching the
    operation and log the adjustment.
    """
    if first_trace_index == USE_DEFAULT and number_of_traces == USE_DEFAULT:
        return first_trace_index, number_of_traces

    with trsfile.open(trs_path, "r") as trs:
        total_traces = len(trs)

    start = 0 if first_trace_index == USE_DEFAULT else int(first_trace_index)
    if start < 0 or start >= total_traces:
        raise ValueError(
            f"{label} | firstTraceIndex={start} is outside the trace range "
            f"(total traces: {total_traces}, valid last index: {total_traces - 1})."
        )

    if number_of_traces == USE_DEFAULT:
        return first_trace_index, number_of_traces

    requested_count = int(number_of_traces)
    if requested_count <= 0:
        raise ValueError(f"{label} | numberOfTraces must be > 0, got {requested_count}")

    max_count = total_traces - start
    if requested_count > max_count:
        logger.warning(
            f"{label} | requested firstTraceIndex={start}, numberOfTraces={requested_count}, "
            f"but only {max_count} traces are available from that start index; "
            f"using numberOfTraces={max_count}."
        )
        return start, max_count

    return first_trace_index, number_of_traces


def resolve_sample_window(trs_path: str, first_sample_index, number_of_samples) -> Optional[tuple[int, int]]:
    """
    Resolves an optional Inspector Subrange trim window for a TRS file.
    Returns None when no trimming is requested, or when the requested window
    spans the full trace, otherwise (start, count).
    """
    trim_start = 0 if first_sample_index == USE_DEFAULT else int(first_sample_index)
    if trim_start < 0:
        raise ValueError(f"align_first_sample_index must be >= 0, got {trim_start}")

    trim_count = None if number_of_samples == USE_DEFAULT else int(number_of_samples)
    if trim_count is not None and trim_count <= 0:
        raise ValueError(f"align_number_of_samples must be > 0, got {trim_count}")

    if trim_start == 0 and trim_count is None:
        return None

    with trsfile.open(trs_path, "r") as trs:
        total_samples = int(trs.get_headers()[Header.NUMBER_SAMPLES])

    if trim_start >= total_samples:
        raise ValueError(
            f"align_first_sample_index={trim_start} is outside the trace sample range "
            f"(total samples: {total_samples})."
        )

    if trim_count is None:
        trim_count = total_samples - trim_start
    else:
        trim_count = min(trim_count, total_samples - trim_start)

    if trim_count <= 0:
        raise ValueError(
            f"Resolved Subrange length must be > 0, got {trim_count} "
            f"for start={trim_start} and total samples={total_samples}."
        )

    if trim_start == 0 and trim_count == total_samples:
        return None

    return trim_start, trim_count


def localize_align_pattern_window(
    pattern_first_sample: int,
    pattern_num_samples: int,
    crop_window: Optional[tuple[int, int]],
) -> int:
    """
    Converts an absolute Static Align pattern window to local coordinates inside
    a cropped sample window used before alignment.
    """
    if pattern_num_samples <= 0:
        raise ValueError(f"align_pattern_num_samples must be > 0, got {pattern_num_samples}")

    if crop_window is None:
        return int(pattern_first_sample)

    crop_start, crop_count = crop_window
    local_first = int(pattern_first_sample) - int(crop_start)
    local_end = local_first + int(pattern_num_samples)

    if local_first < 0 or local_end > int(crop_count):
        abs_end = int(pattern_first_sample) + int(pattern_num_samples)
        crop_end = int(crop_start) + int(crop_count)
        raise ValueError(
            "Static Align pattern window must lie fully inside the crop-then-align sample window. "
            f"absolute pattern=[{pattern_first_sample}:{abs_end})  "
            f"crop window=[{crop_start}:{crop_end})."
        )

    return local_first

####################################################################
# TRS WRITING HELPERS
####################################################################
def clone_subset_headers(source_headers: dict, trimmed_num_samples: Optional[int]) -> dict:
    """
    Copies source TRS headers for a subset trace set while resetting fields that
    must be regenerated for the newly written file.
    """
    headers = {
        header: copy.deepcopy(value)
        for header, value in source_headers.items()
        if header not in {Header.NUMBER_TRACES, Header.TRACE_BLOCK, Header.NUMBER_SAMPLES}
    }
    headers[Header.NUMBER_TRACES] = 0
    headers[Header.NUMBER_SAMPLES] = trimmed_num_samples
    return headers


def write_selected_traces(
    source_trs: str,
    subset_trs: str,
    selected_indices: list[int],
    first_sample_index=USE_DEFAULT,
    number_of_samples=USE_DEFAULT,
) -> None:
    """
    Writes a new TRS file containing only the traces at selected_indices.
    Trace order is preserved according to the original source file.
    """
    if not selected_indices:
        raise ValueError("Cannot write an empty subset TRS")

    selected_set = set(selected_indices)
    expected = len(selected_indices)
    min_index = min(selected_set)
    max_index = max(selected_set)
    trim_start = 0 if first_sample_index == USE_DEFAULT else int(first_sample_index)
    trim_count = None if number_of_samples == USE_DEFAULT else int(number_of_samples)
    if trim_start < 0:
        raise ValueError(f"first_sample_index must be >= 0, got {trim_start}")
    if trim_count is not None and trim_count < 0:
        raise ValueError(f"number_of_samples must be >= 0, got {trim_count}")

    trimmed_num_samples = None if trim_count is None and trim_start == 0 else (
        trim_count if trim_count is not None else None
    )

    with trsfile.open(source_trs, "r") as src:
        headers = clone_subset_headers(src.get_headers(), trimmed_num_samples)
        with trsfile.open(subset_trs, "w", headers=headers) as out_trs:
            n_written = 0
            for offset, trace in enumerate(islice(iter(src), min_index, max_index + 1)):
                abs_index = min_index + offset
                if abs_index in selected_set:
                    samples = trace.samples
                    end = len(samples) if trim_count is None else min(trim_start + trim_count, len(samples))
                    trimmed_samples = samples[trim_start:end]
                    trimmed_trace = trsfile.Trace(
                        trace.sample_coding,
                        trimmed_samples,
                        parameters=copy.deepcopy(trace.parameters),
                        title=trace.title,
                    )
                    out_trs.append(trimmed_trace)
                    n_written += 1

    if n_written != expected:
        raise ValueError(
            f"Subset write mismatch for {subset_trs}: expected {expected} traces, wrote {n_written}"
        )


####################################################################
# POST-PROCESSING OPERATIONS
####################################################################
def flush_output_streams() -> None:
    """
    Flushes Python stdout/stderr plus logger handlers before and after
    low-level console redirection.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass

    for handler in logger.handlers:
        try:
            handler.flush()
        except Exception:
            pass



def suspend_console_stream_handlers():
    """
    Temporarily removes console stream handlers from our logger so captured
    stdout/stderr contains Inspector output only, not our own console logs.
    """
    suspended = []
    console_streams = {sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__}

    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            continue
        if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) in console_streams:
            logger.removeHandler(handler)
            suspended.append(handler)

    return suspended



def restore_console_redirection(saved_fds, redirected_fds, saved_win_handles) -> None:
    """
    Restores any redirected C-runtime file descriptors and Windows standard
    handles back to their original targets.
    """
    for fd in list(redirected_fds):
        saved_fd = saved_fds.get(fd)
        if saved_fd is None:
            continue
        try:
            os.dup2(saved_fd, fd)
        except OSError:
            pass

    redirected_fds.clear()

    if os.name != "nt" or not saved_win_handles:
        return

    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetStdHandle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
    kernel32.SetStdHandle.restype = wintypes.BOOL

    invalid_handle = ctypes.c_void_p(-1).value

    for handle_id, saved_handle in saved_win_handles.items():
        if saved_handle in (None, 0, invalid_handle):
            continue
        try:
            kernel32.SetStdHandle(handle_id, saved_handle)
        except Exception:
            pass



def emit_live_status(message: str, console_fd: Optional[int] = None) -> None:
    """
    Writes a runtime status line to the log file and, when available, directly
    to the original console file descriptor so it remains visible while
    Inspector stdout/stderr are being captured.
    """
    logger.info(message)

    if console_fd is None:
        return

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    line = f"{timestamp} | INFO | {message}{os.linesep}"
    try:
        os.write(console_fd, line.encode("utf-8", errors="replace"))
    except OSError:
        pass


def build_file_progress_monitor(label: str, input_trs: str, output_trs: str, poll_interval: float = 30.0):
    """
    Builds a background monitor that estimates progress from the current output
    file size compared with the original input file size.

    This is intentionally only a rough heuristic. It can underestimate progress
    when traces are discarded or when the processed trace range is smaller than
    the original file.
    """
    input_path = os.path.abspath(input_trs)
    output_path = os.path.abspath(output_trs)

    try:
        input_size = os.path.getsize(input_path)
    except OSError:
        input_size = 0

    if input_size <= 0:
        return None

    def monitor_output_progress(stop_event: threading.Event, console_fd: Optional[int]) -> None:
        start_time = time.time()
        while not stop_event.wait(poll_interval):
            try:
                output_size = os.path.getsize(output_path)
            except OSError:
                output_size = 0

            elapsed = time.time() - start_time
            progress_ratio = min(output_size / input_size, 1.0)
            bytes_per_sec = (output_size / elapsed) if elapsed > 0 else 0.0
            eta_seconds = None
            if bytes_per_sec > 0 and output_size < input_size:
                eta_seconds = (input_size - output_size) / bytes_per_sec

            emit_live_status(
                f"{label} | rough file-size progress: {progress_ratio:.1%} "
                f"({format_bytes(output_size)} / {format_bytes(input_size)}) "
                f"| elapsed {format_duration(elapsed)} "
                f"| ETA {format_duration(eta_seconds)}",
                console_fd=console_fd,
            )

    return monitor_output_progress


def run_with_captured_console(run_callable, live_monitor=None):
    """
    Captures OS-level stdout/stderr to a temporary file while *run_callable*
    executes. On Windows, the process standard handles are redirected too so
    Java/native console writes are captured whenever they use those handles.

    When *live_monitor* is provided, it is started in a background thread and
    can emit runtime status independently of Inspector's own stdout/stderr.

    Returns `(captured_output, run_error, run_traceback)`.
    """
    temp_fd = None
    temp_path = None
    saved_fds = {}
    redirected_fds = set()
    saved_win_handles = {}
    suspended_handlers = []
    live_monitor_stop = None
    live_monitor_thread = None
    captured_output = ""
    run_error = None
    run_traceback = None

    try:
        flush_output_streams()

        for stream in (sys.stdout, sys.stderr):
            fd = stream.fileno()
            if fd not in saved_fds:
                saved_fds[fd] = os.dup(fd)

        temp_fd, temp_path = tempfile.mkstemp(prefix="inspector_console_", suffix=".log")

        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
            kernel32.GetStdHandle.restype = wintypes.HANDLE
            kernel32.SetStdHandle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
            kernel32.SetStdHandle.restype = wintypes.BOOL

            temp_win_handle = msvcrt.get_osfhandle(temp_fd)
            for handle_id in (-11, -12):
                saved_win_handles[handle_id] = kernel32.GetStdHandle(handle_id)
                if not kernel32.SetStdHandle(handle_id, temp_win_handle):
                    raise OSError(ctypes.get_last_error(), f"SetStdHandle({handle_id}) failed")

        suspended_handlers = suspend_console_stream_handlers()

        for fd in saved_fds:
            os.dup2(temp_fd, fd)
            redirected_fds.add(fd)

        if live_monitor is not None:
            live_monitor_stop = threading.Event()
            live_monitor_thread = threading.Thread(
                target=live_monitor,
                args=(live_monitor_stop, saved_fds.get(1)),
                daemon=True,
            )
            live_monitor_thread.start()

        try:
            run_callable()
        except Exception as exc:
            run_error = exc
            run_traceback = exc.__traceback__
        finally:
            if live_monitor_stop is not None:
                live_monitor_stop.set()
            if live_monitor_thread is not None:
                live_monitor_thread.join(timeout=2.0)

            flush_output_streams()
            restore_console_redirection(saved_fds, redirected_fds, saved_win_handles)

            for handler in suspended_handlers:
                if handler not in logger.handlers:
                    logger.addHandler(handler)

        if temp_fd is not None:
            os.close(temp_fd)
            temp_fd = None

        with open(temp_path, "r", encoding="utf-8", errors="replace") as captured_file:
            captured_output = captured_file.read()

    finally:
        if live_monitor_stop is not None:
            live_monitor_stop.set()
        if live_monitor_thread is not None:
            live_monitor_thread.join(timeout=2.0)

        restore_console_redirection(saved_fds, redirected_fds, saved_win_handles)

        for handler in suspended_handlers:
            if handler not in logger.handlers:
                logger.addHandler(handler)

        if temp_fd is not None:
            try:
                os.close(temp_fd)
            except OSError:
                pass

        for saved_fd in saved_fds.values():
            try:
                os.close(saved_fd)
            except OSError:
                pass

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    return captured_output, run_error, run_traceback



def execute_inspector_pipeline(read_op, label: str, live_monitor=None) -> None:
    """
    Runs the Inspector operation tree rooted at *read_op*, captures any
    output written to OS-level stdout/stderr by Inspector/Java, and re-emits
    each line through the Python logger so it appears in both the console and
    log file after the run completes.
    """
    captured_output, run_error, run_traceback = run_with_captured_console(
        lambda: read_op.run().complete(),
        live_monitor=live_monitor,
    )

    for line in captured_output.splitlines():
        line = line.strip()
        if line:
            logger.info(f"{label} | {line}")

    if run_error is not None:
        raise run_error.with_traceback(run_traceback)


def write_reference_trace_file(
    source_trs: str,
    ref_trace_index: int,
    first_sample_index=USE_DEFAULT,
    number_of_samples=USE_DEFAULT,
) -> str:
    """
    Writes the requested reference trace into a one-trace temporary TRS so the
    exact reference trace and sample window can be controlled explicitly.
    """
    fd, temp_ref_file = tempfile.mkstemp(prefix="static_align_ref_", suffix=".trs")
    os.close(fd)
    write_selected_traces(
        source_trs=source_trs,
        subset_trs=temp_ref_file,
        selected_indices=[int(ref_trace_index)],
        first_sample_index=first_sample_index,
        number_of_samples=number_of_samples,
    )
    return temp_ref_file


def run_static_align(
    input_trs: str,
    output_trs: str,
    cropped_output_trs: Optional[str],
    pattern_first_sample: int,
    pattern_num_samples: int,
    shift_max: int,
    threshold: float,
    internal_reference: bool = True,
    ref_trace_index: int = 0,
    ext_ref_file: Optional[str] = None,
    first_trace_index=USE_DEFAULT,
    number_of_traces=USE_DEFAULT,
    sample_window_mode: str = "full_then_crop",
    first_sample_index=USE_DEFAULT,
    number_of_samples=USE_DEFAULT,
) -> None:
    """
    Builds and executes an Inspector operation tree that static-aligns all
    traces in *input_trs* and writes the result to *output_trs*.

    A fresh Inspector connection is used for each call so output TRS files are
    not kept open by a long-lived Inspector session after the operation ends.

    Pipeline:
        TRSFileTraceReader -> Static Align -> TRSFileTraceWriter

    Reference trace selection:
      internal_reference=True  : trace at ref_trace_index within the input file.
      internal_reference=False : trace at ref_trace_index within ext_ref_file
                                 (falls back to input_trs when ext_ref_file is None).

    first_trace_index and number_of_traces are applied at the reader.
    sample_window_mode controls whether first_sample_index and
    number_of_samples are applied before or after Static Align.
    """
    # Resolve external reference file fallback
    valid_modes = {"full_then_crop", "crop_then_align"}
    if sample_window_mode not in valid_modes:
        raise ValueError(
            f"align_sample_window_mode must be one of {sorted(valid_modes)}, got {sample_window_mode!r}"
        )

    ref_file = ext_ref_file if (not internal_reference and ext_ref_file is not None) else input_trs
    sample_window = resolve_sample_window(
        trs_path=input_trs,
        first_sample_index=first_sample_index,
        number_of_samples=number_of_samples,
    )
    effective_first_trace_index, effective_number_of_traces = clamp_reader_trace_window(
        trs_path=input_trs,
        first_trace_index=first_trace_index,
        number_of_traces=number_of_traces,
        label="Static Align",
    )
    pattern_first_sample_effective = (
        localize_align_pattern_window(
            pattern_first_sample=pattern_first_sample,
            pattern_num_samples=pattern_num_samples,
            crop_window=sample_window,
        )
        if sample_window_mode == "crop_then_align"
        else int(pattern_first_sample)
    )
    temp_ref_file = None
    temp_crop_file = None

    logger.info(f"Static Align | input          : {input_trs}")
    logger.info(f"Static Align | output         : {output_trs}")
    if cropped_output_trs is not None:
        logger.info(f"Static Align | cropped output : {cropped_output_trs}")
    logger.info(
        f"Static Align | sampleWindowMode={sample_window_mode}"
    )
    logger.info(
        f"Static Align | patternFirstSample={pattern_first_sample}  "
        f"patternFirstSampleEffective={pattern_first_sample_effective}  "
        f"patternNumberOfSamples={pattern_num_samples}  "
        f"shiftMax={shift_max}  threshold={threshold}"
    )
    logger.info(
        f"Static Align | internalReference={internal_reference}  "
        f"refTraceIndex={ref_trace_index}  refFile={ref_file}"
    )
    logger.info(
        f"Static Align | firstTraceIndex={effective_first_trace_index}  "
        f"numberOfTraces={effective_number_of_traces}  "
        f"firstSampleIndex={first_sample_index}  numberOfSamples={number_of_samples}"
    )
    if (
        sample_window is None
        and (
            first_sample_index is not USE_DEFAULT
            or number_of_samples is not USE_DEFAULT
        )
    ):
        logger.info(
            "Static Align | requested sample window spans the full input trace; "
            "skipping Subrange crop/trim and aligning directly"
        )
    if sample_window is not None:
        if sample_window_mode == "crop_then_align":
            logger.info(
                f"Static Align | pre-align Subrange crop enabled: firstSampleIndex={sample_window[0]}  "
                f"numberOfSamples={sample_window[1]}"
            )
        else:
            logger.info(
                f"Static Align | post-align Subrange trim enabled: firstSampleIndex={sample_window[0]}  "
                f"numberOfSamples={sample_window[1]}"
            )

    try:
        align_input_trs = input_trs
        align_input_first_trace_index = effective_first_trace_index
        align_input_number_of_traces = effective_number_of_traces

        with riscure.inspector.connect() as ins:
            logger.info("Static Align | connected to Inspector for this operation")

            # --- Optional pre-align crop ---
            if sample_window_mode == "crop_then_align" and sample_window is not None:
                if cropped_output_trs is None:
                    fd, temp_crop_file = tempfile.mkstemp(prefix="static_align_crop_", suffix=".trs")
                    os.close(fd)
                    cropped_output_trs_effective = temp_crop_file
                    logger.info("Static Align | cropped input will be written to a temporary file")
                else:
                    cropped_output_trs_effective = cropped_output_trs

                crop_read_op = SourceOperation(ins, "TRSFileTraceReader")
                crop_read_op.settings.fileName = input_trs
                if effective_first_trace_index is not USE_DEFAULT:
                    crop_read_op.settings.firstTraceIndex = effective_first_trace_index
                if effective_number_of_traces is not USE_DEFAULT:
                    crop_read_op.settings.numberOfTraces = effective_number_of_traces

                crop_subrange_op = ins.create_operation("Subrange")
                crop_subrange_op.settings.firstSampleIndex = sample_window[0]
                crop_subrange_op.settings.numberOfSamples = sample_window[1]

                crop_write_op = SinkOperation(ins, "TRSFileTraceWriter")
                crop_write_op.settings.fileName = cropped_output_trs_effective
                crop_write_op.settings.overwrite = True

                crop_read_op.connect(crop_subrange_op)
                crop_subrange_op.connect(crop_write_op)

                crop_live_monitor = build_file_progress_monitor("Static Align Crop", input_trs, cropped_output_trs_effective)
                if crop_live_monitor is not None:
                    logger.info(
                        "Static Align Crop | rough file-size monitor enabled: compares cropped output "
                        "size against the original input TRS size and will under-report progress"
                    )
                execute_inspector_pipeline(crop_read_op, "Static Align Crop", live_monitor=crop_live_monitor)

                align_input_trs = cropped_output_trs_effective
                align_input_first_trace_index = USE_DEFAULT
                align_input_number_of_traces = USE_DEFAULT

            # Materialize the one-trace external reference only after the
            # optional crop stage completes. This avoids leaving the temp
            # reference file idle in %TEMP% for hours before Inspector tries
            # to open it for the actual Static Align operation.
            ref_source_trs_effective = align_input_trs if internal_reference else ref_file
            ref_sample_first = USE_DEFAULT
            ref_sample_count = USE_DEFAULT
            if (
                not internal_reference
                and sample_window_mode == "crop_then_align"
                and sample_window is not None
            ):
                ref_sample_first = sample_window[0]
                ref_sample_count = sample_window[1]

            temp_ref_file = write_reference_trace_file(
                source_trs=ref_source_trs_effective,
                ref_trace_index=ref_trace_index,
                first_sample_index=ref_sample_first,
                number_of_samples=ref_sample_count,
            )
            logger.info(f"Static Align | materialized reference TRS: {temp_ref_file}")

            # --- Static Align ---
            read_op = SourceOperation(ins, "TRSFileTraceReader")
            read_op.settings.fileName = align_input_trs
            if align_input_first_trace_index is not USE_DEFAULT:
                read_op.settings.firstTraceIndex = align_input_first_trace_index
            if align_input_number_of_traces is not USE_DEFAULT:
                read_op.settings.numberOfTraces = align_input_number_of_traces

            align_op = ins.create_operation("Static Align")
            align_op.settings.action                  = "Align"
            align_op.settings.patternFirstSample      = pattern_first_sample_effective
            align_op.settings.patternNumberOfSamples  = pattern_num_samples
            align_op.settings.shiftMax                = shift_max
            align_op.settings.threshold               = threshold
            align_op.settings.internalReference       = False
            align_op.settings.externalRefIndex        = 0
            align_op.settings.externalRefFile         = temp_ref_file

            post_align_subrange_op = None
            if sample_window_mode == "full_then_crop" and sample_window is not None:
                post_align_subrange_op = ins.create_operation("Subrange")
                post_align_subrange_op.settings.firstSampleIndex = sample_window[0]
                post_align_subrange_op.settings.numberOfSamples = sample_window[1]

            # --- Sink ---
            write_op = SinkOperation(ins, "TRSFileTraceWriter")
            write_op.settings.fileName  = output_trs
            write_op.settings.overwrite = True

            # --- Wire up ---
            read_op.connect(align_op)
            if post_align_subrange_op is not None:
                align_op.connect(post_align_subrange_op)
                post_align_subrange_op.connect(write_op)
            else:
                align_op.connect(write_op)

            # --- Run (Inspector per-trace output is captured and forwarded to logger) ---
            live_monitor = build_file_progress_monitor("Static Align", input_trs, output_trs)
            if live_monitor is not None:
                logger.info(
                    "Static Align | rough file-size monitor enabled: compares aligned output "
                    "size against the original input TRS size and can underestimate progress "
                    "when traces are discarded or reader limits differ"
                )
                if sample_window is not None and sample_window_mode == "full_then_crop":
                    logger.info(
                        "Static Align | output is trimmed after alignment, so the rough size monitor "
                        "will under-report progress more strongly than usual"
                    )
            execute_inspector_pipeline(read_op, "Static Align", live_monitor=live_monitor)
    finally:
        if temp_ref_file is not None:
            try:
                os.remove(temp_ref_file)
            except OSError:
                logger.warning(f"Static Align | failed to remove temporary reference file: {temp_ref_file}")
        if temp_crop_file is not None:
            try:
                os.remove(temp_crop_file)
            except OSError:
                logger.warning(f"Static Align | failed to remove temporary cropped file: {temp_crop_file}")

    logger.info(f"Static Align | done  -> {output_trs}")


def run_tvla(
    input_trs: str,
    reference_set: str,
    tval_output_trs: str,
    report_interval: int,
    evolution_plot: bool,
    evol_output_trs: Optional[str],
) -> None:
    """
    Builds and executes an Inspector operation tree that runs a TVLA T-test
    on *input_trs* and writes the T-value trace set to *tval_output_trs*.
    If *evolution_plot* is True the max-T evolution output is also saved.

    A fresh Inspector connection is used for each call so output TRS files are
    not kept open by a long-lived Inspector session after the operation ends.

    Pipeline:
        TRSFileTraceReader -> TVLA T-test -> TRSFileTraceWriter (TVAL port)
                                            -> TRSFileTraceWriter (EVOL port, optional)

    TVLA runs on the given input TRS exactly as provided, with no extra reader
    trace/sample limits applied here.
    """
    logger.info(f"TVLA T-test  | input       : {input_trs}")
    logger.info(f"TVLA T-test  | referenceSet: {reference_set}")
    logger.info(f"TVLA T-test  | TVAL output : {tval_output_trs}")
    logger.info(
        f"TVLA T-test  | reportInterval={report_interval}  "
        f"evolutionPlotEnabled={evolution_plot}"
    )

    with riscure.inspector.connect() as ins:
        logger.info("TVLA T-test  | connected to Inspector for this operation")

        # --- Source ---
        read_op = SourceOperation(ins, "TRSFileTraceReader")
        read_op.settings.fileName = input_trs

        # --- TVLA T-test ---
        tvla_op = ins.create_operation("TVLA T-test")
        tvla_op.settings.referenceSet          = reference_set
        tvla_op.settings.reportInterval        = report_interval
        tvla_op.settings.evolutionPlotEnabled  = evolution_plot

        # --- TVAL sink ---
        tval_write_op = SinkOperation(ins, "TRSFileTraceWriter")
        tval_write_op.settings.fileName  = tval_output_trs
        tval_write_op.settings.overwrite = True

        # --- Wire TVAL port ---
        read_op.connect(tvla_op)
        tvla_op.connect(tval_write_op, "TVAL")

        # --- EVOL sink (optional) ---
        if evolution_plot and evol_output_trs is not None:
            evol_write_op = SinkOperation(ins, "TRSFileTraceWriter")
            evol_write_op.settings.fileName  = evol_output_trs
            evol_write_op.settings.overwrite = True
            tvla_op.connect(evol_write_op, "EVOL")
            logger.info(f"TVLA T-test  | EVOL output : {evol_output_trs}")

        # --- Run (Inspector output is captured and forwarded to logger) ---
        execute_inspector_pipeline(read_op, "TVLA T-test ")

    logger.info(f"TVLA T-test  | done  -> {tval_output_trs}")


def process_descriptor_entry(d: dict) -> None:
    """
    Run the enabled post-processing stages for one descriptor entry.
    """
    d = prepare_descriptor_paths(d)
    label = os.path.basename(d["input_trs"])

    do_align = d.get("enable_static_align", True)
    do_tvla = d.get("enable_tvla", True)

    log_banner(f"ENTRY START | {label}")
    logger.info(f"Input TRS             : {d['input_trs']}")
    logger.info(f"enable_static_align   : {do_align}")
    logger.info(f"enable_tvla           : {do_tvla}")

    if do_align:
        logger.info(f"Aligned TRS           : {d['align_output_trs']}")
        logger.info(
            "Static Align window mode: "
            f"{d.get('align_sample_window_mode', 'full_then_crop')}"
        )
        if d.get("align_cropped_output_trs") is not None:
            logger.info(f"Cropped align input   : {d['align_cropped_output_trs']}")

    if do_tvla:
        logger.info(f"TVLA input TRS        : {d['tvla_input_trs']}")
        logger.info(f"TVAL output TRS       : {d['tvla_tval_output_trs']}")

    if do_align:
        log_banner(f"STAGE | Static Align | {label}")
        run_static_align(
            input_trs=d["input_trs"],
            output_trs=d["align_output_trs"],
            cropped_output_trs=d.get("align_cropped_output_trs"),
            pattern_first_sample=d["align_pattern_first_sample"],
            pattern_num_samples=d["align_pattern_num_samples"],
            shift_max=d["align_shift_max"],
            threshold=d["align_threshold"],
            internal_reference=d.get("align_internal_reference", True),
            ref_trace_index=d.get("align_ref_trace_index", 0),
            ext_ref_file=d.get("align_ext_ref_file", None),
            first_trace_index=d.get("align_first_trace_index", USE_DEFAULT),
            number_of_traces=d.get("align_number_of_traces", USE_DEFAULT),
            sample_window_mode=d.get("align_sample_window_mode", "full_then_crop"),
            first_sample_index=d.get("align_first_sample_index", USE_DEFAULT),
            number_of_samples=d.get("align_number_of_samples", USE_DEFAULT),
        )
    else:
        logger.info("Static Align | skipped because enable_static_align=False")

    if do_tvla:
        log_banner(f"STAGE | TVLA T-test | {label}")
        run_tvla(
            input_trs=d["tvla_input_trs"],
            reference_set=d["tvla_reference_set"],
            tval_output_trs=d["tvla_tval_output_trs"],
            report_interval=d["tvla_report_interval"],
            evolution_plot=d["tvla_evolution_plot"],
            evol_output_trs=d.get("tvla_evol_output_trs"),
        )
    else:
        logger.info("TVLA T-test | skipped because enable_tvla=False")

    log_banner(f"ENTRY END | {label}")

####################################################################
# MAIN FUNCTION
####################################################################
def main() -> None:
    log_banner("SCRIPT START | Post-processing: Static Align + TVLA")

    logger.info(f"Log file   : {os.path.abspath(LOG_FILE)}")
    logger.info("Output dir : same directory as each input .trs file")
    logger.info(f"Entries    : {len(TRS_DESCRIPTOR)}")
    logger.info("")

    for i, d in enumerate(TRS_DESCRIPTOR):
        do_align = d.get("enable_static_align", True)
        do_tvla = d.get("enable_tvla", True)
        ops = "/".join(filter(None, ["align" if do_align else "", "tvla" if do_tvla else ""])) or "none"
        align_info = (
            f"align_window=[{d['align_pattern_first_sample']}:"
            f"{d['align_pattern_first_sample'] + d['align_pattern_num_samples']}]  "
            f"align_mode={d.get('align_sample_window_mode', 'full_then_crop')}  "
            f"shift_max={d['align_shift_max']}  threshold={d['align_threshold']}  "
            if do_align else ""
        )
        tvla_info = f"tvla_ref={d['tvla_reference_set']}" if do_tvla else ""
        logger.info(f"  [{i + 1:02d}] [{ops}]  {d['input_trs']}  {align_info}{tvla_info}")
    logger.info("")

    t0 = time.time()

    try:
        log_banner("STAGE | Inspector connections are created per operation")
        for i, d in enumerate(TRS_DESCRIPTOR):
            log_banner(f"PROCESSING ENTRY {i + 1}/{len(TRS_DESCRIPTOR)}")
            try:
                process_descriptor_entry(d)
            except Exception as exc:
                logger.error(f"Entry {i + 1} FAILED: {exc}")
                logger.error(traceback.format_exc())
                raise
    except Exception as exc:
        log_banner("SCRIPT ERROR")
        logger.error(str(exc))
        logger.error(traceback.format_exc())
        raise
    finally:
        log_banner("SCRIPT END")
        logger.info(f"Total elapsed: {time.time() - t0:.2f}s")
        logger.info(f"Log saved to : {os.path.abspath(LOG_FILE)}")


if __name__ == "__main__":
    main()
