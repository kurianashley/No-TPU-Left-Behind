"""
Automated power-trace collection for side-channel analysis (SCA) of Edge TPU models.

Drives a Riscure Inspector acquisition pipeline: PicoScope 6000 captures power traces while
an Edge TPU performs inference, with inputs delivered over UART. Supports two model security
variants — non-stochastic baseline (ns_bl) and stochastic layer-wise defence (s_lw) — and
three input modes: TVLA fixed-vs-random (tvla_fvr), repeated single image (repeat_single),
and alternating all-zeros / all-ones (repeat_half_half).

Edit MODEL_DESCRIPTOR to select which compiled .tflite models to measure, then run the script.
One .trs trace set is written per model descriptor entry.
"""

####################################################################
# IMPORTS
####################################################################
import sys
import time
import os
import csv
import re
import hashlib
import random
import serial
import traceback
import logging
import binascii
from typing import Optional, List, Tuple

import riscure.inspector
from riscure.inspector import ManualInputOperation, ManualInputTraceSetSink, TraceSetSink
from riscure.inspector.py4j.source import DataSourceType

####################################################################
# USER SETTINGS
####################################################################
COM_PORT = "COM6"
BAUDRATE = 115200

NUMBER_OF_TRACES  = 5              # total traces collected per model
NUMBER_OF_SAMPLES = 10_000_000          # samples per trace (20 ms at 1.25 GHz)
SAMPLE_FREQUENCY = 1_250_000_000
BATCH_SIZE = 1

# Trigger settings (still trigger on Channel B)
TRIGGER_CHANNEL_NAME = "Channel B"
TRIGGER_LEVEL_V = 1.0
# Negative = pre-trigger (capture starts this many seconds before the GPIO edge).
# Large-input models (e.g. EfficientNet 224×224×3) require a positive post-trigger delay
# (~48 ms) to align the capture window with the inference region of interest.
TRIGGER_DELAY_S = -50e-6
TRIGGER_TIMEOUT_S = 1.0

SCOPE_DESCRIPTION_SUBSTRING = "PicoScope 6000"

OUT_DIR = "."
logs_dir = "tpu_inference_trace_collect_auto_logs"
os.makedirs(logs_dir, exist_ok=True)
SCRIPT_STEM = os.path.splitext(os.path.basename(__file__))[0]
LOG_FILE = os.path.join(logs_dir, f"{SCRIPT_STEM}.log")

PROGRESS_EVERY = 500

TIMING_CSV_FILE = os.path.join(".", "inference_timing.csv")

# Set True to measure GPIO-rise-to-fall inference time for every model in MODEL_DESCRIPTOR.
# When False the TPU and host behave exactly as before this feature was added.
ENABLE_INFERENCE_TIMING = False

# -----------------------------
# OPTIONAL FEATURES
# -----------------------------
# If True: enable Channel B and store its waveform into the same .trs (in addition to Channel A).
CAPTURE_TRIGGER_WAVEFORM = False

# -----------------------------
# INPUT GENERATION MODE
# -----------------------------
# "tvla_fvr"        -> Inspector TVLA fixed-vs-random behavior
# "repeat_single"   -> send the exact same image on every inference
# "repeat_half_half"-> first half of NUMBER_OF_TRACES uses all-zeros input (All0),
#                      second half uses all-ones input (All1)
INPUT_MODE = "tvla_fvr"

# TVLA reproducibility controls.
# TVLA_FIXED_SEED: integer seed passed to Python's random.Random — produces the same
#   fixed vector on every script launch for a given seed + input_len combination.
#   Change the seed to get a different but still reproducible fixed vector.
# TVLA_FIXED_VALUE_HEX: override with an explicit hex string whose decoded byte length
#   must match the model's input_len (e.g. "ff" * 3072 for CIFAR-10 all-ones).
#   Takes precedence over TVLA_FIXED_SEED when set.
# If both are None, a zero vector is used.
TVLA_LOCK_FIXED_VALUE = True
TVLA_FIXED_VALUE_HEX: Optional[str] = None  # e.g. "ff" * input_len for all-ones
TVLA_FIXED_SEED: Optional[int] = 20260310

# ----------------------------
# MODEL LIST (EDIT THIS)
# ----------------------------
# Each entry defines one trace collection run. Uncomment and adjust the entries
# you want to measure. One .trs file is written per active entry.
#
# Key fields:
#   model_path        — path to the compiled Edge TPU .tflite model
#   security_version  — "ns_bl" (non-stochastic baseline) or "s_lw" (stochastic layer-wise)
#   num_r             — number of stochastic r-inputs (0 for ns_bl)
#   num_p             — number of parallel execution paths per layer (0 for ns_bl)
#   input_len         — flattened input size in bytes
#   input_shape       — (H, W, C) used for metadata only; must satisfy H*W*C == input_len
#   hardcode_r        — if True, r-inputs are fixed constants baked into the model (exp2 mode)
#   gen_inputs_on_tpu — if True, the TPU generates random pixel data locally;
#                       the host sends only a 1-byte trigger command instead of the full image
#                       (required for large inputs such as EfficientNet 224×224×3 at 115200 baud)
#   trs_suffix        — appended to the model stem to form the output .trs filename
MODEL_DESCRIPTOR = [

    # ── MNIST MLP 784-100-10 ─────────────────────────────────────────────────────────────────────

    # Non-secure baseline — collect TVLA traces with no stochastic defence
    {
        "model_path":        "models/ns_bl_mnist_784_100_10_etpu.tflite",
        "security_version":  "ns_bl",
        "num_r":             0,
        "num_p":             0,
        "input_len":         784,
        "input_shape":       (28, 28, 1),
        "hardcode_r":        False,
        "gen_inputs_on_tpu": True,
        "trs_suffix":        "_exp3_run1",
    },

    # Stochastic layer-wise defence — experiment 3, run 1, MP=2
    {
        "model_path":        "models/s_lw_mnist_784_100_10_lmda3e-1_mp2_etpu.tflite",
        "security_version":  "s_lw",
        "num_r":             2,
        "num_p":             2,
        "input_len":         784,
        "input_shape":       (28, 28, 1),
        "hardcode_r":        False,
        "gen_inputs_on_tpu": True,
        "trs_suffix":        "_exp3_run1",
    },

    # ── CIFAR-10 CNN 32×32×3 ─────────────────────────────────────────────────────────────────────

    # Non-secure baseline
    # {
    #     "model_path":        "models/ns_bl_cifar10_cnn_32x32x3_etpu.tflite",
    #     "security_version":  "ns_bl",
    #     "num_r":             0,
    #     "num_p":             0,
    #     "input_len":         3072,
    #     "input_shape":       (32, 32, 3),
    #     "hardcode_r":        False,
    #     "gen_inputs_on_tpu": True,
    #     "trs_suffix":        "_exp3_run1",
    # },

    # Stochastic layer-wise defence
    # {
    #     "model_path":        "models/s_lw_cifar10_cnn_32x32x3_lmda_60_mp2_etpu.tflite",
    #     "security_version":  "s_lw",
    #     "num_r":             6,
    #     "num_p":             2,
    #     "input_len":         3072,
    #     "input_shape":       (32, 32, 3),
    #     "hardcode_r":        False,
    #     "gen_inputs_on_tpu": True,
    #     "trs_suffix":        "_exp3_run1",
    # },

    # ── EfficientNet 224×224×3 ───────────────────────────────────────────────────────────────────
    # At 115200 baud, transferring 150 528 bytes takes ~13 s per trace.
    # Set gen_inputs_on_tpu=True so the TPU generates random inputs locally and the host
    # sends only a 1-byte command, keeping acquisition time practical.
    # Set TRIGGER_DELAY_S to a positive value (~48e-3) to align the capture window with
    # the inference region of interest rather than the GPIO edge.

    # Non-secure baseline
    # {
    #     "model_path":        "models/ns_bl_imagenet_EfficientNet_224x224x3_etpu.tflite",
    #     "security_version":  "ns_bl",
    #     "num_r":             0,
    #     "num_p":             0,
    #     "input_len":         150_528,
    #     "input_shape":       (224, 224, 3),
    #     "hardcode_r":        False,
    #     "gen_inputs_on_tpu": True,
    #     "trs_suffix":        "_exp3_run1",
    # },

    # Stochastic layer-wise defence
    # {
    #     "model_path":        "models/s_lw_imagenet_EfficientNet_224x224x3_lmda_12e3_mp3_etpu.tflite",
    #     "security_version":  "s_lw",
    #     "num_r":             2,
    #     "num_p":             3,
    #     "input_len":         150_528,
    #     "input_shape":       (224, 224, 3),
    #     "hardcode_r":        False,
    #     "gen_inputs_on_tpu": True,
    #     "trs_suffix":        "_exp3_run1",
    # },

]

####################################################################
# LOGGING
####################################################################
def setup_logging() -> logging.Logger:
    """Configure a logger that writes INFO records to both LOG_FILE and stdout."""
    logger = logging.getLogger("trace_collect")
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


def stage(title: str) -> None:
    """Log a bordered section header to visually separate major acquisition phases."""
    line = "=" * 78
    logger.info(line)
    logger.info(title)
    logger.info(line)


def make_trs_name(model_path: str, trs_suffix: str = "") -> str:
    base = os.path.basename(model_path)
    stem = base[:-7] if base.endswith(".tflite") else base
    return stem + trs_suffix + ".trs"

####################################################################
# INSPECTOR AND SCOPE HELPERS
####################################################################
def pick_scope(ins):
    """Return the first connected scope whose description contains SCOPE_DESCRIPTION_SUBSTRING."""
    scopes = ins.get_connected_oscilloscopes()
    if not scopes:
        raise RuntimeError("No oscilloscopes detected by Inspector.")

    for d in scopes:
        desc = d.get("description", "") or ""
        if SCOPE_DESCRIPTION_SUBSTRING in desc:
            logger.info(f"Scope selected by description match: {desc}")
            return ins.open_scope_device(d)

    logger.info(f"Could not find scope with description containing '{SCOPE_DESCRIPTION_SUBSTRING}'.")
    logger.info("Available scopes:")
    for d in scopes:
        logger.info(f" - {d.get('description', '<?>' )}")
    raise RuntimeError("Required scope not found.")


def resolve_channel_key(scope, wanted: str) -> str:
    keys = list(scope.channel_settings.keys())
    if wanted in keys:
        return wanted
    for k in keys:
        if k.lower() == wanted.lower():
            return k
    w = wanted.replace(" ", "").lower()
    for k in keys:
        if k.replace(" ", "").lower() == w:
            return k
    raise RuntimeError(f"Requested channel '{wanted}' not found. Available: {keys}")


def select_channel(scope, prefer="Channel A"):
    keys = list(scope.channel_settings.keys())
    if not keys:
        raise RuntimeError("Scope exposes no channels via Inspector API.")
    if prefer in keys:
        return prefer
    for k in keys:
        if "A" in k:
            return k
    return keys[0]


def configure_trigger(scope, trigger_channel_name: str = "Channel B"):
    trig = scope.trigger_settings
    supported = list(getattr(trig, "supported_channel_names", []))
    if trigger_channel_name not in supported:
        raise RuntimeError(f"'{trigger_channel_name}' not supported. supported_channel_names={supported}")

    trig.channel_name = trigger_channel_name
    trig.level = TRIGGER_LEVEL_V

    slope_enum = type(trig.slope)
    if hasattr(slope_enum, "__members__") and "POSITIVE" in slope_enum.__members__:
        trig.slope = slope_enum.__members__["POSITIVE"]

    trig.delay = TRIGGER_DELAY_S
    trig.timeout = TRIGGER_TIMEOUT_S

    logger.info(
        f"Trigger configured: channel={trig.channel_name}, level={trig.level}V, slope={trig.slope}, "
        f"delay={trig.delay}s, timeout={trig.timeout}s"
    )


def resolve_fixed_value(length: int) -> Tuple[bytearray, str]:
    if TVLA_FIXED_VALUE_HEX is None:
        if TVLA_FIXED_SEED is None:
            return bytearray(length), "zero_fallback"
        rng = random.Random(TVLA_FIXED_SEED)
        return bytearray(rng.getrandbits(8) for _ in range(length)), f"python_rng_seed_{TVLA_FIXED_SEED}"

    hex_clean = TVLA_FIXED_VALUE_HEX.replace(" ", "").replace("_", "")
    try:
        fixed_value = bytearray.fromhex(hex_clean)
    except ValueError as exc:
        raise RuntimeError("TVLA_FIXED_VALUE_HEX is not valid hex.") from exc
    if len(fixed_value) != length:
        raise RuntimeError(
            f"TVLA_FIXED_VALUE_HEX decodes to {len(fixed_value)} bytes, expected {length}."
        )
    return fixed_value, "explicit_hex"



def create_tvla_fixed_vs_random(ins):
    for name in [
        "TVLA_FIXED_VS_RANDOM",
        "TVLA_FIXED_VS_RANDOM_SEMI_CONSTANT",
        "TVLA_FIXED_VS_RANDOM_CONSTANT",
    ]:
        if hasattr(DataSourceType, name):
            ds_type = getattr(DataSourceType, name)
            tvla_source = ins.create_tvla_data_source(ds_type)
            # Length and fixed value are NOT set here: Inspector zero-pads any previously
            # assigned fixed value when the buffer is resized, so both are configured
            # per-model inside acquire_one_model after the correct input_len is known.
            return tvla_source
    raise RuntimeError("Fixed-vs-Random TVLA DataSourceType not found in this Inspector install.")


####################################################################
# UART HELPERS
####################################################################
def serial_write_all(ser: serial.Serial, data: bytes) -> None:
    mv = memoryview(data)
    total = 0
    while total < len(data):
        n = ser.write(mv[total:])
        if n is None:
            n = 0
        total += n
    ser.flush()


def read_line_pyserial(ser: serial.Serial, timeout_s: float = 0.5) -> bytes:
    old_timeout = ser.timeout
    ser.timeout = 0.05
    buf = bytearray()
    t0 = time.time()
    try:
        while time.time() - t0 < timeout_s:
            b = ser.read(1)
            if not b:
                continue
            if b == b"\n":
                break
            buf.extend(b)
        return bytes(buf)
    finally:
        ser.timeout = old_timeout


def read_r_values(ser: serial.Serial, timeout_s: float = 0.5) -> bytes:
    """Read the R-values response that the TPU sends after s_lw inference.

    TPU protocol: b"R" + <NUM_R:u8> + <NUM_R bytes>
      NUM_R = number of r inputs (> 0, s_lw only)
      each byte = selected path index 0-based for that r input

    Only call this for s_lw models (expected_r_len > 0). ns_bl models send
    no R-values response at all.
    Returns the NUM_R selection bytes (empty bytes on timeout/error).
    Called immediately after source.get() — R bytes are already in the UART
    buffer because the TPU sends them right after lowering the trigger GPIO,
    which happens before the scope capture completes.
    """
    old_timeout = ser.timeout
    ser.timeout = timeout_s
    try:
        op = ser.read(1)
        if op != b"R":
            if op:
                logger.warning(f"read_r_values: unexpected opcode {op!r} (expected b'R')")
            return b""
        num_r_byte = ser.read(1)
        if not num_r_byte:
            logger.warning("read_r_values: timeout waiting for NUM_R byte")
            return b""
        num_r = num_r_byte[0]
        if num_r == 0:
            return b""
        data = ser.read(num_r)
        if len(data) != num_r:
            logger.warning(f"read_r_values: expected {num_r} bytes, got {len(data)}")
        return bytes(data)
    except Exception as exc:
        logger.warning(f"read_r_values error: {exc}")
        return b""
    finally:
        ser.timeout = old_timeout


def wait_for_ok_err(ser: serial.Serial, timeout_s: float = 180.0, log_prefix: str = "TPU") -> bytes:
    t0 = time.time()
    last_nonempty = b""
    while time.time() - t0 < timeout_s:
        line_raw = read_line_pyserial(ser, timeout_s=0.5)
        if not line_raw:
            continue
        clean = line_raw.strip().replace(b"\r", b"")
        if not clean:
            continue
        if clean.startswith(b"["):
            continue

        last_nonempty = clean
        logger.info(f"{log_prefix} RX line: raw={line_raw!r} clean={clean!r}")

        u = clean.upper()
        if u == b"OK":
            return b"OK"
        if u == b"ERR":
            return b"ERR"

    logger.info(f"{log_prefix} RX timeout waiting for OK/ERR. last_nonempty={last_nonempty!r}")
    return b""


def select_model_on_tpu(
    ser: serial.Serial,
    model_path: str,
    security_version: str,
    num_layers: int,
    num_paths: int,
    hardcode_r: bool = False,
    gen_inputs_on_tpu: bool = False,
    fixed_seed: Optional[int] = None,
    *,
    retries: int = 3,
    ack_timeout_s: float = 180.0,
    retry_sleep_s: float = 0.2,
) -> None:
    """Send a framed model-select command ('M' opcode) and wait for OK/ERR acknowledgement."""
    last_ack = b""

    for attempt in range(1, retries + 1):
        try:
            ser.reset_input_buffer()
            ser.reset_output_buffer()
        except Exception:
            pass

        if security_version == "ns_bl":
            if gen_inputs_on_tpu and fixed_seed is not None:
                payload_str = f"{model_path}|{security_version}|{fixed_seed}"
            else:
                payload_str = f"{model_path}|{security_version}"
        else:
            if gen_inputs_on_tpu and fixed_seed is not None:
                payload_str = f"{model_path}|{security_version}|{num_layers},{num_paths}|{1 if hardcode_r else 0}|{fixed_seed}"
            else:
                payload_str = f"{model_path}|{security_version}|{num_layers},{num_paths}|{1 if hardcode_r else 0}"
        if ENABLE_INFERENCE_TIMING:
            payload_str += "|timing=1"
        payload = payload_str.encode("utf-8")
        crc = binascii.crc_hqx(payload, 0xFFFF).to_bytes(2, "little")
        frame = b"M" + len(payload).to_bytes(2, "little") + payload + crc

        serial_write_all(ser, frame)

        ack = wait_for_ok_err(ser, timeout_s=ack_timeout_s, log_prefix="TPU")
        last_ack = ack

        if ack == b"OK":
            return

        logger.info(f"Model select attempt {attempt}/{retries} failed with {ack!r}")
        if attempt < retries:
            time.sleep(retry_sleep_s)

    raise RuntimeError(
        f"TPU model select failed after {retries} attempts. last_ack={last_ack!r} "
        f"(model_path={model_path}, sec={security_version}, NUM_R={num_layers}, NUM_P={num_paths})"
    )


####################################################################
# ACQUISITION FUNCTIONS
####################################################################
def _call_cleanup_method(obj, method_name: str, target_label: str) -> bool:
    """Best-effort no-argument cleanup call; tolerates missing or incompatible methods."""
    if obj is None:
        return False

    method = getattr(obj, method_name, None)
    if not callable(method):
        return False

    try:
        method()
        logger.info(f"{target_label}: called {method_name}()")
        return True
    except TypeError:
        logger.debug(f"{target_label}: skipped {method_name}() due to incompatible signature")
    except Exception as exc:
        exc_str = str(exc)
        # py4j raises an exception (not AttributeError) when the Java-side object
        # doesn't implement the method — treat this the same as "method not found".
        if "does not exist" in exc_str or "Py4JException" in type(exc).__name__:
            logger.debug(f"{target_label}: {method_name}() not available on Java object, skipping")
        else:
            logger.warning(f"{target_label}: {method_name}() failed: {exc}")

    return False


def cleanup_trs_resources(job, sink, model_base: str, out_trs: str, root_op=None):
    """Finalize and close per-model TRS resources before moving to the next descriptor."""
    logger.info(f"[{model_base}] Releasing TRS resources for {out_trs}")

    cleanup_attempted = False
    job_finalized = False

    cleanup_attempted = _call_cleanup_method(sink, "flush", "TRS sink") or cleanup_attempted

    for method_name in ("close", "stop", "finish", "dispose"):
        if _call_cleanup_method(job, method_name, "TRS job"):
            cleanup_attempted = True
            job_finalized = True
            break

    if job_finalized:
        for method_name in ("wait", "join"):
            if _call_cleanup_method(job, method_name, "TRS job"):
                cleanup_attempted = True
                break

    for method_name in ("close", "stop", "finish", "dispose"):
        if _call_cleanup_method(sink, method_name, "TRS sink"):
            cleanup_attempted = True
            break

    for method_name in ("close", "stop", "finish", "dispose"):
        if _call_cleanup_method(root_op, method_name, "TRS root operation"):
            cleanup_attempted = True
            break

    if not cleanup_attempted:
        logger.warning(
            f"[{model_base}] No explicit TRS cleanup method was found on the Inspector sink/job; "
            "handle release may still depend on Inspector internals."
        )

def acquire_one_model(
    ins,
    scope,
    source,
    tvla_source,
    tvla_sets: List[str],
    ser: serial.Serial,
    acquisition_channel: str,
    trigger_capture_channel: Optional[str],
    model_path: str,
    security_version: str,
    num_layers: int,
    num_paths: int,
    trs_suffix: str,
    input_mode: str,
    repeat_img: Optional[bytes],
    hardcode_r: bool = False,
    input_len: int = 0,
    input_shape: Optional[Tuple[int, ...]] = None,
    gen_inputs_on_tpu: bool = False,
    cropped_trace_start: Optional[int] = None,
    cropped_trace_samples: Optional[int] = None,
):
    model_base = os.path.basename(model_path)
    out_trs = os.path.join(OUT_DIR, make_trs_name(model_path, trs_suffix))

    # Crop is applied as a post-capture Inspector SubRange rather than by mutating
    # scope.sample_count, because the scope source is created once for all models.
    raw_capture_samples = int(scope.scope_settings.sample_count)
    start_sample = cropped_trace_start if cropped_trace_start is not None else 0
    if start_sample < 0:
        raise RuntimeError(f"cropped_trace_start must be >= 0, got {start_sample}")
    if start_sample >= raw_capture_samples:
        raise RuntimeError(
            f"cropped_trace_start={start_sample} is outside the configured capture length "
            f"({raw_capture_samples}). Increase NUMBER_OF_SAMPLES or reduce the crop start."
        )

    if cropped_trace_samples is None:
        effective_samples = raw_capture_samples - start_sample
    else:
        effective_samples = cropped_trace_samples

    if effective_samples <= 0:
        raise RuntimeError(f"cropped_trace_samples must be > 0, got {effective_samples}")
    if start_sample + effective_samples > raw_capture_samples:
        raise RuntimeError(
            f"Crop window [{start_sample}, {start_sample + effective_samples}) exceeds the configured "
            f"capture length ({raw_capture_samples}). Increase NUMBER_OF_SAMPLES or shrink the crop window."
        )

    use_subrange = (start_sample > 0) or (effective_samples < raw_capture_samples)

    _original_delay = scope.trigger_settings.delay
    scope.trigger_settings.delay = TRIGGER_DELAY_S

    _original_samples = scope.scope_settings.sample_count

    if input_len == 0:
        if input_shape is not None:
            input_len = 1
            for d in input_shape:
                input_len *= d
        else:
            raise RuntimeError(
                f"Descriptor for {model_path} has neither 'input_len' nor 'input_shape'."
            )
    elif input_shape is not None:
        derived_len = 1
        for d in input_shape:
            derived_len *= d
        if derived_len != input_len:
            raise RuntimeError(
                f"input_shape={input_shape} implies {derived_len} bytes but input_len={input_len}. "
                "Fix the descriptor so they agree."
            )

    if gen_inputs_on_tpu and input_mode not in {"tvla_fvr", "repeat_single"}:
        raise RuntimeError(
            f"gen_inputs_on_tpu=True requires input_mode 'tvla_fvr' or 'repeat_single', "
            f"got {input_mode!r}"
        )
    if gen_inputs_on_tpu and TVLA_FIXED_SEED is None:
        raise RuntimeError(
            "gen_inputs_on_tpu=True requires TVLA_FIXED_SEED to be set "
            "(TPU uses it to generate the reproducible fixed image)."
        )

    if not gen_inputs_on_tpu:
        # Scale UART write_timeout and scope trigger timeout to the actual wire transfer time.
        # The TPU raises the GPIO trigger only after it receives the full input payload, so the
        # scope must stay armed for the entire UART transfer (e.g. ~13 s at 115200 baud for
        # EfficientNet 224×224×3). Formula: 1.5× wire-time (clock-error margin) + 2 s overhead.
        _bytes_per_sec = ser.baudrate / 10.0   # 10 bits per UART byte (start + 8 data + stop)
        _raw_write_s = (input_len + 1) / _bytes_per_sec  # +1 for the 'P' opcode byte
        _write_timeout = max(5.0, 3.0 * _raw_write_s)
        ser.write_timeout = _write_timeout
        logger.info(
            f"UART write_timeout set to {_write_timeout:.1f}s "
            f"({input_len + 1} B @ {ser.baudrate} baud, wire_time={_raw_write_s:.1f}s)"
        )
        _trigger_timeout = max(TRIGGER_TIMEOUT_S, 1.5 * _raw_write_s + 2.0)
        scope.trigger_settings.timeout = _trigger_timeout
        logger.info(
            f"[{model_base}] Trigger timeout set to {_trigger_timeout:.1f}s "
            f"(UART wire_time={_raw_write_s:.1f}s)"
        )

    stage(f"MODEL START | {model_base} | sec={security_version} | num_r={num_layers}")
    logger.info(f"Output TRS: {out_trs}")
    logger.info(f"Planned traces: {NUMBER_OF_TRACES}")

    source.trace_meta_data.number_of_traces = NUMBER_OF_TRACES

    tsp = source.trace_meta_data.trace_set_parameters
    tsp["MODEL_PATH"] = model_path
    tsp["SECURITY_VERSION"] = security_version
    tsp["NUM_LAYERS"] = str(num_layers)
    tsp["NUM_PATHS"] = str(num_paths)
    tsp["SAMPLE_FREQUENCY"] = str(SAMPLE_FREQUENCY)
    tsp["RAW_CAPTURE_SAMPLES"] = str(raw_capture_samples)
    tsp["CROPPED_TRACE_START"] = str(start_sample)
    tsp["CROPPED_TRACE_SAMPLES"] = str(effective_samples)
    tsp["TRIG_CHANNEL"] = TRIGGER_CHANNEL_NAME
    tsp["TRIG_LEVEL_V"] = str(TRIGGER_LEVEL_V)
    tsp["TRIG_DELAY_S"] = str(TRIGGER_DELAY_S)
    tsp["TRIG_TIMEOUT_S"] = str(TRIGGER_TIMEOUT_S)
    tsp["CAPTURE_TRIGGER_WAVEFORM"] = str(bool(trigger_capture_channel))
    tsp["INPUT_WIRE_FMT"] = "U8"
    tsp["INPUT_MODE"] = input_mode
    tsp["EXP2_HARDCODE_R"] = str(bool(hardcode_r))
    tsp["INPUT_LEN"] = str(input_len)
    if input_shape is not None:
        tsp["INPUT_SHAPE"] = "x".join(str(d) for d in input_shape)  # e.g. "32x32x3"
    tsp["GEN_INPUTS_ON_TPU"] = str(gen_inputs_on_tpu)
    if input_mode == "repeat_half_half":
        all0_bytes = bytes(input_len)
        all1_bytes = bytes([0xFF] * input_len)
        tsp["HALF_HALF_ALL0_SHA256"] = hashlib.sha256(all0_bytes).hexdigest()
        tsp["HALF_HALF_ALL1_SHA256"] = hashlib.sha256(all1_bytes).hexdigest()
        tsp["HALF_HALF_SPLIT"] = str(NUMBER_OF_TRACES // 2)

    # Reconfigure TVLA source length per model. The fixed vector is managed entirely on
    # the Python side (tvla_fixed_img below) rather than via Inspector's internal value,
    # because py4j assignment does not reliably override it across launches.
    tvla_settings = getattr(tvla_source, "settings", None)
    if tvla_settings is not None and hasattr(tvla_settings, "length"):
        tvla_settings.length = input_len
        logger.info(f"TVLA source length set to {input_len} bytes for {model_base}")

    # Compute the deterministic fixed vector once; substituted into every Fixed-round trace.
    tvla_fixed_img: Optional[bytes] = None
    if TVLA_LOCK_FIXED_VALUE:
        fixed_value, fixed_origin = resolve_fixed_value(input_len)
        tvla_fixed_img = bytes(fixed_value)
        fixed_sha256 = hashlib.sha256(tvla_fixed_img).hexdigest()
        tsp["TVLA:FIXED_SHA256"] = fixed_sha256
        tsp["TVLA:FIXED_LEN"] = str(input_len)
        tsp["TVLA:FIXED_SOURCE"] = fixed_origin
        logger.info(
            f"[{model_base}] TVLA fixed vector: len={input_len}, "
            f"sha256={fixed_sha256}, source={fixed_origin}"
        )

    sink = None
    root_op = None
    job = None
    logical_written = 0
    attempts = 0
    empty_meas = 0
    r_vals_mismatch = 0
    start_t = time.time()
    max_attempts = NUMBER_OF_TRACES * 50 if not trigger_capture_channel else NUMBER_OF_TRACES * 80
    expected_r_len = max(0, int(num_layers))

    try:
        if use_subrange:
            logger.info(
                f"[{model_base}] Enabling Inspector SubRange: "
                f"firstSampleIndex={start_sample}, numberOfSamples={effective_samples}"
            )
            root_op = ManualInputOperation(ins, "SubRange", source.trace_meta_data)
            root_op.settings.firstSampleIndex = start_sample
            root_op.settings.numberOfSamples = effective_samples
            sink = TraceSetSink(ins, out_trs)
            root_op.connect(sink)
            job = root_op.run()
        else:
            sink = ManualInputTraceSetSink(ins, source.trace_meta_data, out_trs)
            job = sink.run()

        logger.info("Selecting model on TPU via UART...")
        t_sel0 = time.time()
        select_model_on_tpu(
            ser,
            model_path,
            security_version,
            num_layers,
            num_paths,
            hardcode_r=hardcode_r,
            gen_inputs_on_tpu=gen_inputs_on_tpu,
            fixed_seed=TVLA_FIXED_SEED if gen_inputs_on_tpu else None,
        )
        logger.info(f"TPU model select OK (took {time.time() - t_sel0:.2f}s)")

        if expected_r_len == 0:
            logger.info("R_GEN_VALS disabled for this model (expected R length = 0).")
        else:
            logger.info(f"R_GEN_VALS expected length per trace: {expected_r_len}")

        logger.info("Starting trace acquisition loop...")
        while logical_written < NUMBER_OF_TRACES and attempts < max_attempts:
            attempts += 1
            trace_input: Optional[bytes] = None

            if gen_inputs_on_tpu:
                # TPU generates pixel data locally; the host sends only a 1-byte command.
                # INPUT is not stored in the TRS because the host does not have the random
                # pixel values. TVLA:SET_INDEX (Fixed vs Random) is still recorded per trace.
                img = None
                if input_mode == "repeat_single":
                    last_name = "RepeatSingle"
                    tvla_set_index = -1
                    img_cmd = b"F"
                else:  # tvla_fvr
                    tvla_source.get()  # advance Inspector's interleaver; actual bytes discarded
                    last_name = getattr(tvla_source, "last_generator_name", "TVLA")
                    tvla_set_index = tvla_sets.index(last_name) if last_name in tvla_sets else -1
                    img_cmd = b"F" if tvla_set_index > 0 else b"V"
            else:
                img_cmd = None  # unused in P/G path
                if input_mode == "repeat_single":
                    if repeat_img is None:
                        repeat_img = bytes(resolve_fixed_value(input_len)[0])
                    img = repeat_img
                    last_name = "RepeatSingle"
                    tvla_set_index = -1
                elif input_mode == "repeat_half_half":
                    half = NUMBER_OF_TRACES // 2
                    if logical_written < half:
                        img = bytes(input_len)           # all-zeros
                        last_name = "All0"
                        tvla_set_index = 0
                    else:
                        img = bytes([0xFF] * input_len)  # all-ones
                        last_name = "All1"
                        tvla_set_index = 1
                else:
                    img = tvla_source.get()
                    if len(img) != input_len:
                        raise RuntimeError(f"TVLA source returned {len(img)} bytes, expected {input_len}")

                    last_name = getattr(tvla_source, "last_generator_name", "TVLA")
                    tvla_set_index = tvla_sets.index(last_name) if last_name in tvla_sets else -1

                    # Replace Inspector's fixed value with our seed-derived one.
                    # tvla_set_index > 0 identifies the Fixed (non-random) TVLA round.
                    if tvla_fixed_img is not None and tvla_set_index > 0:
                        img = tvla_fixed_img

                trace_input = bytes(img)

            if gen_inputs_on_tpu:
                # Arm before sending the command: GPIO fires within milliseconds of the
                # 1-byte command, so no UART transfer delays the trigger window.
                scope.arm()
                serial_write_all(ser, img_cmd)
            else:
                # Preload the image BEFORE arming so the slow UART transfer completes
                # before the trigger window opens. 'G' triggers inference immediately,
                # and the GPIO rises within milliseconds, well inside the 1 s timeout.
                serial_write_all(ser, b"P" + img)
                scope.arm()
                serial_write_all(ser, b"G")

            measurement = source.get()

            # ns_bl models send no R-values response; only read for s_lw (expected_r_len > 0).
            r_vals: Optional[bytes] = None
            if expected_r_len > 0:
                r_vals_raw = read_r_values(ser)
                if len(r_vals_raw) == expected_r_len:
                    r_vals = r_vals_raw
                elif len(r_vals_raw) < expected_r_len:
                    r_vals = r_vals_raw + (b"\xFF" * (expected_r_len - len(r_vals_raw)))
                    r_vals_mismatch += 1
                    if r_vals_mismatch <= 5 or r_vals_mismatch % 100 == 0:
                        logger.warning(
                            f"R_GEN_VALS short read: got={len(r_vals_raw)} expected={expected_r_len}; "
                            f"padded with 0xFF (count={r_vals_mismatch})"
                        )
                else:
                    r_vals = r_vals_raw[:expected_r_len]
                    r_vals_mismatch += 1
                    if r_vals_mismatch <= 5 or r_vals_mismatch % 100 == 0:
                        logger.warning(
                            f"R_GEN_VALS long read: got={len(r_vals_raw)} expected={expected_r_len}; "
                            f"truncated (count={r_vals_mismatch})"
                        )

            power_traces = list(measurement.get_traces(acquisition_channel))
            if not power_traces:
                empty_meas += 1
                continue
            power_t = power_traces[0]

            trig_t = None
            if trigger_capture_channel:
                trig_traces = list(measurement.get_traces(trigger_capture_channel))
                if not trig_traces:
                    empty_meas += 1
                    continue
                trig_t = trig_traces[0]

            pair_id = logical_written

            power_t.parameters["TVLA:SET_INDEX"] = tvla_set_index
            if trace_input is not None:
                power_t.parameters["INPUT"] = trace_input
            power_t.parameters["PAIR_ID"] = pair_id
            if r_vals is not None:
                power_t.parameters["R_GEN_VALS"] = r_vals
            power_t.parameters["TRACE_ROLE_INDEX"] = 0
            power_t.title = last_name
            job.put(power_t)

            if trig_t is not None:
                trig_t.parameters["TVLA:SET_INDEX"] = tvla_set_index
                if trace_input is not None:
                    trig_t.parameters["INPUT"] = trace_input
                trig_t.parameters["PAIR_ID"] = pair_id
                if r_vals is not None:
                    trig_t.parameters["R_GEN_VALS"] = r_vals
                trig_t.parameters["TRACE_ROLE_INDEX"] = 1
                trig_t.title = last_name
                job.put(trig_t)

            logical_written += 1

            if logical_written % PROGRESS_EVERY == 0 or logical_written == NUMBER_OF_TRACES:
                elapsed = time.time() - start_t
                rate = logical_written / elapsed if elapsed > 0 else 0.0
                remaining = (NUMBER_OF_TRACES - logical_written) / rate if rate > 0 else float("inf")
                logger.info(
                    f"[{model_base}] progress: {logical_written}/{NUMBER_OF_TRACES} "
                    f"({100.0 * logical_written / NUMBER_OF_TRACES:.1f}%) | "
                    f"elapsed={elapsed:.1f}s | rate={rate:.2f} tr/s | ETA={remaining:.1f}s | "
                    f"empty_meas={empty_meas}"
                )

        stage(f"MODEL END | {model_base}")
        logger.info(f"Stored (logical inferences): {logical_written}/{NUMBER_OF_TRACES}")
        logger.info(f"Attempts: {attempts}, empty_meas={empty_meas}")
        if expected_r_len > 0:
            logger.info(f"R_GEN_VALS length mismatches handled: {r_vals_mismatch}")
        logger.info(f"Saved: {sink.settings.fileName}")

        if logical_written < NUMBER_OF_TRACES:
            logger.info("WARNING: Stored fewer traces than requested. Check trigger/target stability.")
    finally:
        scope.trigger_settings.delay = _original_delay
        scope.scope_settings.sample_count = _original_samples
        cleanup_trs_resources(job=job, sink=sink, root_op=root_op, model_base=model_base, out_trs=out_trs)

####################################################################
# INFERENCE TIMING HELPERS
####################################################################
def extract_arch(model_path: str) -> str:
    """Derive a normalised arch label by stripping security prefix, λ/mp variant params, and _etpu suffix."""
    base = os.path.basename(model_path)
    stem = base[:-7] if base.endswith(".tflite") else base
    for sv in ("ns_bl_", "s_lw_"):
        if stem.startswith(sv):
            stem = stem[len(sv):]
            break
    if stem.endswith("_etpu"):
        stem = stem[:-5]
    stem = re.sub(r"_lmda.*", "", stem)
    return stem


def read_timing_response(ser: serial.Serial, timeout_s: float = 5.0):
    """Read TPU timing report (b'T' + count:u32le + avg_ns:u64le + min_ns:u64le + max_ns:u64le)."""
    old_timeout = ser.timeout
    ser.timeout = timeout_s
    try:
        op = ser.read(1)
        if op != b"T":
            logger.warning(f"read_timing_response: unexpected opcode {op!r} (expected b'T')")
            return None
        payload = ser.read(28)  # 4 + 8 + 8 + 8
        if len(payload) < 28:
            logger.warning(f"read_timing_response: short read ({len(payload)}/28 bytes)")
            return None
        count   = int.from_bytes(payload[0:4],  "little")
        avg_ns  = int.from_bytes(payload[4:12], "little")
        min_ns  = int.from_bytes(payload[12:20],"little")
        max_ns  = int.from_bytes(payload[20:28],"little")
        return count, avg_ns, min_ns, max_ns
    except Exception as exc:
        logger.warning(f"read_timing_response error: {exc}")
        return None
    finally:
        ser.timeout = old_timeout


def request_timing_stats(ser: serial.Serial, model_base: str):
    """Send b'T' opcode, read and log timing stats. Returns (count, avg_ns, min_ns, max_ns) or None."""
    try:
        serial_write_all(ser, b"T")
        result = read_timing_response(ser)
        if result:
            count, avg_ns, min_ns, max_ns = result
            logger.info(
                f"[{model_base}] Timing report: count={count}, "
                f"avg={avg_ns} ns ({avg_ns/1e6:.3f} ms), "
                f"min={min_ns} ns, max={max_ns} ns"
            )
        else:
            logger.warning(f"[{model_base}] Timing report: no response from TPU")
        return result
    except Exception as exc:
        logger.warning(f"[{model_base}] request_timing_stats error: {exc}")
        return None


def _is_ns_bl(model_path: str) -> bool:
    return os.path.basename(model_path).startswith("ns_bl_")


def write_timing_csv(timing_records: list, csv_path: str) -> None:
    """Merge new timing records into the CSV by model_path, recomputing overhead vs ns_bl baseline."""
    existing: dict = {}
    if os.path.isfile(csv_path):
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    mp = row["model_path"].strip()
                    existing[mp] = {
                        "model_path": mp,
                        "count":  int(row["infer_count"]),
                        "avg_ns": round(float(row["avg_ms"]) * 1_000_000),
                        "min_ns": round(float(row["min_ms"]) * 1_000_000),
                        "max_ns": round(float(row["max_ms"]) * 1_000_000),
                    }
        except Exception as exc:
            logger.warning(f"Could not read existing timing CSV (starting fresh): {exc}")

    for rec in timing_records:
        mp = rec["model_path"]
        if mp in existing:
            old = existing[mp]
            merged_count = old["count"] + rec["count"]
            merged_sum   = old["avg_ns"] * old["count"] + rec["avg_ns"] * rec["count"]
            existing[mp] = {
                "model_path": mp,
                "count":  merged_count,
                "avg_ns": merged_sum // merged_count,
                "min_ns": min(old["min_ns"], rec["min_ns"]),
                "max_ns": max(old["max_ns"], rec["max_ns"]),
            }
        else:
            existing[mp] = dict(rec)

    baselines: dict = {}
    for mp, rec in existing.items():
        if _is_ns_bl(mp):
            arch = extract_arch(mp)
            if arch not in baselines:
                baselines[arch] = rec["avg_ns"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model_path", "infer_count",
            "avg_ms", "min_ms", "max_ms",
            "ns_bl_avg_ms", "overhead_factor",
        ])
        for mp, rec in existing.items():
            arch      = extract_arch(mp)
            ns_bl_avg = baselines.get(arch)

            if ns_bl_avg and ns_bl_avg > 0 and not _is_ns_bl(mp):
                ns_bl_ms_col = f"{ns_bl_avg / 1e6:.3f}"
                factor_str   = f"{rec['avg_ns'] / ns_bl_avg:.3f}x"
            else:
                ns_bl_ms_col = ""
                factor_str   = ""

            writer.writerow([
                mp,
                rec["count"],
                f"{rec['avg_ns'] / 1e6:.3f}",
                f"{rec['min_ns'] / 1e6:.3f}",
                f"{rec['max_ns'] / 1e6:.3f}",
                ns_bl_ms_col,
                factor_str,
            ])

    logger.info(f"Timing CSV written: {os.path.abspath(csv_path)}")


####################################################################
# MAIN FUNCTION
####################################################################
def main():
    stage("SCRIPT START | Multi-model Inspector Python API acquisition")
    if INPUT_MODE not in {"tvla_fvr", "repeat_single", "repeat_half_half"}:
        raise RuntimeError(
            f"Unsupported INPUT_MODE='{INPUT_MODE}'. "
            "Expected 'tvla_fvr', 'repeat_single', or 'repeat_half_half'."
        )

    logger.info(f"Log file: {os.path.abspath(LOG_FILE)}")
    logger.info("Models:")
    for d in MODEL_DESCRIPTOR:
        logger.info(
            f" - {d['model_path']} | sec={d['security_version']} | "
            f"num_r={d['num_r']} | num_p={d['num_p']} | hardcode_r={d['hardcode_r']}"
        )

    logger.info(f"COM_PORT={COM_PORT} BAUDRATE={BAUDRATE}")
    logger.info(f"TRACES/MODEL={NUMBER_OF_TRACES} SAMPLES={NUMBER_OF_SAMPLES} Fs={SAMPLE_FREQUENCY}Hz BATCH={BATCH_SIZE}")
    logger.info(f"Trigger: {TRIGGER_CHANNEL_NAME}, level={TRIGGER_LEVEL_V}V, delay={TRIGGER_DELAY_S}s, timeout={TRIGGER_TIMEOUT_S}s")
    logger.info(f"CAPTURE_TRIGGER_WAVEFORM={CAPTURE_TRIGGER_WAVEFORM}")
    logger.info(f"INPUT_MODE={INPUT_MODE}")
    logger.info(f"Scope match: '{SCOPE_DESCRIPTION_SUBSTRING}'")
    logger.info(f"Output dir: {os.path.abspath(OUT_DIR)}")
    logger.info("")

    t0 = time.time()

    try:
        with riscure.inspector.connect() as ins:
            stage("STAGE | Connected to Inspector")
            scope = pick_scope(ins)

            stage("STAGE | Configure scope")
            settings = scope.scope_settings
            settings.sample_count = NUMBER_OF_SAMPLES
            settings.time_per_sample = 1 / SAMPLE_FREQUENCY
            settings.batch_size = BATCH_SIZE
            logger.info(
                f"Scope settings: sample_count={settings.sample_count}, "
                f"time_per_sample={settings.time_per_sample}, batch_size={settings.batch_size}"
            )

            acquisition_channel = resolve_channel_key(scope, select_channel(scope, prefer="Channel A"))
            logger.info(f"Acquisition channel selected: {acquisition_channel}")

            trigger_channel_key = resolve_channel_key(scope, TRIGGER_CHANNEL_NAME)

            enabled = {acquisition_channel}
            trigger_capture_channel = None
            if CAPTURE_TRIGGER_WAVEFORM:
                enabled.add(trigger_channel_key)
                trigger_capture_channel = trigger_channel_key

            for k in list(scope.channel_settings.keys()):
                scope.channel_settings[k].enabled = (k in enabled)

            logger.info(f"Enabled channels: {sorted(enabled)}")

            configure_trigger(scope, trigger_channel_key)

            logger.info("Calibrating scope...")
            scope.calibrate()
            logger.info("Scope calibration done.")

            stage("STAGE | Create scope source + TVLA generator")
            source = ins.create_scope_source(scope)

            tvla_source = create_tvla_fixed_vs_random(ins)
            tvla_sets = getattr(tvla_source, "tvla_sets", ["Random", "Fixed"])
            logger.info(f"TVLA sets: {tvla_sets}")

            if INPUT_MODE == "repeat_single":
                source.trace_meta_data.trace_set_parameters["INPUT_MODE"] = INPUT_MODE
            elif INPUT_MODE == "repeat_half_half":
                source.trace_meta_data.trace_set_parameters["INPUT_MODE"] = INPUT_MODE
                source.trace_meta_data.trace_set_parameters["HALF_HALF_SPLIT"] = str(NUMBER_OF_TRACES // 2)
                logger.info(
                    f"repeat_half_half: first {NUMBER_OF_TRACES // 2} traces → All0 (0x00 * N), "
                    f"next {NUMBER_OF_TRACES - NUMBER_OF_TRACES // 2} traces → All1 (0xFF * N)"
                )
            else:
                source.trace_meta_data.trace_set_parameters["INPUT_MODE"] = INPUT_MODE

            if TVLA_LOCK_FIXED_VALUE:
                source.trace_meta_data.trace_set_parameters["TVLA:FIXED_HEX_SET"] = str(TVLA_FIXED_VALUE_HEX is not None)
                if TVLA_FIXED_SEED is not None:
                    source.trace_meta_data.trace_set_parameters["TVLA:FIXED_SEED"] = str(TVLA_FIXED_SEED)

            for i, name in enumerate(tvla_sets):
                source.trace_meta_data.trace_set_parameters[f"TVLA:SET{i}"] = name

            stage("STAGE | Open UART to TPU")
            ser = serial.Serial(
                COM_PORT,
                BAUDRATE,
                timeout=0.01,
                write_timeout=2.0,
                rtscts=False,
                dsrdtr=False,
            )
            ser.break_condition = False
            ser.reset_input_buffer()
            ser.reset_output_buffer()
            logger.info(f"UART opened: {COM_PORT} @ {BAUDRATE}")

            try:
                banner = read_line_pyserial(ser, timeout_s=1.0)
                if banner:
                    logger.info(f"TPU banner: {banner!r}")
            except Exception:
                pass

            timing_records = []
            try:
                for d in MODEL_DESCRIPTOR:
                    acquire_one_model(
                        ins=ins,
                        scope=scope,
                        source=source,
                        tvla_source=tvla_source,
                        tvla_sets=tvla_sets,
                        ser=ser,
                        acquisition_channel=acquisition_channel,
                        trigger_capture_channel=trigger_capture_channel,
                        model_path=d["model_path"],
                        security_version=d["security_version"],
                        num_layers=d["num_r"],
                        num_paths=d["num_p"],
                        trs_suffix=d.get("trs_suffix", ""),
                        input_mode=INPUT_MODE,
                        repeat_img=None,
                        hardcode_r=d["hardcode_r"],
                        input_len=d.get("input_len", 0),
                        input_shape=d.get("input_shape", None),
                        gen_inputs_on_tpu=d.get("gen_inputs_on_tpu", False),
                        cropped_trace_start=d.get("cropped_trace_start", None),
                        cropped_trace_samples=d.get("cropped_trace_samples", None),
                    )

                    if ENABLE_INFERENCE_TIMING:
                        model_base = os.path.basename(d["model_path"])
                        stats = request_timing_stats(ser, model_base)
                        if stats:
                            count, avg_ns, min_ns, max_ns = stats
                            timing_records.append({
                                "model_path": d["model_path"],
                                "count":      count,
                                "avg_ns":     avg_ns,
                                "min_ns":     min_ns,
                                "max_ns":     max_ns,
                            })

            finally:
                try:
                    ser.close()
                    logger.info("UART closed.")
                except Exception:
                    pass

            if ENABLE_INFERENCE_TIMING and timing_records:
                write_timing_csv(timing_records, TIMING_CSV_FILE)

    except Exception as e:
        stage("SCRIPT ERROR")
        logger.error(str(e))
        logger.error(traceback.format_exc())
        raise

    finally:
        stage("SCRIPT END")
        logger.info(f"Total elapsed: {time.time() - t0:.2f}s")
        logger.info(f"Log saved to: {os.path.abspath(LOG_FILE)}")

if __name__ == "__main__":
    main()
