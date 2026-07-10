#!/usr/bin/env python3
"""
TPU-side unified inference runner (Mendel Linux) for trace collection.

UART protocol:
  - Model select (framed):
      b"M" + <len:u16le> + <payload utf-8> + <crc:u16le>

      ns_bl: payload = "model_path|ns_bl"               (exactly 2 fields)
      s_lw:  payload = "model_path|s_lw|NUM_R,NUM_P"    (3 fields)
             payload = "model_path|s_lw|NUM_R,NUM_P|hardcode_r"  (4 fields; hardcode_r defaults 0)
             hardcode_r = "1" or "0"

    Replies: "OK\n" or "ERR\n" (ERR on missing/unknown/extra fields)

  - Inference (uint8 image):
      b"I" + <image_input_len> bytes (uint8 pixels, HWC row-major)
      image_input_len is derived from the loaded model's image tensor shape
      (e.g. 784 for MNIST 28x28x1, 3072 for CIFAR-10 32x32x3)

  - Preload image (without inference):
      b"P" + <image_input_len> bytes (uint8 pixels, HWC row-major)
      Stores image in an internal buffer without running inference or toggling GPIO.
      Use this opcode when the UART transfer is slow (e.g. 150 KB at 115200 baud
      takes ~13 s), which would expire the oscilloscope trigger timeout before the
      GPIO rises. Pair with b"G" to trigger inference after arming the scope.

  - Go (run inference with preloaded image):
      b"G"
      Runs inference immediately using the image stored by the most recent b"P".
      Toggles GPIO and sends R-values exactly like b"I".
      Must be preceded by a b"P" for the same model; missing preload is an error.

  - Go with fixed input (TPU-generated, GEN_INPUTS_ON_TPU mode):
      b"F"
      Runs inference using the fixed image pre-computed at model load from the seed
      supplied in the model select frame. Toggles GPIO and sends R-values exactly
      like b"I". No image bytes are received over UART; host supplies seed once
      in the model select frame.

  - Go with random input (TPU-generated, GEN_INPUTS_ON_TPU mode):
      b"V"
      Generates a fresh random image (NumPy RNG, different each call), then runs
      inference. Toggles GPIO and sends R-values exactly like b"I". No image bytes
      are received over UART.

  - R-values response (sent by TPU after s_lw inference only, before next opcode):
      b"R" + <NUM_R:u8> + <NUM_R bytes>
      NUM_R = number of r inputs (> 0 for s_lw only)
      each byte = selected path index 0-based for that r input
      For s_lw one-hot: 0 .. NUM_P-1
      Host must read this after every I opcode for s_lw models.
      ns_bl models send NO R-values response.

The model may have:
  - ns_bl: image-only (no r inputs)
  - s_lw : image + NUM_R one-hot r vectors
"""

####################################################################
# IMPORTS
####################################################################

import os
import re
import time
import binascii
import random
import numpy as np
from periphery import GPIO, Serial
from pycoral.utils.edgetpu import make_interpreter

####################################################################
# CONSTANTS
####################################################################

UART_DEV = "/dev/ttymxc0"
UART_BAUD = 115200

GPIO_CHIP = "/dev/gpiochip2"
GPIO_LINE = 13  # pin 37

PRINT_EVERY_INFER = 0
ENABLE_TPU_GENERATED_INPUT_LOG = False

####################################################################
# UTILITY FUNCTIONS
####################################################################


def read_exact(uart: Serial, n: int) -> bytes:
    """Block until exactly n bytes are received from UART."""
    buf = bytearray()
    while len(buf) < n:
        chunk = uart.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
    return bytes(buf)


def read_u16_le(uart: Serial) -> int:
    """Read a little-endian u16 from UART."""
    b = read_exact(uart, 2)
    return int.from_bytes(b, "little")


def num_elems(shape) -> int:
    """Return the product of all dimensions in a tensor shape."""
    n = 1
    for d in shape:
        n *= int(d)
    return int(n)

####################################################################
# MODELRUNNER CLASS
####################################################################


class ModelRunner:
    """Loads and runs Edge TPU models for both ns_bl and s_lw security variants."""

    def __init__(self, trigger: GPIO, uart: Serial):
        self.trigger = trigger
        self.uart = uart
        self.interpreter = None

        self.model_path = None
        self.security_version = "auto"

        self.num_layers_hint = None
        self.num_paths_hint = None

        self.image_input = None          # input_details dict for the image tensor
        self.image_input_len = 0         # flat byte count derived from image tensor shape
        self.r_inputs = []               # list of input_details dict
        self.output_details = None

        self.infer_count = 0
        self.hardcode_r = False
        self.preloaded_img = None    # set by b"P", consumed by b"G"
        self.fixed_img = None        # set at model load from seed; used by b"F"
        self.generated_input_log_path = None
        self.generated_input_log_fh = None
        self.generated_input_log_count = 0

        self._infer_time_ns_sum = 0
        self._infer_time_ns_count = 0
        self._infer_time_ns_min = 0
        self._infer_time_ns_max = 0
        self.timing_enabled = False

    def _auto_map_inputs(self):
        """
        Automatically map model inputs to image and r-input tensors.

        The image tensor is identified as the input with the most elements
        (r-inputs are small one-hot vectors, so they are always smaller).
        Ties are broken by preferring uint8 dtype. This works for any image
        shape — flat MNIST (784), MNIST CNN (28x28x1), CIFAR-10 (32x32x3), etc.
        """
        inputs = list(self.interpreter.get_input_details())
        if not inputs:
            raise RuntimeError("Model has no inputs?")

        def sort_key(det):
            elems = num_elems(det.get("shape", [1]))
            is_u8 = int(np.dtype(det.get("dtype", np.uint8)) == np.uint8)
            return (elems, is_u8)

        img = max(inputs, key=sort_key)
        self.image_input = img
        self.image_input_len = num_elems(img.get("shape", []))

        print(
            f"Image input: index={img['index']} shape={tuple(img.get('shape', []))} "
            f"dtype={np.dtype(img.get('dtype', np.uint8))} len={self.image_input_len}"
        )

        r_all = [d for d in inputs if int(d["index"]) != int(self.image_input["index"])]
        r_all.sort(key=lambda d: int(d["index"]))
        self.r_inputs = r_all

    def load_model(
        self,
        model_path: str,
        security_version: str,
        num_r: int = 0,
        num_p: int = 0,
        hardcode_r: bool = False,
        fixed_seed: int = None,
        timing_enabled: bool = False,
    ):
        """Load a .tflite model onto the Edge TPU interpreter and configure input/output mappings."""
        self.model_path = model_path
        self.security_version = security_version
        self.hardcode_r = bool(hardcode_r)
        self.num_layers_hint = int(num_r)
        self.num_paths_hint = int(num_p)

        self.infer_count = 0
        self.timing_enabled = bool(timing_enabled)
        self._infer_time_ns_sum = 0
        self._infer_time_ns_count = 0
        self._infer_time_ns_min = 0
        self._infer_time_ns_max = 0

        self.interpreter = make_interpreter(*model_path.split("@"))
        self.interpreter.allocate_tensors()

        self._auto_map_inputs()

        self._close_generated_input_log()
        self.fixed_img = None
        if fixed_seed is not None:
            rng = random.Random(fixed_seed)
            self.fixed_img = bytes(rng.getrandbits(8) for _ in range(self.image_input_len))
            print(f"Fixed image pre-computed: len={self.image_input_len}, seed={fixed_seed}")
            if ENABLE_TPU_GENERATED_INPUT_LOG:
                self._open_generated_input_log(fixed_seed)

        outs = self.interpreter.get_output_details()
        if not outs:
            raise RuntimeError("Model has no outputs?")
        self.output_details = outs[0]

        detected_num_r = len(self.r_inputs)
        detected_num_p = None
        if detected_num_r > 0:
            shp0 = tuple(self.r_inputs[0].get("shape", ()))
            detected_num_p = num_elems(shp0)

        if self.num_layers_hint != detected_num_r:
            print(f"WARNING: num_r={self.num_layers_hint} from payload but model has {detected_num_r} r inputs")
        if detected_num_p is not None and self.num_paths_hint != detected_num_p:
            print(f"WARNING: num_p={self.num_paths_hint} from payload but first r input has {detected_num_p} elems")

    # --------------------- helpers ---------------------

    @staticmethod
    def _reshape_like(det, flat_vec: np.ndarray) -> np.ndarray:
        """Reshape flat_vec to match the tensor shape from input_details dict."""
        shp = tuple(det.get("shape", ()))
        if not shp:
            return flat_vec.reshape(())
        if num_elems(shp) == flat_vec.size:
            return flat_vec.reshape(shp)
        if len(shp) == 2 and int(shp[0]) == 1 and int(shp[1]) == flat_vec.size:
            return flat_vec.reshape((1, flat_vec.size))
        return flat_vec

    def _set_image_u8(self, img_bytes: bytes):
        """Set the image input tensor from raw uint8 pixel bytes, casting to the model's dtype."""
        det = self.image_input
        idx = int(det["index"])
        dt = np.dtype(det.get("dtype", np.uint8))

        x_u8 = np.frombuffer(img_bytes, dtype=np.uint8)

        if dt == np.uint8:
            arr = self._reshape_like(det, x_u8)
        elif dt == np.int8:
            # map 0..255 to int8 domain in a simple way (rare for MNIST input)
            arr = self._reshape_like(det, (x_u8.astype(np.int16) - 128).clip(-128, 127).astype(np.int8))
        elif dt == np.float16:
            arr = self._reshape_like(det, x_u8.astype(np.float16))
        else:
            arr = self._reshape_like(det, x_u8.astype(np.float32))

        self.interpreter.set_tensor(idx, arr)

    def _make_onehot_for_det(self, det, sel: int):
        """Build a one-hot vector for path index sel, quantized to the tensor's dtype."""
        shp = tuple(det.get("shape", ()))
        NUM_P = num_elems(shp) if shp else (self.num_paths_hint or 0)
        if NUM_P <= 0:
            raise RuntimeError("Invalid r tensor shape; cannot determine num_paths")

        sel = int(sel) % NUM_P
        oh = np.zeros((NUM_P,), dtype=np.float32)
        oh[sel] = 1.0

        dtype_r = np.dtype(det.get("dtype", np.float32))
        scale, zero = det.get("quantization", (0.0, 0))

        if dtype_r == np.uint8:
            if scale and scale > 0:
                q = np.round(oh / scale + zero).clip(0, 255).astype(np.uint8)
            else:
                q = oh.clip(0, 1).astype(np.uint8)
            return self._reshape_like(det, q)

        if dtype_r == np.int8:
            if scale and scale > 0:
                q = np.round(oh / scale + zero).clip(-128, 127).astype(np.int8)
            else:
                q = (oh * 127.0).astype(np.int8)
            return self._reshape_like(det, q)

        if dtype_r == np.float16:
            return self._reshape_like(det, oh.astype(np.float16))
        return self._reshape_like(det, oh.astype(np.float32))

    def _set_r_onehot(self, det, sel: int):
        idx = int(det["index"])
        arr = self._make_onehot_for_det(det, sel)
        self.interpreter.set_tensor(idx, arr)

    def _close_generated_input_log(self) -> None:
        """Close the current TPU-generated input preview log, if one is open."""
        if self.generated_input_log_fh is not None:
            try:
                self.generated_input_log_fh.close()
            except Exception:
                pass
        self.generated_input_log_fh = None
        self.generated_input_log_path = None
        self.generated_input_log_count = 0

    @staticmethod
    def _format_input_preview(img_bytes: bytes, preview_len: int = 20) -> str:
        """Format the first preview_len bytes in byte order as uppercase hex."""
        return " ".join(f"{byte:02X}" for byte in img_bytes[:preview_len])

    def _open_generated_input_log(self, fixed_seed: int) -> None:
        """
        Create a per-model log file for TPU-generated TVLA inputs.
        The file stores the first 20 bytes (byte[0]..byte[19], MSB-first) of
        each fixed/random image produced via the F/V opcodes.
        """
        self._close_generated_input_log()

        base_dir = os.path.dirname(os.path.abspath(__file__))
        log_dir = os.path.join(base_dir, "tpu_generated_input_logs")
        os.makedirs(log_dir, exist_ok=True)

        model_path_only = (self.model_path or "model").split("@", 1)[0]
        model_stem = os.path.splitext(os.path.basename(model_path_only))[0]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.generated_input_log_path = os.path.join(
            log_dir,
            f"{model_stem}_gen_inputs_{timestamp}.txt",
        )
        self.generated_input_log_fh = open(
            self.generated_input_log_path,
            "w",
            encoding="utf-8",
            buffering=1,
        )

        fh = self.generated_input_log_fh
        fh.write("# TPU-generated input preview log\n")
        fh.write(f"# model_path={self.model_path}\n")
        fh.write(f"# security_version={self.security_version}\n")
        fh.write(f"# image_input_len={self.image_input_len}\n")
        fh.write(f"# fixed_seed={fixed_seed}\n")
        fh.write("# preview_format=first_20_bytes_msb_first_hex\n")
        fh.write("# columns=index kind first20_hex\n")
        if self.fixed_img is not None:
            fh.write(
                f"# fixed_template_first20_hex={self._format_input_preview(self.fixed_img)}\n"
            )

        print(f"Generated input preview log: {self.generated_input_log_path}")

    def log_generated_input_preview(self, kind: str, img_bytes: bytes) -> None:
        """Append the first 20 bytes of a TPU-generated input to the preview log."""
        if self.generated_input_log_fh is None:
            return

        self.generated_input_log_count += 1
        preview = self._format_input_preview(img_bytes)
        self.generated_input_log_fh.write(
            f"{self.generated_input_log_count:06d}\t{kind}\t{preview}\n"
        )

    # --------------------- inference ---------------------

    def run_inference_u8(self, img_bytes: bytes):
        """Set inputs, run inference with GPIO trigger, and send r-values (s_lw only)."""
        if self.interpreter is None:
            raise RuntimeError("No model loaded yet")
        self.infer_count += 1

        self._set_image_u8(img_bytes)
        selections = self._set_r_inputs()
        self._invoke_with_trigger()
        if selections:
            self._send_r_values(selections)

    def _set_r_inputs(self) -> list:
        """Set all r-input tensors; returns selected path indices for UART response."""
        n_r = len(self.r_inputs)
        selections = []

        if n_r == 0:
            return selections

        # hardcode_r: always select path 0 (used when r-inputs must be fixed for reproducibility)
        if self.hardcode_r:
            for det in self.r_inputs:
                shp = tuple(det.get("shape", ()))
                NUM_P = num_elems(shp) if shp else (self.num_paths_hint or 0)
                if NUM_P <= 1:
                    raise RuntimeError("Scalar r inputs are not supported by this script.")
                self._set_r_onehot(det, 0)
                selections.append(0)
            return selections

        for det in self.r_inputs:
            shp = tuple(det.get("shape", ()))
            NUM_P = num_elems(shp) if shp else (self.num_paths_hint or 0)
            if NUM_P <= 1:
                raise RuntimeError("Scalar r inputs are not supported by this script.")
            sel = int(np.random.randint(NUM_P))
            self._set_r_onehot(det, sel)
            selections.append(sel)

        return selections

    def _send_r_values(self, selections: list) -> None:
        """
        Send r selections to host after every inference.
        Format: b"R" + <NUM_R:u8> + <NUM_R bytes>
          NUM_R        = len(selections)  (0 for ns_bl)
          selections[i] = path index chosen for r input i (0-based)
        """
        NUM_R = len(selections)
        payload = bytes([NUM_R] + [int(s) & 0xFF for s in selections])
        self.uart.write(b"R" + payload)

    def _invoke_with_trigger(self):
        """Assert GPIO high, invoke model, deassert GPIO low — the scope triggers on this edge."""
        t0 = time.perf_counter_ns()
        self.trigger.write(True)
        self.interpreter.invoke()
        self.trigger.write(False)
        elapsed_ns = time.perf_counter_ns() - t0

        if self.timing_enabled:
            self._infer_time_ns_sum += elapsed_ns
            self._infer_time_ns_count += 1
            if self._infer_time_ns_count == 1:
                self._infer_time_ns_min = elapsed_ns
                self._infer_time_ns_max = elapsed_ns
            else:
                if elapsed_ns < self._infer_time_ns_min:
                    self._infer_time_ns_min = elapsed_ns
                if elapsed_ns > self._infer_time_ns_max:
                    self._infer_time_ns_max = elapsed_ns

        if PRINT_EVERY_INFER > 0 and (self.infer_count % PRINT_EVERY_INFER == 0):
            print(f"Inference #{self.infer_count}  r_inputs={len(self.r_inputs)}  security_version={self.security_version}")

    def _send_timing_report(self) -> None:
        """Send GPIO-rise-to-fall timing stats (b'T' + count:u32le + avg/min/max:u64le each)."""
        n = self._infer_time_ns_count
        avg_ns = (self._infer_time_ns_sum // n) if n > 0 else 0
        payload = (
            n.to_bytes(4, "little") +
            avg_ns.to_bytes(8, "little") +
            self._infer_time_ns_min.to_bytes(8, "little") +
            self._infer_time_ns_max.to_bytes(8, "little")
        )
        self.uart.write(b"T" + payload)


####################################################################
# PARSING FUNCTIONS
####################################################################

_KNOWN_SECURITY_VERSIONS = {"ns_bl", "s_lw"}


def parse_model_select_line(line: str):
    """
    Parse the model selection payload from UART.
    Strict parsing — no backward compatibility.

      ns_bl: "model_path|ns_bl"                          (exactly 2 fields)
      s_lw:  "model_path|s_lw|NUM_R,NUM_P"               (3 fields)
             "model_path|s_lw|NUM_R,NUM_P|hardcode_r"    (4 fields; hardcode_r defaults False)

    Optional last field (any format): "timing=1" or "timing=0".
    Stripped before all other parsing so field counts are unaffected.

    Raises ValueError with a descriptive message on any validation failure.
    Returns (model_path, security_version, num_r, num_p, hardcode_r, fixed_seed, timing_enabled).
    """
    parts = [p.strip() for p in line.split("|")]

    # Pop optional timing flag from the last field before any other parsing.
    timing_enabled = False
    if parts and parts[-1].startswith("timing="):
        timing_enabled = parts[-1] not in ("timing=", "timing=0", "timing=false", "timing=False")
        parts = parts[:-1]

    if len(parts) < 2:
        raise ValueError(
            f"Payload must have at least 2 fields (model_path|security_version), got {len(parts)}"
        )

    model_path = parts[0]
    security_version = parts[1]

    if not model_path:
        raise ValueError("model_path field is empty")
    if security_version not in _KNOWN_SECURITY_VERSIONS:
        raise ValueError(
            f"Unknown security_version '{security_version}'; "
            f"expected one of {sorted(_KNOWN_SECURITY_VERSIONS)}"
        )

    if security_version == "ns_bl":
        if len(parts) not in (2, 3):
            raise ValueError(
                f"ns_bl payload must be 'model_path|ns_bl[|fixed_seed]' (2 or 3 fields), "
                f"got {len(parts)}"
            )
        fixed_seed = int(parts[2]) if len(parts) == 3 else None
        return model_path, security_version, 0, 0, False, fixed_seed, timing_enabled

    # s_lw: NUM_R,NUM_P required; hardcode_r optional
    if len(parts) < 3:
        raise ValueError(
            "s_lw payload requires NUM_R,NUM_P field: 'model_path|s_lw|NUM_R,NUM_P[|hardcode_r]'"
        )
    if len(parts) > 5:
        raise ValueError(f"s_lw payload expects 3, 4, or 5 fields, got {len(parts)}")

    nums = [int(x) for x in re.findall(r"\d+", parts[2])]
    if len(nums) < 2:
        raise ValueError(
            f"NUM_R,NUM_P field '{parts[2]}' could not be parsed as two integers"
        )
    num_r, num_p = nums[0], nums[1]

    hardcode_r = False
    if len(parts) >= 4:
        hardcode_r = parts[3].strip() not in ("", "0", "false", "False")

    fixed_seed = int(parts[4]) if len(parts) == 5 else None
    return model_path, security_version, num_r, num_p, hardcode_r, fixed_seed, timing_enabled


####################################################################
# MAIN FUNCTION
####################################################################


def main():
    """Initialize UART and GPIO, then block in the opcode dispatch loop."""
    uart = Serial(UART_DEV, UART_BAUD)
    trigger = GPIO(GPIO_CHIP, GPIO_LINE, "out")
    runner = ModelRunner(trigger, uart)

    print("TPU Inference Auto Runner Started")
    uart.write(b"READY\n")

    while True:
        op = read_exact(uart, 1)

        if op == b"M":
            try:
                uart.write(b"BUSY\n")

                n = read_u16_le(uart)
                payload = read_exact(uart, n)
                crc_rx = read_u16_le(uart)

                crc = binascii.crc_hqx(payload, 0xFFFF)
                if crc != crc_rx:
                    print("MODEL LOAD ERROR: CRC mismatch (corrupted UART frame)")
                    uart.write(b"ERR\n")
                    continue

                line = payload.decode("utf-8", errors="strict")
                model_path, sec, num_r, num_p, hardcode_r, fixed_seed, timing_en = parse_model_select_line(line)

                if not os.path.isabs(model_path):
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    model_path = os.path.join(base_dir, model_path)

                runner.load_model(
                    model_path,
                    security_version=sec,
                    num_r=num_r,
                    num_p=num_p,
                    hardcode_r=hardcode_r,
                    fixed_seed=fixed_seed,
                    timing_enabled=timing_en,
                )
                uart.write(b"OK\n")

            except Exception as e:
                print("MODEL LOAD ERROR:", e)
                try:
                    uart.write(b"ERR\n")
                except Exception:
                    pass

        elif op == b"I":
            try:
                if runner.interpreter is None:
                    print("INFERENCE(I) ERROR: no model loaded")
                    continue
                img = read_exact(uart, runner.image_input_len)
                runner.run_inference_u8(img)
            except Exception as e:
                print("INFERENCE(I) ERROR:", e)

        elif op == b"P":
            # Preload image into buffer without running inference.
            # The host sends this before arming the scope so that the slow UART
            # transfer completes before the oscilloscope trigger window starts.
            try:
                if runner.interpreter is None:
                    print("PRELOAD(P) ERROR: no model loaded")
                    continue
                runner.preloaded_img = read_exact(uart, runner.image_input_len)
            except Exception as e:
                print("PRELOAD(P) ERROR:", e)

        elif op == b"G":
            # Go: run inference with the image stored by the most recent b"P".
            # The host arms the scope BEFORE sending this opcode, so the GPIO
            # trigger fires within milliseconds — no long trigger timeout needed.
            try:
                if runner.interpreter is None:
                    print("GO(G) ERROR: no model loaded")
                    continue
                if runner.preloaded_img is None:
                    print("GO(G) ERROR: no image preloaded (send P opcode first)")
                    continue
                runner.run_inference_u8(runner.preloaded_img)
                runner.preloaded_img = None
            except Exception as e:
                print("GO(G) ERROR:", e)

        elif op == b"F":
            # GEN_INPUTS_ON_TPU: run inference with the pre-computed fixed image.
            # Same bytes every call for this model session (seed from model select frame).
            try:
                if runner.interpreter is None:
                    print("GO_FIXED(F) ERROR: no model loaded")
                    continue
                if runner.fixed_img is None:
                    print("GO_FIXED(F) ERROR: no fixed image (seed not sent in model select)")
                    continue
                runner.run_inference_u8(runner.fixed_img)
                runner.log_generated_input_preview("FIXED", runner.fixed_img)
            except Exception as e:
                print("GO_FIXED(F) ERROR:", e)

        elif op == b"V":
            # GEN_INPUTS_ON_TPU: run inference with a freshly generated random image.
            # Different bytes each call; no image data received over UART.
            try:
                if runner.interpreter is None:
                    print("GO_RANDOM(V) ERROR: no model loaded")
                    continue
                rand_img = np.random.randint(0, 256, runner.image_input_len, dtype=np.uint8).tobytes()
                runner.run_inference_u8(rand_img)
                runner.log_generated_input_preview("RANDOM", rand_img)
            except Exception as e:
                print("GO_RANDOM(V) ERROR:", e)

        elif op == b"T":
            # Timing query: send GPIO-rise-to-fall stats accumulated since last model load.
            try:
                runner._send_timing_report()
            except Exception as e:
                print("TIMING_REPORT ERROR:", e)

        else:
            pass  # unknown opcode — silently ignored

if __name__ == "__main__":
    main()
