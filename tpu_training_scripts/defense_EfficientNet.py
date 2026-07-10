# -*- coding: utf-8 -*-
"""
EfficientNet-EdgeTPU-S with Stochastic Weight Defense on first 2 conv layers.

Defense applied to:
  - Defended Layer 0: Stem Conv2D (3x3, stride 2, 3→24)
  - Defended Layer 1: Stage1 Block1 Fused Conv2D (3x3, stride 1, 24→96)

Everything else (project conv, stages 2-6, head) is regular (non-defended).

Usage:
  python EfficientNet_EdgeTPU_defense.py --num_paths 2 --lambda_div 0.3 --epochs 30
"""

import time
import sys
import pathlib
import shutil
import subprocess
import argparse
import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════
class Logger(object):
    def __init__(self, filename="training_log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def print_header(text):
    print("\n" + "-" * 75)
    print(text)
    print("-" * 75 + "\n")


# ═══════════════════════════════════════════════════════════════════════
# EfficientNet-EdgeTPU-S Architecture Constants
# ═══════════════════════════════════════════════════════════════════════
BLOCK_CONFIGS = [
    # (repeats, kernel, stride, expand_ratio, in_ch, out_ch, fused, skip)
    (1, 3, 1, 4,  24,  24,  True,  False),
    (2, 3, 2, 8,  24,  32,  True,  True),
    (4, 3, 2, 8,  32,  48,  True,  True),
    (5, 5, 2, 8,  48,  96,  False, True),
    (4, 5, 1, 8,  96,  144, False, True),
    (2, 5, 2, 8,  144, 192, False, True),
]

BN_MOMENTUM = 0.99
BN_EPSILON = 1e-3


def _bn_relu(x, name_prefix):
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name=f"{name_prefix}_bn"
    )(x)
    x = layers.ReLU(name=f"{name_prefix}_relu")(x)
    return x


def _fused_mbconv_block(x, kernel_size, stride, expand_ratio, in_ch, out_ch,
                         use_skip, block_name):
    shortcut = x
    expanded_ch = in_ch * expand_ratio
    x = layers.Conv2D(expanded_ch, kernel_size, strides=stride, padding="same",
                      use_bias=False, name=f"{block_name}_fused_conv")(x)
    x = _bn_relu(x, f"{block_name}_fused")
    x = layers.Conv2D(out_ch, 1, strides=1, padding="same",
                      use_bias=False, name=f"{block_name}_project_conv")(x)
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name=f"{block_name}_project_bn"
    )(x)
    if use_skip and stride == 1 and in_ch == out_ch:
        x = layers.Add(name=f"{block_name}_add")([shortcut, x])
    return x


def _mbconv_block(x, kernel_size, stride, expand_ratio, in_ch, out_ch,
                   use_skip, block_name):
    shortcut = x
    expanded_ch = in_ch * expand_ratio
    x = layers.Conv2D(expanded_ch, 1, strides=1, padding="same",
                      use_bias=False, name=f"{block_name}_expand_conv")(x)
    x = _bn_relu(x, f"{block_name}_expand")
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, padding="same",
                                use_bias=False, name=f"{block_name}_dwconv")(x)
    x = _bn_relu(x, f"{block_name}_dw")
    x = layers.Conv2D(out_ch, 1, strides=1, padding="same",
                      use_bias=False, name=f"{block_name}_project_conv")(x)
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name=f"{block_name}_project_bn"
    )(x)
    if use_skip and stride == 1 and in_ch == out_ch:
        x = layers.Add(name=f"{block_name}_add")([shortcut, x])
    return x


def build_tail_model(tail_h, tail_w, num_classes=10):
    """Build the non-defended portion of EfficientNet-EdgeTPU-S.

    Input: output of defended head = [B, tail_h, tail_w, 96].
    This tail handles: stage1 project conv + stages 2-6 + classifier head.
    """
    tail_input = tf.keras.Input(shape=(tail_h, tail_w, 96), name="tail_input")
    x = tail_input

   
    x = layers.Conv2D(24, 1, strides=1, padding="same", use_bias=False,
                      name="stage1_block1_project_conv")(x)
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name="stage1_block1_project_bn"
    )(x)
    

   
    for stage_idx, (repeats, k, s, e, in_ch, out_ch, fused, skip) in enumerate(BLOCK_CONFIGS):
        if stage_idx == 0:
            continue  # Stage 1 block 1 is already handled above
        for repeat_idx in range(repeats):
            block_name = f"stage{stage_idx + 1}_block{repeat_idx + 1}"
            block_stride = s if repeat_idx == 0 else 1
            block_in_ch = in_ch if repeat_idx == 0 else out_ch
            if fused:
                x = _fused_mbconv_block(x, k, block_stride, e, block_in_ch,
                                         out_ch, skip, block_name)
            else:
                x = _mbconv_block(x, k, block_stride, e, block_in_ch,
                                   out_ch, skip, block_name)

    # ---- Head ----
    x = layers.Conv2D(1280, 1, strides=1, padding="same", use_bias=False,
                      name="head_conv")(x)
    x = _bn_relu(x, "head")
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           name="predictions")(x)

    return models.Model(inputs=tail_input, outputs=outputs, name="tail")



class SECURE_EFFICIENTNET_EDGETPU(tf.Module):
    def __init__(self, num_classes=10, num_paths=2, lambda_div=0.3,
                 learning_rate=1e-3, resolution=64):
        super().__init__()

        self.num_classes     = num_classes
        self.num_paths       = num_paths
        self.lambda_div      = lambda_div
        self.num_defended    = 2
        self.num_param_layers = 2  
        self.is_cnn          = True
        self.resolution      = resolution

        self.optimizer = tf.optimizers.Adam(learning_rate=learning_rate)

        # ---- Defended Layer 0: Stem Conv (3x3, stride 2, 3→24) ----
        self.stem_W = tf.Variable(
            tf.random.normal([num_paths, 3, 3, 3, 24], stddev=0.1),
            name="stem_W_stacked"
        )
        self.stem_b = tf.Variable(
            tf.zeros([num_paths, 24]),
            name="stem_b_stacked"
        )
        self.stem_bn = layers.BatchNormalization(
            momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name="stem_bn"
        )

        # ---- Defended Layer 1: Stage1 Fused Conv (3x3, stride 1, 24→96) ----
        # expand_ratio=4, in=24, expanded=4*24=96
        self.fused1_W = tf.Variable(
            tf.random.normal([num_paths, 3, 3, 24, 96], stddev=0.1),
            name="fused1_W_stacked"
        )
        self.fused1_b = tf.Variable(
            tf.zeros([num_paths, 96]),
            name="fused1_b_stacked"
        )
        self.fused1_bn = layers.BatchNormalization(
            momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name="fused1_bn"
        )

        # Collect stacked weight references for diversity loss & masking
        self.W_stacked = [self.stem_W, self.fused1_W]
        self.b_stacked = [self.stem_b, self.fused1_b]
        self.param_layer_types = ['conv', 'conv']
        
        # Create random computation orders for security
        self.computation_orders = [
            tf.constant(np.random.permutation(num_paths), dtype=tf.int32),
            tf.constant(np.random.permutation(num_paths), dtype=tf.int32)
        ]


        tail_h = resolution // 2
        tail_w = resolution // 2
        self.tail = build_tail_model(tail_h, tail_w, num_classes)

    def _defended_conv(self, x, W_stacked, b_stacked, bn_layer, r_onehot,
                       strides, layer_idx, training=False):

        r_float = tf.cast(r_onehot, tf.float32)
        sel_parts = tf.split(r_float, num_or_size_splits=self.num_paths, axis=0)
        
        # Stack sel_parts into tensor for tf.gather (graph mode compatibility)
        sel_stacked = tf.stack(sel_parts, axis=0)  # Shape: [num_paths, 1]

        x_accum = 0.0
        comp_order = self.computation_orders[layer_idx]
        for i in range(self.num_paths):
            p = comp_order[i]  # Shuffled index
            K_p = W_stacked[p]
            b_p = b_stacked[p]
            out_p = tf.nn.conv2d(
                x, K_p,
                strides=[1, strides, strides, 1],
                padding='SAME'
            ) + b_p
            # Use tf.gather instead of sel_parts[p] for graph mode
            w_p = tf.reshape(tf.gather(sel_stacked, p), [1, 1, 1, 1])
            x_accum += (w_p * out_p)

        x = bn_layer(x_accum, training=training)
        x = tf.nn.relu(x)
        return x

    def _forward(self, x, r_list, training=False):

        # ---- Defended Layer 0: Stem ----
        x = self._defended_conv(x, self.stem_W, self.stem_b, self.stem_bn,
                                r_list[0], strides=2, layer_idx=0, training=training)

        # ---- Defended Layer 1: Stage1 Fused Conv ----
        x = self._defended_conv(x, self.fused1_W, self.fused1_b, self.fused1_bn,
                                r_list[1], strides=1, layer_idx=1, training=training)

        # ---- Non-defended tail ----
        x = self.tail(x, training=training)

        return x

    @tf.function
    def __call__(self, x, *r_selectors):
        """Inference call (no training BN)."""
        return self._forward(x, list(r_selectors), training=False)

    def cross_entropy(self, y_pred, y_true):
        y_true = tf.one_hot(y_true, depth=self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-9, 1.0)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    def accuracy(self, y_pred, y_true):
        return tf.reduce_mean(tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.cast(y_true, tf.int64)),
            tf.float32))

    def diversity_loss(self):
        """Cosine similarity diversity loss for defended layers only."""
        div = 0.0
        for i in range(self.num_defended):
            for p in range(self.num_paths):
                for q in range(p + 1, self.num_paths):
                    wp = tf.nn.l2_normalize(
                        tf.reshape(self.W_stacked[i][p], [-1]), 0)
                    wq = tf.nn.l2_normalize(
                        tf.reshape(self.W_stacked[i][q], [-1]), 0)
                    div += tf.square(tf.reduce_sum(wp * wq))
        return div

    def _mask_gradients(self, grad_var_pairs, r_selectors):
        """Mask gradients: only update the selected path for defended layers.

        Non-defended variables (BN, tail) get their gradients unmasked.
        """
        grad_by_id = {id(v): g for g, v in grad_var_pairs if g is not None}

        defended_var_ids = set()
        for i in range(self.num_defended):
            defended_var_ids.add(id(self.W_stacked[i]))
            defended_var_ids.add(id(self.b_stacked[i]))

        masked_pairs = []
        for i in range(self.num_defended):
            r = r_selectors[i]
            oh = tf.one_hot(r, self.num_paths)

            W_var = self.W_stacked[i]
            b_var = self.b_stacked[i]

            mask_W = tf.reshape(oh, [self.num_paths, 1, 1, 1, 1])
            mask_b = tf.reshape(oh, [self.num_paths, 1])

            g_W = grad_by_id.get(id(W_var))
            g_b = grad_by_id.get(id(b_var))
            if g_W is not None:
                masked_pairs.append((g_W * mask_W, W_var))
            if g_b is not None:
                masked_pairs.append((g_b * mask_b, b_var))

        # Non-defended variables: pass gradients through unmasked
        for g, v in grad_var_pairs:
            if g is not None and id(v) not in defended_var_ids:
                masked_pairs.append((g, v))

        return masked_pairs

    @property
    def all_trainable_vars(self):
        """Explicitly collect defended + BN + tail trainable variables."""
        vs = []
        # Defended stacked weights
        for i in range(self.num_defended):
            vs.append(self.W_stacked[i])
            vs.append(self.b_stacked[i])
        # Defended BN layers
        vs.extend(self.stem_bn.trainable_variables)
        vs.extend(self.fused1_bn.trainable_variables)
        # Tail model (stages 2-6, head, dense, all BN)
        vs.extend(self.tail.trainable_variables)
        return vs

    def run_optimization(self, x, y):
        
        r_selectors = tf.random.uniform(
            [self.num_defended], 0, self.num_paths, dtype=tf.int32
        )
        r_onehots = [
            tf.one_hot(r_selectors[k], self.num_paths)
            for k in range(self.num_defended)
        ]

        with tf.GradientTape() as g:
            pred = self._forward(x, r_onehots, training=True)
            task_loss = self.cross_entropy(pred, y)
            div_loss = self.diversity_loss()
            total_loss = task_loss + self.lambda_div * div_loss

        tvars = self.all_trainable_vars
        grads = g.gradient(total_loss, tvars)
        masked_pairs = self._mask_gradients(
            list(zip(grads, tvars)), r_selectors
        )
        self.optimizer.apply_gradients(masked_pairs)
        return total_loss, task_loss, div_loss

def load_cifar10():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype(np.float32)
    x_test  = x_test.astype(np.float32)
    y_train = y_train.flatten()
    y_test  = y_test.flatten()

    total = x_train.shape[0]
    val_count = int(total * 0.1)

    data = {
        "train_x":      x_train[:total - val_count],
        "train_labels": y_train[:total - val_count],
        "val_x":        x_train[total - val_count:],
        "val_labels":   y_train[total - val_count:],
        "test_x":       x_test,
        "test_labels":  y_test,
    }

    return data


def make_dataset(images, labels, batch_size, resolution, shuffle=True):
    """Create tf.data pipeline with on-the-fly resize."""
    def resize(img, lbl):
        img = tf.image.resize(img, [resolution, resolution])
        return img, lbl

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(10000)
    ds = ds.batch(batch_size).map(resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ═══════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════
def train_model(model, data, epochs=1, batch_size=32):
    print_header("Training SECURE EfficientNet-EdgeTPU-S")

    train_ds = make_dataset(data["train_x"], data["train_labels"],
                            batch_size, model.resolution, shuffle=True)
    val_ds   = make_dataset(data["val_x"], data["val_labels"],
                            batch_size, model.resolution, shuffle=False)

    num_train = data["train_x"].shape[0]
    batches_per_epoch = num_train // batch_size
    display_step = max(1, batches_per_epoch // 5)

    history = {"loss": [], "task_loss": [], "div_loss": [], "val_acc": []}
    diversity_history = {f"Layer_{k}": [] for k in range(model.num_defended)}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        epoch_loss = 0.0
        epoch_task = 0.0
        epoch_div  = 0.0
        batch_count = 0

        for batch_idx, (x_batch, y_batch) in enumerate(train_ds):
            total_loss, task_loss, div_loss = model.run_optimization(
                x_batch, y_batch
            )
            epoch_loss += float(total_loss)
            epoch_task += float(task_loss)
            epoch_div  += float(div_loss)
            batch_count += 1

            if (batch_idx + 1) % display_step == 0:
                r_dummy = [tf.one_hot(0, model.num_paths)] * model.num_defended
                pred = model._forward(x_batch, r_dummy, training=False)
                acc = float(model.accuracy(pred, y_batch))
                print(f"  [Epoch {epoch}] Batch {batch_idx+1}/{batches_per_epoch} "
                      f"loss={float(total_loss):.4f} acc={acc:.4f}")

        # ---- Validation accuracy ----
        val_correct = 0
        val_total = 0
        for x_val, y_val in val_ds:
            r_dummy = [tf.one_hot(0, model.num_paths)] * model.num_defended
            pred = model._forward(x_val, r_dummy, training=False)
            val_correct += int(tf.reduce_sum(tf.cast(
                tf.equal(tf.argmax(pred, axis=1), tf.cast(y_val, tf.int64)),
                tf.float32
            )))
            val_total += int(y_val.shape[0])
        val_acc = val_correct / max(val_total, 1)

        history["loss"].append(epoch_loss / batch_count)
        history["task_loss"].append(epoch_task / batch_count)
        history["div_loss"].append(epoch_div / batch_count)
        history["val_acc"].append(val_acc)

        # ---- Diversity metrics ----
        for k in range(model.num_defended):
            sims = []
            for p in range(model.num_paths):
                for q in range(p + 1, model.num_paths):
                    wp = tf.nn.l2_normalize(
                        tf.reshape(model.W_stacked[k][p], [-1]), 0)
                    wq = tf.nn.l2_normalize(
                        tf.reshape(model.W_stacked[k][q], [-1]), 0)
                    sims.append(float(tf.reduce_sum(wp * wq).numpy()))
            mean_sim = float(np.mean(sims)) if sims else 0.0
            diversity_history[f"Layer_{k}"].append(mean_sim)

        dt = time.time() - t0
        print(f"Epoch {epoch}/{epochs}  time={dt:.1f}s  "
              f"loss={epoch_loss/batch_count:.4f}  "
              f"task={epoch_task/batch_count:.4f}  "
              f"div={epoch_div/batch_count:.4f}  "
              f"val_acc={val_acc:.4f}  ")


    return history, diversity_history


# ═══════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════
def plot_training_metrics(history):
    epochs = range(1, len(history['loss']) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(epochs, history['loss'], 'b-', label='Total Loss')
    axes[0].plot(epochs, history['task_loss'], 'r--', label='Task Loss')
    axes[0].set_title('Loss vs Epochs'); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(epochs, history['div_loss'], 'g-', label='Diversity Loss')
    axes[1].set_title('Diversity Loss'); axes[1].legend(); axes[1].grid(True)

    axes[2].plot(epochs, history['val_acc'], 'orange', label='Val Accuracy')
    axes[2].set_title('Validation Accuracy'); axes[2].legend(); axes[2].grid(True)

    plt.tight_layout()
    # plt.savefig('efficientnet_defense_training.png')
    # print("Saved training plot: efficientnet_defense_training.png")


def plot_diversity(diversity_history):
    epochs = range(1, len(next(iter(diversity_history.values()))) + 1)
    plt.figure(figsize=(8, 5))
    for name, sims in diversity_history.items():
        plt.plot(epochs, sims, label=name)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.title('Cosine Similarity (Defended Layers)')
    plt.xlabel('Epochs'); plt.ylabel('Cosine Similarity')
    plt.legend(); plt.grid(True); plt.ylim(-1.1, 1.1)
    plt.tight_layout()
    # plt.savefig('efficientnet_defense_diversity.png')
    # print("Saved diversity plot: efficientnet_defense_diversity.png")



def convert_to_tflite(model, data, model_suffix):
    print_header("Converting to TFLite")

    output_dir = pathlib.Path("cifar10_tflite_models") / f"secure_effnet_{model_suffix}"
    output_dir.mkdir(exist_ok=True, parents=True)

    num_paths = model.num_paths
    num_defended = model.num_defended

    # Input specs: image + r selectors
    res = model.resolution
    x_spec = tf.TensorSpec([1, res, res, 3], tf.float32, name="x")
    input_specs = [x_spec]
    for i in range(num_defended):
        input_specs.append(
            tf.TensorSpec([num_paths], tf.float32, name=f"r{i+1}")
        )

    concrete_func = model.__call__.get_concrete_function(*input_specs)

    # Float model
    print("1. Float32 model...")
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_func], model
    )
    tflite_float = converter.convert()
    float_path = output_dir / f"effnet_edgetpu_defense_{model_suffix}.tflite"
    float_path.write_bytes(tflite_float)
    print(f"   Saved: {float_path}")

    # Quantized INT8 model
    print("2. INT8 quantized model...")
    source = data["train_x"]

    def representative_data_gen():
        num_samples = min(200, source.shape[0])
        for i in range(num_samples):
            img = tf.image.resize(source[i], [res, res]).numpy()
            img = img.astype(np.float32)
            inputs = [img[np.newaxis]]
            for l in range(num_defended):
                idx = int((i + l) % num_paths)
                oh = np.zeros(num_paths, dtype=np.float32)
                oh[idx] = 1.0
                inputs.append(oh)
            yield inputs

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_func], model
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_quant = converter.convert()
    quant_path = output_dir / f"effnet_edgetpu_defense_{model_suffix}_quant.tflite"
    quant_path.write_bytes(tflite_quant)
    print(f"   Saved: {quant_path}")

    return float_path, quant_path


# ═══════════════════════════════════════════════════════════════════════
# Edge TPU compilation
# ═══════════════════════════════════════════════════════════════════════
def compile_edgetpu(quant_path):
    print_header("Edge TPU Compilation")
    compiler = shutil.which("edgetpu_compiler")
    if not compiler:
        print("edgetpu_compiler not found, skipping.")
        return None
    result = subprocess.run(
        [compiler, "-s", "-d", "-a", "-o", str(quant_path.parent), str(quant_path)],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("Compilation SUCCESS!")
        print(result.stdout)
        compiled = f"{quant_path.stem}_edgetpu{quant_path.suffix}"
        return quant_path.parent / compiled
    else:
        print("Compilation FAILED.")
        print(result.stderr)
        return None


# ═══════════════════════════════════════════════════════════════════════
# TFLite inference
# ═══════════════════════════════════════════════════════════════════════
def evaluate_tflite(tflite_path, data, num_paths, num_defended, resolution,
                    num_samples=1000):
    print(f"\nEvaluating: {tflite_path}")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Find image input vs r selector inputs
    idx_x = None
    idx_rs = []
    for i, det in enumerate(input_details):
        shape = det["shape"]
        if len(shape) == 4 and shape[0] == 1:
            idx_x = i
        elif len(shape) == 1 and shape[0] == num_paths:
            idx_rs.append(i)

    idx_rs = sorted(idx_rs)[:num_defended]
    det_x = input_details[idx_x]
    scale_x, zero_x = det_x["quantization"]
    dtype_x = det_x["dtype"]

    test_images = data["test_x"]
    test_labels = data["test_labels"]
    n = min(num_samples, test_images.shape[0])
    correct = 0

    for i in range(n):
        img = tf.image.resize(test_images[i], [resolution, resolution]).numpy().astype(np.float32)
        if dtype_x == np.uint8:
            img_q = np.clip(np.round(img / scale_x + zero_x), 0, 255).astype(np.uint8)
        else:
            img_q = img
        interpreter.set_tensor(det_x["index"], img_q[np.newaxis].astype(dtype_x))

        for l, idx in enumerate(idx_rs):
            path_idx = int((i + l) % num_paths)
            oh = np.zeros(num_paths, dtype=np.float32)
            oh[path_idx] = 1.0
            det_r = input_details[idx]
            dtype_r = det_r["dtype"]
            if dtype_r == np.uint8:
                scale_r, zero_r = det_r["quantization"]
                oh = np.round(oh / scale_r + zero_r).clip(0, 255).astype(np.uint8)
            interpreter.set_tensor(det_r["index"], oh)

        interpreter.invoke()
        pred = int(interpreter.get_tensor(output_details[0]["index"])[0].argmax())
        if pred == test_labels[i]:
            correct += 1

    acc = correct / n * 100
    print(f"   Accuracy ({n} samples): {acc:.2f}%")
    return acc


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="SECURE EfficientNet-EdgeTPU-S (defense on first 2 layers)"
    )
    parser.add_argument("--num_paths", type=int, default=2)
    parser.add_argument("--lambda_div", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resolution", type=int, default=64,
                        help="Input resolution (default 64; use 32/64/96)")
    args = parser.parse_args()

    model_suffix = (f"paths_{args.num_paths}_lambda_{args.lambda_div}")

    log_file = f"training_log_effnet_edgetpu_{model_suffix}.txt"
    sys.stdout = Logger(log_file)
    sys.stderr = sys.stdout

    print_header("Configuration")
    print(f"  num_paths  = {args.num_paths}")
    print(f"  lambda_div = {args.lambda_div}")
    print(f"  epochs     = {args.epochs}")
    print(f"  batch_size = {args.batch_size}")
    print(f"  lr         = {args.lr}")
    print(f"  resolution = {args.resolution}")
    print(f"  defended   = first 2 conv layers (stem + stage1 fused)")

    # ---- Load data ----
    data = load_cifar10()

    # ---- Build model ----
    model = SECURE_EFFICIENTNET_EDGETPU(
        num_classes=10,
        num_paths=args.num_paths,
        lambda_div=args.lambda_div,
        learning_rate=args.lr,
        resolution=args.resolution,
    )

    # Trigger model build by doing one dummy forward pass
    res = args.resolution
    dummy_x = tf.zeros([1, res, res, 3])
    dummy_r = [tf.one_hot(0, args.num_paths)] * 2
    _ = model._forward(dummy_x, dummy_r, training=False)

    print_header("Model Info")
    total_params = 0
    for v in model.all_trainable_vars:
        p = int(np.prod(v.shape))
        total_params += p
        print(f"  {v.name:50s}  shape={str(v.shape):25s}  params={p}")
    print(f"\n  TOTAL TRAINABLE PARAMS: {total_params}")

    # ---- Train ----
    history, diversity_history = train_model(
        model, data, epochs=args.epochs, batch_size=args.batch_size
    )

    # plot_training_metrics(history)
    # plot_diversity(diversity_history)

    # ---- Convert & compile ----
    float_path, quant_path = convert_to_tflite(model, data, model_suffix)
    compile_edgetpu(quant_path)

    # ---- Evaluate ----
    print_header("Final Evaluation")
    evaluate_tflite(float_path, data, args.num_paths, model.num_defended,
                    args.resolution, num_samples=1000)
    evaluate_tflite(quant_path, data, args.num_paths, model.num_defended,
                    args.resolution, num_samples=1000)


if __name__ == "__main__":
    main()