# -*- coding: utf-8 -*-
"""
tpu_training_s_lw_cnn.py
Secure layer-wise training for MNIST / CIFAR10 / CIFAR100.
Supports MLP and CNN architectures with N stacked weight versions per layer.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#############################################################################
# Logging
#############################################################################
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


#############################################################################
# Dataset loading
#############################################################################
def load_dataset(dataset_name, num_param_layers, num_paths, keep_spatial=False):
    print(f"Loading {dataset_name.upper()} dataset...")

    if dataset_name == "mnist":
        data_module = tf.keras.datasets.mnist
        input_dim = 784
    elif dataset_name == "cifar10":
        data_module = tf.keras.datasets.cifar10
        input_dim = 3072
    elif dataset_name == "cifar100":
        data_module = tf.keras.datasets.cifar100
        input_dim = 3072
    else:
        raise ValueError("Unknown dataset.")

    (train_images, train_labels), (test_images, test_labels) = data_module.load_data()

    train_images = train_images.astype(np.float32) / 255.0
    test_images  = test_images.astype(np.float32)  / 255.0

    if train_images.ndim == 3:
        train_images = train_images[..., np.newaxis]
        test_images  = test_images[..., np.newaxis]

    train_labels = train_labels.flatten()
    test_labels  = test_labels.flatten()

    total_train = train_images.shape[0]
    val_count   = int(total_train * 0.1)
    train_count = total_train - val_count

    total_r = train_count + val_count + test_images.shape[0]
    r = np.random.randint(0, num_paths, size=(total_r, num_param_layers)).astype(np.int32)

    r_train = r[:train_count]
    r_val   = r[train_count : train_count + val_count]
    r_test  = r[train_count + val_count :]

    if keep_spatial:
        tr_x  = train_images[:train_count]
        val_x = train_images[train_count:]
        te_x  = test_images
    else:
        tr_x  = train_images[:train_count].reshape(train_count, input_dim)
        val_x = train_images[train_count:].reshape(val_count, input_dim)
        te_x  = test_images.reshape(test_images.shape[0], input_dim)

    data = {
        "train_x":      tr_x,
        "train_labels": train_labels[:train_count],
        "val_x":        val_x,
        "val_labels":   train_labels[train_count:],
        "test_x":       te_x,
        "test_labels":  test_labels,
        "input_dim":    input_dim,
        "input_shape":  train_images.shape[1:],
        "r_train": r_train,
        "r_val":   r_val,
        "r_test":  r_test,
        "train_images": train_images[:train_count],
    }

    print(f"Train: {tr_x.shape}  Val: {val_x.shape}  Test: {te_x.shape}")
    return data


def print_model_info(model):
    print("\n" + "=" * 40)
    print("      MODEL ARCHITECTURE SUMMARY      ")
    print("=" * 40)
    total_params = 0
    for var in model.trainable_variables:
        params = int(np.prod(var.shape))
        total_params += params
        print(f"Variable: {var.name}")
        print(f"Shape:    {var.shape}")
        print(f"Params:   {params}")
        print("-" * 40)
    print(f"TOTAL PARAMETERS: {total_params}")
    print("=" * 40 + "\n")


#############################################################################
# SECURE_LW_MLP
#############################################################################
class SECURE_LW_MLP(tf.Module):
    def __init__(self, layer_sizes, num_paths=2, lambda_div=0.3, learning_rate=0.05):
        super().__init__()
        if len(layer_sizes) < 3:
            raise ValueError(f"Need at least [input, hidden, output], got {layer_sizes}")

        self.layer_sizes    = [int(x) for x in layer_sizes]
        self.num_layers     = len(self.layer_sizes) - 1
        self.num_param_layers = self.num_layers
        self.input_dim      = self.layer_sizes[0]
        self.num_classes    = self.layer_sizes[-1]
        self.num_paths      = num_paths
        self.lambda_div     = lambda_div
        self.is_cnn         = False

        self.optimizer = tf.optimizers.SGD(learning_rate=learning_rate)

        self.W_stacked = []
        self.b_stacked = []
        for i in range(self.num_layers):
            in_dim  = self.layer_sizes[i]
            out_dim = self.layer_sizes[i + 1]
            self.W_stacked.append(tf.Variable(
                tf.random.normal([num_paths, in_dim, out_dim], stddev=0.1),
                name=f"W{i+1}_stacked"))
            self.b_stacked.append(tf.Variable(
                tf.zeros([num_paths, 1, out_dim]),
                name=f"b{i+1}_stacked"))

    def _forward(self, x, r_list):
        x = tf.reshape(x, [-1, self.input_dim])
        for i in range(self.num_layers):
            selector = tf.reshape(tf.cast(r_list[i], tf.float32), [self.num_paths, 1, 1])
            W = tf.reduce_sum(self.W_stacked[i] * selector, axis=0)
            b = tf.reduce_sum(self.b_stacked[i] * selector, axis=0)
            x = tf.matmul(x, W) + b
            if i < self.num_layers - 1:
                x = tf.nn.relu(x)
        return tf.nn.softmax(x)

    @tf.function
    def __call__(self, x, *r_selectors):
        return self._forward(x, list(r_selectors))

    def cross_entropy(self, y_pred, y_true):
        y_true = tf.one_hot(y_true, depth=self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-9, 1.0)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    def accuracy(self, y_pred, y_true):
        return tf.reduce_mean(tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.cast(y_true, tf.int64)),
            tf.float32))

    def _mask_gradients(self, grad_var_pairs, r_selectors):
        grad_by_id = {id(v): g for g, v in grad_var_pairs}
        masked_pairs = []
        for i in range(self.num_layers):
            r     = r_selectors[i]
            oh    = tf.one_hot(r, self.num_paths)
            W_var = self.W_stacked[i]
            b_var = self.b_stacked[i]
            mask_W = tf.reshape(oh, [self.num_paths, 1, 1])
            mask_b = tf.reshape(oh, [self.num_paths, 1, 1])
            masked_pairs.append((grad_by_id[id(W_var)] * mask_W, W_var))
            masked_pairs.append((grad_by_id[id(b_var)] * mask_b, b_var))
        return masked_pairs

    def run_optimization(self, x, y, r_vec):
        lambda_div  = self.lambda_div
        r_selectors = tf.random.uniform(
            [self.num_layers], 0, self.num_paths, dtype=tf.int32)
        r_onehots   = [tf.one_hot(r_selectors[k], self.num_paths)
                       for k in range(self.num_layers)]

        with tf.GradientTape() as g:
            pred      = self._forward(x, r_onehots)
            task_loss = self.cross_entropy(pred, y)
            div_loss  = 0.0
            for i in range(self.num_layers):
                for p in range(self.num_paths):
                    for q in range(p + 1, self.num_paths):
                        wp = tf.nn.l2_normalize(tf.reshape(self.W_stacked[i][p], [-1]), 0)
                        wq = tf.nn.l2_normalize(tf.reshape(self.W_stacked[i][q], [-1]), 0)
                        div_loss += tf.square(tf.reduce_sum(wp * wq))
            total_loss = task_loss + lambda_div * div_loss

        tvars = self.trainable_variables
        grads = g.gradient(total_loss, tvars)
        masked_pairs = self._mask_gradients(list(zip(grads, tvars)), r_selectors)
        self.optimizer.apply_gradients(masked_pairs)
        return total_loss


#############################################################################
# SECURE_LW_CNN 
#############################################################################
class SECURE_LW_CNN(tf.Module):
    def __init__(self, layer_defs, input_shape, num_classes,
                 num_paths=2, lambda_div=0.3, learning_rate=0.05):
        super().__init__()

        self.layer_defs  = layer_defs
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.num_paths   = num_paths
        self.lambda_div  = lambda_div
        self.is_cnn      = True

        self.optimizer = tf.optimizers.SGD(learning_rate=learning_rate)

        H, W, C = input_shape
        is_flat  = False
        flat_dim = None

        self.W_stacked        = []
        self.b_stacked        = []
        self.param_layer_types = []
        self.computation_orders = []

        for ltype, cfg in layer_defs:
            if ltype == 'conv':
                assert not is_flat
                kH = kW    = cfg['kernel_size']
                out_ch     = cfg['filters']
                strides    = cfg.get('strides', 1)
                padding    = cfg.get('padding', 'SAME')

                self.W_stacked.append(tf.Variable(
                    tf.random.normal([num_paths, kH, kW, C, out_ch], stddev=0.1),
                    name=f"K_conv_{len(self.W_stacked)+1}_stacked"
                ))
                self.b_stacked.append(tf.Variable(
                    tf.zeros([num_paths, out_ch]),
                    name=f"b_conv_{len(self.b_stacked)+1}_stacked"
                ))
                self.param_layer_types.append('conv')
                self.computation_orders.append(tf.constant(
                    np.random.permutation(num_paths), dtype=tf.int32
                ))

                if padding.upper() == 'SAME':
                    H = (H + strides - 1) // strides
                    W = (W + strides - 1) // strides
                else:
                    H = (H - kH) // strides + 1
                    W = (W - kW) // strides + 1
                C = out_ch

            elif ltype == 'pool':
                assert not is_flat
                pool_size = cfg.get('pool_size', 2)
                strides   = cfg.get('strides', pool_size)
                H = H // strides
                W = W // strides

            elif ltype == 'flatten':
                assert not is_flat
                flat_dim = H * W * C
                is_flat  = True

            elif ltype == 'dense':
                assert is_flat
                in_dim  = flat_dim
                out_dim = cfg['units']

                self.W_stacked.append(tf.Variable(
                    tf.random.normal([num_paths, in_dim, out_dim], stddev=0.1),
                    name=f"W_dense_{len(self.W_stacked)+1}_stacked"
                ))
                self.b_stacked.append(tf.Variable(
                    tf.zeros([num_paths, 1, out_dim]),
                    name=f"b_dense_{len(self.b_stacked)+1}_stacked"
                ))
                self.param_layer_types.append('dense')
                self.computation_orders.append(tf.constant(
                    np.random.permutation(num_paths), dtype=tf.int32
                ))
                flat_dim = out_dim

        self.num_param_layers = len(self.param_layer_types)

    def _forward(self, x, r_list):
        if len(r_list) != self.num_param_layers:
            raise ValueError(
                f"len(r_list)={len(r_list)} but num_param_layers={self.num_param_layers}")

        r_idx = 0
        last_param = self.num_param_layers - 1

        for ltype, cfg in self.layer_defs:
            if ltype == 'conv':
                strides = cfg.get('strides', 1)
                padding = cfg.get('padding', 'SAME').upper()

                # Use tf.split to statically extract the selectors.
                # This prevents 'StridedSlice' from breaking the compiler's static shape tracking.
                r_float = tf.cast(r_list[r_idx], tf.float32)
                sel_parts = tf.split(r_float, num_or_size_splits=self.num_paths, axis=0)
                
                # Stack sel_parts into a tensor so we can use tf.gather
                sel_stacked = tf.stack(sel_parts, axis=0)  # Shape: [num_paths, 1]

                x_accum = 0.0
                comp_order = self.computation_orders[r_idx]
                for i in range(self.num_paths):
                    p = comp_order[i]
                    K_p = self.W_stacked[r_idx][p]
                    b_p = self.b_stacked[r_idx][p]

                    out_p = tf.nn.conv2d(
                        x, K_p,
                        strides=[1, strides, strides, 1],
                        padding=padding
                    ) + b_p

                    # Use tf.gather instead of sel_parts[p]
                    w_p = tf.reshape(tf.gather(sel_stacked, p), [1, 1, 1, 1])
                    x_accum += (w_p * out_p)

                x = tf.nn.relu(x_accum)
                r_idx += 1

            elif ltype == 'pool':
                pool_size = cfg.get('pool_size', 2)
                strides   = cfg.get('strides', pool_size)
                x = tf.nn.max_pool2d(x,
                                     ksize=[1, pool_size, pool_size, 1],
                                     strides=[1, strides, strides, 1],
                                     padding='VALID')

            elif ltype == 'flatten':
                batch = tf.shape(x)[0]
                x = tf.reshape(x, [batch, -1])

            elif ltype == 'dense':
                r_float = tf.cast(r_list[r_idx], tf.float32)
                sel_parts = tf.split(r_float, num_or_size_splits=self.num_paths, axis=0)
                
                # Stack sel_parts into a tensor so we can use tf.gather
                sel_stacked = tf.stack(sel_parts, axis=0)  # Shape: [num_paths, 1]
                
                x_accum = 0.0
                comp_order = self.computation_orders[r_idx]
                for i in range(self.num_paths):
                    p = comp_order[i]
                    W_p = self.W_stacked[r_idx][p]
                    b_p = self.b_stacked[r_idx][p]
                    
                    out_p = tf.matmul(x, W_p) + b_p
                    
                    # Use tf.gather instead of sel_parts[p]
                    w_p = tf.reshape(tf.gather(sel_stacked, p), [1, 1])
                    x_accum += (w_p * out_p)

                x = x_accum
                if r_idx < last_param:
                    x = tf.nn.relu(x)
                r_idx += 1

        return tf.nn.softmax(x)
    @tf.function
    def __call__(self, x, *r_selectors):
        return self._forward(x, list(r_selectors))

    def cross_entropy(self, y_pred, y_true):
        y_true = tf.one_hot(y_true, depth=self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-9, 1.0)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    def accuracy(self, y_pred, y_true):
        return tf.reduce_mean(tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.cast(y_true, tf.int64)),
            tf.float32))

    def _mask_gradients(self, grad_var_pairs, r_selectors):
        grad_by_id = {id(v): g for g, v in grad_var_pairs}

        masked_pairs = []
        for i, ltype in enumerate(self.param_layer_types):
            r     = r_selectors[i]
            oh    = tf.one_hot(r, self.num_paths)
            W_var = self.W_stacked[i]
            b_var = self.b_stacked[i]
            g_W   = grad_by_id[id(W_var)]
            g_b   = grad_by_id[id(b_var)]

            if ltype == 'conv':
                mask_W = tf.reshape(oh, [self.num_paths, 1, 1, 1, 1])
                mask_b = tf.reshape(oh, [self.num_paths, 1])
            else:
                mask_W = tf.reshape(oh, [self.num_paths, 1, 1])
                mask_b = tf.reshape(oh, [self.num_paths, 1, 1])

            masked_pairs.append((g_W * mask_W, W_var))
            masked_pairs.append((g_b * mask_b, b_var))

        return masked_pairs

    def run_optimization(self, x, y, r_vec):
        lambda_div  = self.lambda_div
        r_selectors = tf.random.uniform(
            [self.num_param_layers], 0, self.num_paths, dtype=tf.int32)
        r_onehots   = [tf.one_hot(r_selectors[k], self.num_paths)
                       for k in range(self.num_param_layers)]

        with tf.GradientTape() as g:
            pred      = self._forward(x, r_onehots)
            task_loss = self.cross_entropy(pred, y)

            div_loss = 0.0
            for i in range(self.num_param_layers):
                for p in range(self.num_paths):
                    for q in range(p + 1, self.num_paths):
                        wp = tf.nn.l2_normalize(tf.reshape(self.W_stacked[i][p], [-1]), 0)
                        wq = tf.nn.l2_normalize(tf.reshape(self.W_stacked[i][q], [-1]), 0)
                        div_loss += tf.square(tf.reduce_sum(wp * wq))

            total_loss = task_loss + lambda_div * div_loss

        tvars = self.trainable_variables
        grads = g.gradient(total_loss, tvars)
        masked_pairs = self._mask_gradients(list(zip(grads, tvars)), r_selectors)
        self.optimizer.apply_gradients(masked_pairs)
        return total_loss
#############################################################################
# Helpers & training loop (Unchanged)
#############################################################################
def plot_training_metrics(history):
    epochs = range(1, len(history['loss']) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['loss'], 'b-', label='Training Loss')
    plt.title('Task Loss vs. Epochs')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], 'orange', label='Validation Accuracy')
    plt.title('Accuracy vs. Epochs')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig('training_metrics.png'); plt.show()


def plot_layer_diversity(diversity_history):
    epochs = range(1, len(next(iter(diversity_history.values()))) + 1)
    plt.figure(figsize=(10, 6))
    for layer_name, sims in diversity_history.items():
        plt.plot(epochs, sims, label=f'{layer_name}')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='Target')
    plt.title('Mean Pairwise Weight Similarity per Layer')
    plt.xlabel('Epochs'); plt.ylabel('Cosine Similarity')
    plt.legend(); plt.grid(True); plt.ylim(-1.1, 1.1)
    plt.tight_layout(); plt.savefig('diversity_metrics.png'); plt.show()


def evaluate_dataset(model, images, labels, r_array, name=""):
    total_loss = 0.0
    total_acc  = 0.0
    n = images.shape[0]
    num_param_layers = model.num_param_layers

    for i in range(n):
        x     = images[i:i+1]
        y     = labels[i]
        r_vec = r_array[i]
        r_list = [tf.one_hot(int(r_vec[k]), model.num_paths)
                  for k in range(num_param_layers)]

        y_pred = model._forward(x, r_list)
        total_loss += float(model.cross_entropy(y_pred, y))
        total_acc  += float(model.accuracy(y_pred, y))

    print(f"{name} loss: {total_loss/n:.6f}, accuracy: {total_acc/n:.6f}")
    return total_loss / n, total_acc / n


def train_model(model, data, num_param_layers):
    

    train_x = data["train_x"]
    train_y = data["train_labels"]
    r_train = data["r_train"]
    val_x   = data["val_x"]
    val_y   = data["val_labels"]
    r_val   = data["r_val"]
    test_x  = data["test_x"]
    test_y  = data["test_labels"]
    r_test  = data["r_test"]

    num_train = train_x.shape[0]
    print(f"Training samples:   {num_train}")
    print(f"Validation samples: {val_x.shape[0]}")
    print(f"Num param layers:   {num_param_layers}")
    print(f"Num paths:          {model.num_paths}")

    epochs            = 50
    batch_size        = 64
    batches_per_epoch = num_train // batch_size
    display_step      = max(1, batches_per_epoch // 5)

    history          = {'loss': [], 'val_acc': []}
    diversity_history = {f"Layer_{k}": [] for k in range(num_param_layers)}

    for e in range(1, epochs + 1):
        start_t = time.time()
        indices   = np.random.permutation(num_train)
        x_shuf   = train_x[indices]
        y_shuf   = train_y[indices]
        epoch_loss = 0.0

        for i in range(0, num_train, batch_size):
            x_batch = x_shuf[i : i + batch_size]
            y_batch = y_shuf[i : i + batch_size]
            step_loss = model.run_optimization(x_batch, y_batch, r_vec=None)
            if isinstance(step_loss, tuple):
                step_loss = step_loss[0]
            epoch_loss += float(step_loss)

            batch_idx = i // batch_size
            if (batch_idx + 1) % display_step == 0:
                dummy_r = [tf.one_hot(0, model.num_paths)] * num_param_layers
                y_pred  = model._forward(x_batch, dummy_r)
                # print(f"[Epoch {e}] Batch {batch_idx+1}/{batches_per_epoch} "
                #       f"loss: {float(model.cross_entropy(y_pred, y_batch)):.4f} "
                #       f"acc: {float(model.accuracy(y_pred, y_batch)):.4f}")

        history['loss'].append(epoch_loss / num_train)

        dummy_r = [tf.one_hot(0, model.num_paths)] * num_param_layers
        val_pred = model._forward(val_x, dummy_r)
        history['val_acc'].append(float(model.accuracy(val_pred, val_y)))

        
        for k in range(num_param_layers):
            sims = []
            for p in range(model.num_paths):
                for q in range(p + 1, model.num_paths):
                    wp = tf.nn.l2_normalize(tf.reshape(model.W_stacked[k][p], [-1]), 0)
                    wq = tf.nn.l2_normalize(tf.reshape(model.W_stacked[k][q], [-1]), 0)
                    sims.append(float(tf.reduce_sum(wp * wq).numpy()))
            mean_sim = float(np.mean(sims)) if sims else 0.0
            diversity_history[f"Layer_{k}"].append(mean_sim)


        

    print("\nFinal Metrics:")
    evaluate_dataset(model, train_x, train_y, r_train, "Final Train")
    evaluate_dataset(model, val_x,   val_y,   r_val,   "Final Val")
    evaluate_dataset(model, test_x,  test_y,  r_test,  "Final Test")
    return history, diversity_history


def convert_and_save_models(model, data, dataset_name, model_suffix, num_param_layers):
    

    root_dir   = pathlib.Path(f"{dataset_name}_tflite_models/")
    output_dir = root_dir / f"secure_lw_{model_suffix}"
    output_dir.mkdir(exist_ok=True, parents=True)

    num_paths   = model.num_paths
    input_shape = data["input_shape"]

    if model.is_cnn:
        H, W, C = input_shape
        x_spec = tf.TensorSpec([1, H, W, C], tf.float32, name="x")
    else:
        x_spec = tf.TensorSpec([1, data["input_dim"]], tf.float32, name="x")

    input_specs = [x_spec]
    for i in range(num_param_layers):
        input_specs.append(tf.TensorSpec([num_paths], tf.float32, name=f"r{i+1}"))

    concrete_func = model.__call__.get_concrete_function(*input_specs)

    
    converter    = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], model)
    tflite_float = converter.convert()
    float_path   = output_dir / f"{dataset_name}_secure_lw_model_{model_suffix}.tflite"
    float_path.write_bytes(tflite_float)
    print(f"Saved: {float_path}")

    

    def representative_data_gen():
        source     = data["train_images"]
        num_samples = min(200, source.shape[0])
        for i in range(num_samples):
            img = source[i].astype(np.float32)
            if model.is_cnn:
                x = img[np.newaxis]
            else:
                x = img.reshape(1, data["input_dim"])
            feed = {"x": x}
            for l in range(num_param_layers):
                idx = int((i + l) % num_paths)
                oh  = np.zeros(num_paths, dtype=np.float32)
                oh[idx] = 1.0
                feed[f"r{l+1}"] = oh
            yield feed

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], model)
    converter.optimizations            = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset   = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type     = tf.uint8
    converter.inference_output_type    = tf.uint8

    tflite_quant = converter.convert()
    quant_path = output_dir / f"{dataset_name}_secure_lw_model_quant_{model_suffix}.tflite"
    quant_path.write_bytes(tflite_quant)
    print(f"Saved: {quant_path}")
    return float_path, quant_path


def invoke_edge_compiler(quant_model_path):
    print_header("Edge TPU Compilation")
    compiler_command = shutil.which("edgetpu_compiler")
    if not compiler_command:
        print("WARNING: 'edgetpu_compiler' not found; skipping.")
        return None
    cmd = [compiler_command, "-s", "-d", "-a", "-o",
           str(quant_model_path.parent), str(quant_model_path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("Compilation SUCCESS!")
            print(result.stdout)
            compiled = f"{quant_model_path.stem}_edgetpu{quant_model_path.suffix}"
            return quant_model_path.parent / compiled
        else:
            print("Compilation FAILED.")
            print(result.stderr)
            return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def run_tflite_inference(tflite_path, images, num_param_layers, num_paths, is_cnn=False):
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    idx_x  = None
    idx_rs = []

    for i, det in enumerate(input_details):
        shape = det["shape"]
        if is_cnn:
            if len(shape) == 4 and shape[0] == 1:
                idx_x = i
            elif len(shape) == 1 and shape[0] == num_paths:
                idx_rs.append(i)
        else:
            if len(shape) == 2 and shape[0] == 1:
                idx_x = i
            elif len(shape) == 1 and shape[0] == num_paths:
                idx_rs.append(i)

    idx_rs = sorted(idx_rs)[:num_param_layers]
    det_x  = input_details[idx_x]
    scale_x, zero_x = det_x["quantization"]
    dtype_x = det_x["dtype"]

    num_samples = images.shape[0]
    preds       = np.zeros(num_samples, dtype=np.int32)

    for i in range(num_samples):
        img = images[i].astype(np.float32)
        if dtype_x == np.uint8:
            img_q = np.clip(img / scale_x + zero_x, 0, 255)
        else:
            img_q = img

        x_tensor = img_q[np.newaxis].astype(dtype_x)
        interpreter.set_tensor(det_x["index"], x_tensor)

        for l, idx in enumerate(idx_rs):
            path_idx = int((i + l) % num_paths)
            oh = np.zeros(num_paths, dtype=np.float32)
            oh[path_idx] = 1.0

            det_r  = input_details[idx]
            dtype_r = det_r["dtype"]
            if dtype_r == np.uint8:
                scale_r, zero_r = det_r["quantization"]
                oh = np.round(oh / scale_r + zero_r).clip(0, 255).astype(np.uint8)
            interpreter.set_tensor(det_r["index"], oh)

        interpreter.invoke()
        out     = interpreter.get_tensor(output_details[0]["index"])[0]
        preds[i] = int(out.argmax())

    return preds


def run_final_tests(float_path, quant_path, data, num_param_layers, num_paths, is_cnn=False):
    print_header("Final Inference Tests")
    test_images = data["test_x"]
    test_labels = data["test_labels"]

    img_idx = 1
    for name, path in [("Float32", float_path), ("Int8_Quantized", quant_path)]:
        preds = run_tflite_inference(path, test_images[img_idx:img_idx+1],
                                     num_param_layers, num_paths, is_cnn)
        print(f"  {name}: true={test_labels[img_idx]}, pred={preds[0]}")

    for name, path in [("Float32", float_path), ("Int8_Quantized", quant_path)]:
        preds = run_tflite_inference(path, test_images, num_param_layers, num_paths, is_cnn)
        acc   = np.sum(preds == test_labels) * 100.0 / len(test_labels)
        print(f"-> {name} Accuracy: {acc:.4f}%")


def get_cnn_layer_defs(dataset_name, num_classes):
    if dataset_name == "mnist":
        return [
            ('conv',    {'filters': 32, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('conv',    {'filters': 64, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('flatten', {}),
            ('dense',   {'units': 128}),
            ('dense',   {'units': num_classes}),
        ]
    else:
        return [
            ('conv',    {'filters': 32, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('conv',    {'filters': 32, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('conv',    {'filters': 64, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('conv',    {'filters': 64, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('flatten', {}),
            ('dense',   {'units': 256}),
            ('dense',   {'units': num_classes}),
        ]


def main():
    parser = argparse.ArgumentParser(description="Secure layer-wise MLP/CNN training")
    parser.add_argument("--arch",     type=str, default="mlp", choices=["mlp", "cnn"])
    parser.add_argument("--model",    type=int, default=2, choices=[2, 3, 4, 5, 6, 7])
    parser.add_argument("--dataset",  type=str, default="mnist", choices=["mnist", "cifar10", "cifar100"])
    parser.add_argument("--num_paths", type=int, default=2)
    parser.add_argument("--lambda_div", type=float, default=0.3)
    args = parser.parse_args()

    num_paths  = args.num_paths
    lambda_div = args.lambda_div
    dataset    = args.dataset
    num_classes = 100 if dataset == "cifar100" else 10

    if args.arch == "mlp":
        hidden_map = {2: [100], 3: [100,100], 4: [100,100,100],
                      5: [300], 6: [500,500], 7: [500,500,500]}
        hidden_layers = hidden_map[args.model]
        num_param_layers = len(hidden_layers) + 1
        data = load_dataset(dataset, num_param_layers, num_paths, keep_spatial=False)
        layer_sizes = [data["input_dim"]] + hidden_layers + [num_classes]
        arch_str    = "mlp_" + "_".join(map(str, layer_sizes))
        model = SECURE_LW_MLP(layer_sizes, num_paths=num_paths, lambda_div=lambda_div)
    else:
        layer_defs       = get_cnn_layer_defs(dataset, num_classes)
        num_param_layers = sum(1 for lt, _ in layer_defs if lt in ('conv', 'dense'))
        data = load_dataset(dataset, num_param_layers, num_paths, keep_spatial=True)
        input_shape = data["input_shape"]
        arch_str    = f"cnn_{dataset}_{input_shape[0]}x{input_shape[1]}x{input_shape[2]}"
        model = SECURE_LW_CNN(layer_defs, input_shape, num_classes, num_paths=num_paths, lambda_div=lambda_div)

    log_filename = (f"training_log_{dataset}_{arch_str}_paths_{num_paths}_lambda_{lambda_div}_lw.txt")
    sys.stdout = Logger(log_filename)
    sys.stderr = sys.stdout

    history, diversity_history = train_model(model, data, num_param_layers)
    # plot_training_metrics(history)
    # plot_layer_diversity(diversity_history)

    model_suffix     = f"{arch_str}_paths_{num_paths}_lambda_{lambda_div}"
    saved_model_root = pathlib.Path(f"{dataset}_tf_models/")
    saved_model_root.mkdir(exist_ok=True, parents=True)
    tf.saved_model.save(model, str(saved_model_root / f"tf_model_lw_{model_suffix}"))

    float_path, quant_path = convert_and_save_models(model, data, dataset, model_suffix, num_param_layers)
    invoke_edge_compiler(quant_path)
    run_final_tests(float_path, quant_path, data, num_param_layers, num_paths, is_cnn=model.is_cnn)


if __name__ == "__main__":
    main()