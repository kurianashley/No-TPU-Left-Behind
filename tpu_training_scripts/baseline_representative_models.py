# -*- coding: utf-8 -*-
"""
Summary:
  Baseline (non-secure) training for MNIST / CIFAR10 / CIFAR100.
  Supports MLP and CNN architectures.

Architectures:
  --arch mlp : fully-connected layers only (--model selects size)
  --arch cnn : conv + pool + dense 

Usage:
  python baseline_representative_models.py --arch mlp --model 2 --dataset mnist
  python baseline_representative_models.py --arch cnn          --dataset mnist
  python baseline_representative_models.py --arch cnn          --dataset cifar10
#############################################################################
"""

import logging
import time
import sys
import pathlib
import shutil
import subprocess
import argparse
import os

import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# GPU setup 
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Found {len(gpus)} GPU(s). Training will use GPU.")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
else:
    print("No GPU found. Training will use CPU.")


#############################################################################
# Logging 
#############################################################################
class Logger(object):
    def __init__(self, filename='training_log.txt'):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def print_header(text):
    print('\n' + '-' * 75)
    print(text)
    print('-' * 75 + '\n')

def load_dataset(dataset_name, keep_spatial=False):
    print(f"Loading {dataset_name.upper()} dataset...")

    if dataset_name == 'mnist':
        data_module = tf.keras.datasets.mnist
        input_dim = 784
    elif dataset_name == 'cifar10':
        data_module = tf.keras.datasets.cifar10
        input_dim = 3072
    elif dataset_name == 'cifar100':
        data_module = tf.keras.datasets.cifar100
        input_dim = 3072
    else:
        raise ValueError("Unknown dataset. Choose from ['mnist', 'cifar10', 'cifar100']")

    (train_images, train_labels), (test_images, test_labels) = data_module.load_data()

    train_images = train_images.astype(np.float32) / 255.0
    test_images  = test_images.astype(np.float32)  / 255.0

    if train_images.ndim == 3:
        train_images = train_images[..., np.newaxis]
        test_images  = test_images[..., np.newaxis]

    train_labels = train_labels.flatten()
    test_labels  = test_labels.flatten()

    
    train_flat = train_images.reshape(train_images.shape[0], input_dim)
    test_flat  = test_images.reshape(test_images.shape[0],  input_dim)

    if keep_spatial:
        
        train_x = train_images
        test_x  = test_images
    else:
        
        train_x = train_flat
        test_x  = test_flat

    print(f"Train: {train_x.shape} | Test: {test_x.shape} | Input dim: {input_dim}")

    return {
        # Unified keys used by all downstream functions
        'train_x':      train_x,
        'train_labels': train_labels,
        'test_x':       test_x,
        'test_labels':  test_labels,
        # Flat versions always available (used by quantization representative data)
        'train_flat':   train_flat,
        'test_flat':    test_flat,
        'input_dim':    input_dim,
        'input_shape':  train_images.shape[1:],  # (H, W, C) e.g. (28,28,1) or (32,32,3)
        # Raw spatial images kept for any plotting/visualisation
        'train_images': train_images,
        'test_images':  test_images,
    }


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

class CONFIG_MLP(tf.Module):
    """
    Baseline dense-only MLP. Unchanged from original baseline.
    layer_sizes: e.g. [784, 100, 10]
    """
    def __init__(self, layer_sizes):
        super(CONFIG_MLP, self).__init__()
        self.layer_list = []
        self.num_classes = layer_sizes[-1]
        self.optimizer = tf.optimizers.SGD(learning_rate=0.005)
        self.is_cnn = False

        for i in range(len(layer_sizes) - 1):
            w = tf.Variable(tf.random.normal([layer_sizes[i], layer_sizes[i+1]], stddev=0.1),
                            name=f"W{i}")
            b = tf.Variable(tf.zeros([1, layer_sizes[i+1]]), name=f"b{i}")
            self.layer_list.append((w, b))

    def forward_pass(self, x):
        # x: [batch, input_dim] — already flat
        for i, (w, b) in enumerate(self.layer_list[:-1]):
            x = tf.matmul(x, w) + b
            x = tf.nn.relu(x)
        final_w, final_b = self.layer_list[-1]
        logits = tf.matmul(x, final_w) + final_b
        return tf.nn.softmax(logits)

    def predict(self, x):
        return self.forward_pass(x)

    @tf.function
    @tf.autograph.experimental.do_not_convert
    def __call__(self, x):
        return self.forward_pass(x)

    def cross_entropy(self, y_pred, y_true):
        y_true = tf.one_hot(y_true, depth=self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-9, 1.)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    def accuracy(self, y_pred, y_true):
        return tf.reduce_mean(tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.cast(y_true, tf.int64)),
            tf.float32))

    def run_optimization(self, x, y):
        with tf.GradientTape() as g:
            pred = self.predict(x)
            loss = self.cross_entropy(pred, y)
        grads = g.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))


class CONFIG_CNN(tf.Module):
    """
    Baseline CNN. No weight stacking. __call__ takes only x.
    """
    def __init__(self, layer_defs, input_shape, num_classes, learning_rate=0.005):
        super(CONFIG_CNN, self).__init__()

        self.layer_defs  = layer_defs
        self.input_shape = input_shape   # (H, W, C)
        self.num_classes = num_classes
        self.is_cnn      = True
        self.optimizer   = tf.optimizers.SGD(learning_rate=learning_rate)

        # Walk layer_defs to infer shapes and allocate plain (non-stacked) variables
        H, W, C  = input_shape
        is_flat  = False
        flat_dim = None


        self._param_layers = []

        for ltype, cfg in layer_defs:

            if ltype == 'conv':
                kH = kW  = cfg['kernel_size']
                out_ch   = cfg['filters']
                strides  = cfg.get('strides', 1)
                padding  = cfg.get('padding', 'SAME')

                # Single kernel — shape [kH, kW, in_ch, out_ch]
                # Compare to secure: K_stacked [num_paths, kH, kW, in_ch, out_ch]
                K = tf.Variable(
                    tf.random.normal([kH, kW, C, out_ch], stddev=0.1),
                    name=f"K_conv_{len(self._param_layers)+1}"
                )
                b = tf.Variable(
                    tf.zeros([out_ch]),
                    name=f"b_conv_{len(self._param_layers)+1}"
                )
                self._param_layers.append(('conv', K, b, cfg))

                
                if padding.upper() == 'SAME':
                    H = (H + strides - 1) // strides
                    W = (W + strides - 1) // strides
                else:
                    H = (H - kH) // strides + 1
                    W = (W - kW) // strides + 1
                C = out_ch

            elif ltype == 'pool':
                
                pool_size = cfg.get('pool_size', 2)
                strides   = cfg.get('strides', pool_size)
                H = H // strides
                W = W // strides

            elif ltype == 'flatten':
                flat_dim = H * W * C
                is_flat  = True

            elif ltype == 'dense':
                assert is_flat, "Dense layer requires a Flatten layer first"
                in_dim  = flat_dim
                out_dim = cfg['units']


                W = tf.Variable(
                    tf.random.normal([in_dim, out_dim], stddev=0.1),
                    name=f"W_dense_{len(self._param_layers)+1}"
                )
                b = tf.Variable(
                    tf.zeros([1, out_dim]),
                    name=f"b_dense_{len(self._param_layers)+1}"
                )
                self._param_layers.append(('dense', W, b, cfg))
                flat_dim = out_dim

        self.num_param_layers = sum(
            1 for lt, _ in layer_defs if lt in ('conv', 'dense'))

    def forward_pass(self, x):

        num_param = len(self._param_layers)
        param_idx = 0   # index into self._param_layers

        for ltype, cfg in self.layer_defs:

            if ltype == 'conv':
                _, K, b, cfg = self._param_layers[param_idx]
                strides = cfg.get('strides', 1)
                padding = cfg.get('padding', 'SAME').upper()
                # Direct conv2d with single kernel — no selector needed
                x = tf.nn.conv2d(x, K,
                                 strides=[1, strides, strides, 1],
                                 padding=padding) + b
                x = tf.nn.relu(x)
                param_idx += 1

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
                _, W, b, _ = self._param_layers[param_idx]
                x = tf.matmul(x, W) + b
                # ReLU on all dense layers except the final output layer
                if param_idx < num_param - 1:
                    x = tf.nn.relu(x)
                param_idx += 1

        return tf.nn.softmax(x)

    def predict(self, x):
        return self.forward_pass(x)

    @tf.function
    @tf.autograph.experimental.do_not_convert
    def __call__(self, x):

        return self.forward_pass(x)

    def cross_entropy(self, y_pred, y_true):
        y_true = tf.one_hot(y_true, depth=self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-9, 1.)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    def accuracy(self, y_pred, y_true):
        return tf.reduce_mean(tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.cast(y_true, tf.int64)),
            tf.float32))

    def run_optimization(self, x, y):

        with tf.GradientTape() as g:
            pred = self.predict(x)
            loss = self.cross_entropy(pred, y)
        grads = g.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))



@tf.autograph.experimental.do_not_convert
def evaluate_split(model, images, labels, start, end, name=""):
    # Process in smaller chunks to avoid GPU memory overflow
    chunk_size = 512 
    all_preds = []
    
    for i in range(start, end, chunk_size):
        stop = min(i + chunk_size, end)
        all_preds.append(model.predict(images[i:stop]))
    
    preds = tf.concat(all_preds, axis=0)
    
    loss  = model.cross_entropy(preds, labels[start:end])
    acc   = model.accuracy(preds, labels[start:end])
    loss_f = float(loss.numpy()) if hasattr(loss, 'numpy') else float(loss)
    acc_f  = float(acc.numpy())  if hasattr(acc,  'numpy') else float(acc)
    print(f"{name} loss: {loss_f:.6f}, accuracy: {acc_f:.6f}")
    return loss_f, acc_f


def train_model(model, data):

    train_x      = data['train_x']       # [N, input_dim] or [N, H, W, C]
    train_labels = data['train_labels']

    total_count = len(train_x)
    val_count   = int(total_count * 0.1)
    train_count = total_count - val_count

    print(f"Total:      {total_count}")
    print(f"Training:   0 to {train_count}")
    print(f"Validation: {train_count} to {total_count}")

    batch_size      = 64
    training_steps  = 100000
    display_step    = training_steps // 10

    train_ds = tf.data.Dataset.from_tensor_slices((
        train_x[:train_count],
        train_labels[:train_count]
    ))
    train_ds = train_ds.repeat().shuffle(5000).batch(batch_size).prefetch(1)

    start_time = time.time()

    for step, (batch_x, batch_y) in enumerate(train_ds.take(training_steps)):
        model.run_optimization(batch_x, batch_y)

        if step % display_step == 0:
            print(f"[Baseline] Step {step}")
            evaluate_split(model, batch_x, batch_y, 0, len(batch_x), "Batch")
            evaluate_split(model, train_x, train_labels, train_count, total_count, "Val")

    
    print("\nFinal Metrics:")
    evaluate_split(model, train_x, train_labels, 0, train_count, "Final Train")
    evaluate_split(model, train_x, train_labels, train_count, total_count, "Final Val")
    evaluate_split(model, data['test_x'], data['test_labels'],
                   0, len(data['test_x']), "Final Test")


def convert_and_save_models(model, data, dataset_name, model_suffix):
    

    root_dir   = pathlib.Path(f"{dataset_name}_tflite_models/")
    output_dir = root_dir / f"bl_{model_suffix}"
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Output Directory: {output_dir}")

    
    if model.is_cnn:
        H, W, C  = data['input_shape']
        input_spec = tf.TensorSpec([1, H, W, C], tf.float32, name='x')
    else:
        input_spec = tf.TensorSpec([1, data['input_dim']], tf.float32, name='x')

    concrete_func = model.__call__.get_concrete_function(input_spec)

    
    
    converter    = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], model)
    tflite_float = converter.convert()
    float_path   = output_dir / f"{dataset_name}_baseline_{model_suffix}.tflite"
    float_path.write_bytes(tflite_float)
    print(f"Saved: {float_path}")

    interp_f = tf.lite.Interpreter(model_content=tflite_float)
    interp_f.allocate_tensors()
    
    for det in interp_f.get_input_details():
        print(f"  {det['name']}  shape={det['shape']}  dtype={det['dtype']}")

    # ── Int8 Quantized TFLite ─────────────────────────────────────────────
    

    def representative_data_gen():
       
        
        if model.is_cnn:
            source = data['train_images']   # [N, H, W, C]
            num_samples = min(200, source.shape[0])
            for i in range(num_samples):
                yield [source[i:i+1]]       # [1, H, W, C]
        else:
            source = data['train_flat']     # [N, input_dim]
            for img in tf.data.Dataset.from_tensor_slices(source).batch(1).take(200):
                yield [img]

    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], model)
    converter.optimizations            = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset   = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type     = tf.uint8
    converter.inference_output_type    = tf.uint8
    tflite_quant = converter.convert()

    quant_path = output_dir / f"{dataset_name}_baseline_{model_suffix}.tflite"
    quant_path.write_bytes(tflite_quant)
    print(f"Saved: {quant_path}")

    interp_q = tf.lite.Interpreter(model_content=tflite_quant)
    interp_q.allocate_tensors()
    
    for det in interp_q.get_input_details():
        print(f"  {det}")

    return float_path, quant_path


def invoke_edge_compiler(quant_model_path):
    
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


def run_tflite_inference(tflite_path, images, is_cnn=False):
    """
    images: [N, input_dim] for MLP  or  [N, H, W, C] for CNN
    """
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    predictions = np.zeros(len(images), dtype=int)

    for i, image in enumerate(images):
        img = image.astype(np.float32)

        if input_details['dtype'] == np.uint8:
            scale, zero_point = input_details["quantization"]
            img = img / scale + zero_point


        input_tensor = img[np.newaxis].astype(input_details["dtype"])
        interpreter.set_tensor(input_details["index"], input_tensor)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])[0]
        predictions[i] = output.argmax()

    return predictions


def run_final_tests(float_path, quant_path, data, is_cnn=False):
    print_header("Step 7: Final Inference Tests")

    test_x      = data['test_x']        # [N, input_dim] or [N, H, W, C]
    test_labels = data['test_labels']

    img_idx = 1
    print(f"Single-image prediction for test index {img_idx}:")
    for name, path in [("Float32", float_path), ("Int8_Quantized", quant_path)]:
        preds = run_tflite_inference(path, test_x[img_idx:img_idx+1], is_cnn)
        print(f"  {name}: true={test_labels[img_idx]}, pred={preds[0]}")

    print("\nRunning Full Accuracy Check...")
    for name, path in [("Float32", float_path), ("Int8_Quantized", quant_path)]:
        preds = run_tflite_inference(path, test_x, is_cnn)
        acc   = np.sum(preds == test_labels) * 100.0 / len(test_labels)
        print(f"-> {name} (Baseline) Accuracy: {acc:.4f}%")

def get_cnn_layer_defs(dataset_name, num_classes):

    if dataset_name == 'mnist':
        return [
            ('conv',    {'filters': 32, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('conv',    {'filters': 64, 'kernel_size': 3, 'strides': 1, 'padding': 'SAME'}),
            ('pool',    {'pool_size': 2, 'strides': 2}),
            ('flatten', {}),
            ('dense',   {'units': 128}),
            ('dense',   {'units': num_classes}),
        ]
    else:   # cifar10, cifar100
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
    parser = argparse.ArgumentParser(description='Baseline MLP/CNN Training')
    parser.add_argument('--arch', type=str, default='mlp',
                        choices=['mlp', 'cnn'],
                        help='Architecture: mlp (dense only) or cnn (conv+pool+dense)')
    parser.add_argument('--model', type=int, default=2,
                        choices=[1, 2, 3],
                        help='MLP size: 1=Linear, 2=OneHidden, 3=TwoHidden (ignored for cnn)')
    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'cifar10', 'cifar100'])
    args = parser.parse_args()

    dataset     = args.dataset
    num_classes = 100 if dataset == 'cifar100' else 10

    if args.arch == 'mlp':
        
        
        data = load_dataset(dataset, keep_spatial=False)

        hidden_map = {1: [], 2: [100], 3: [100, 100]}
        hidden     = hidden_map[args.model]
        layer_sizes = [data['input_dim']] + hidden + [num_classes]
        arch_str    = 'mlp_' + '_'.join(map(str, layer_sizes))

        
        print(f"Architecture: {arch_str}")

        model = CONFIG_MLP(layer_sizes)

    else:   # cnn
        
        
        data = load_dataset(dataset, keep_spatial=True)

        layer_defs  = get_cnn_layer_defs(dataset, num_classes)
        input_shape = data['input_shape']    # (H, W, C)
        H, W, C     = input_shape
        arch_str    = f"cnn_{dataset}_{H}x{W}x{C}"

        for ltype, cfg in layer_defs:
            print(f"  {ltype:8s}  {cfg}")

        model = CONFIG_CNN(layer_defs, input_shape, num_classes, learning_rate=0.005)

    # ── Log file ──────────────────────────────────────────────────────────
    log_filename = f"training_log_{dataset}_{arch_str}_baseline.txt"
    sys.stdout = Logger(log_filename)
    sys.stderr = sys.stdout
    print(f"Logging to: {log_filename}")

    #print_model_info(model)

    # ── Train ─────────────────────────────────────────────────────────────
    train_model(model, data)

    # ── Save raw TF model ─────────────────────────────────────────────────
    saved_model_root = pathlib.Path(f"{dataset}_tf_models/")
    saved_model_root.mkdir(exist_ok=True, parents=True)
    model_save_path  = saved_model_root / f"baseline_{arch_str}"
    tf.saved_model.save(model, str(model_save_path))
    print(f"Saved raw model to: {model_save_path}")

    # ── Convert to TFLite ─────────────────────────────────────────────────
    float_path, quant_path = convert_and_save_models(
        model, data, dataset, arch_str)

    # ── Edge TPU compilation ──────────────────────────────────────────────
    invoke_edge_compiler(quant_path)

    # ── Final tests ───────────────────────────────────────────────────────
    run_final_tests(float_path, quant_path, data, is_cnn=model.is_cnn)

    print_header("Script Complete")


if __name__ == "__main__":
    main()