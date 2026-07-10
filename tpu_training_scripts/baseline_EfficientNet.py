import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import pathlib
import shutil
import subprocess


# =============================================================================
# EfficientNet-EdgeTPU-S Architecture
# =============================================================================

BLOCK_CONFIGS = [
    # (repeats, kernel, stride, expand_ratio, in_ch, out_ch, fused, skip)
    (1, 3, 1, 4,  24,  24,  True,  False),  # Stage 1: fused, no skip
    (2, 3, 2, 8,  24,  32,  True,  True),   # Stage 2: fused
    (4, 3, 2, 8,  32,  48,  True,  True),   # Stage 3: fused
    (5, 5, 2, 8,  48,  96,  False, True),   # Stage 4: standard MBConv
    (4, 5, 1, 8,  96,  144, False, True),   # Stage 5: standard MBConv
    (2, 5, 2, 8,  144, 192, False, True),   # Stage 6: standard MBConv
]

BN_MOMENTUM = 0.99
BN_EPSILON = 1e-3


def _bn_relu(x, name_prefix):
    """BatchNorm + ReLU."""
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name=f"{name_prefix}_bn"
    )(x)
    x = layers.ReLU(name=f"{name_prefix}_relu")(x)
    return x


def _fused_mbconv_block(x, kernel_size, stride, expand_ratio, in_ch, out_ch,
                         use_skip, block_name):
    """Fused MBConv block: single conv kxk (expand) -> 1x1 project.

    In fused blocks the expand + depthwise are fused into a single kxk conv.
    """
    shortcut = x
    expanded_ch = in_ch * expand_ratio

    # Fused expand conv (kxk)
    x = layers.Conv2D(
        expanded_ch, kernel_size, strides=stride, padding="same",
        use_bias=False, name=f"{block_name}_fused_conv"
    )(x)
    x = _bn_relu(x, f"{block_name}_fused")

    # Project conv (1x1)
    x = layers.Conv2D(
        out_ch, 1, strides=1, padding="same",
        use_bias=False, name=f"{block_name}_project_conv"
    )(x)
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name=f"{block_name}_project_bn"
    )(x)

    # Skip connection
    if use_skip and stride == 1 and in_ch == out_ch:
        x = layers.Add(name=f"{block_name}_add")([shortcut, x])

    return x


def _mbconv_block(x, kernel_size, stride, expand_ratio, in_ch, out_ch,
                   use_skip, block_name):
    """Standard MBConv block: 1x1 expand -> kxk depthwise -> 1x1 project.

    No SE block — this is the key Edge TPU optimization.
    """
    shortcut = x
    expanded_ch = in_ch * expand_ratio

    # Expand conv (1x1)
    x = layers.Conv2D(
        expanded_ch, 1, strides=1, padding="same",
        use_bias=False, name=f"{block_name}_expand_conv"
    )(x)
    x = _bn_relu(x, f"{block_name}_expand")

    # Depthwise conv (kxk)
    x = layers.DepthwiseConv2D(
        kernel_size, strides=stride, padding="same",
        use_bias=False, name=f"{block_name}_dwconv"
    )(x)
    x = _bn_relu(x, f"{block_name}_dw")

    # Project conv (1x1)
    x = layers.Conv2D(
        out_ch, 1, strides=1, padding="same",
        use_bias=False, name=f"{block_name}_project_conv"
    )(x)
    x = layers.BatchNormalization(
        momentum=BN_MOMENTUM, epsilon=BN_EPSILON,
        name=f"{block_name}_project_bn"
    )(x)

    # Skip connection
    if use_skip and stride == 1 and in_ch == out_ch:
        x = layers.Add(name=f"{block_name}_add")([shortcut, x])

    return x


def build_efficientnet_edgetpu_s(input_shape=(224, 224, 3), num_classes=10):
    """Build EfficientNet-EdgeTPU-S model.

    Architecture follows Google's official specification:
    - Stem: 3x3 conv, stride 2, 24 filters
    - 6 stages of Fused-MBConv / MBConv blocks (no SE, ReLU activation)
    - Head: 1x1 conv 1280 filters, GlobalAvgPool, Dense
    """
    inputs = tf.keras.Input(shape=input_shape, name="image_input")

    # ---- Stem ----
    x = layers.Conv2D(
        24, 3, strides=2, padding="same", use_bias=False, name="stem_conv"
    )(inputs)
    x = _bn_relu(x, "stem")

    # ---- Blocks ----
    for stage_idx, (repeats, k, s, e, in_ch, out_ch, fused, skip) in enumerate(BLOCK_CONFIGS):
        for repeat_idx in range(repeats):
            block_name = f"stage{stage_idx + 1}_block{repeat_idx + 1}"

            # Only the first block in each stage uses the specified stride
            # Subsequent blocks use stride=1 and in_ch=out_ch
            block_stride = s if repeat_idx == 0 else 1
            block_in_ch = in_ch if repeat_idx == 0 else out_ch

            if fused:
                x = _fused_mbconv_block(
                    x, k, block_stride, e, block_in_ch, out_ch, skip, block_name
                )
            else:
                x = _mbconv_block(
                    x, k, block_stride, e, block_in_ch, out_ch, skip, block_name
                )

    # ---- Head ----
    x = layers.Conv2D(
        1280, 1, strides=1, padding="same", use_bias=False, name="head_conv"
    )(x)
    x = _bn_relu(x, "head")
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs,
                         name="EfficientNet_EdgeTPU_S")
    return model


def resize_and_cast(image, label):
    """Resize 32x32 -> 224x224 on the fly per batch (avoids OOM)."""
    image = tf.image.resize(image, [224, 224])
    return image, label


def main():
    
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)

  
    BATCH_SIZE = 32
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(10000)
        .batch(BATCH_SIZE)
        .map(resize_and_cast, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(BATCH_SIZE)
        .map(resize_and_cast, num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    
    model = build_efficientnet_edgetpu_s(input_shape=(224, 224, 3), num_classes=10)
    model.summary()
    
    model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

    model.fit(train_ds, epochs=30, callbacks=[
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)
    ])
    
    static_input = tf.keras.Input(
        batch_shape=(1, 224, 224, 3), name="image_input"
    )
    static_model = tf.keras.models.clone_model(model, input_tensors=static_input)
    static_model.set_weights(model.get_weights())

    def representative_data_gen():
        """Yield 100 resized calibration samples one at a time."""
        for i in range(100):
            img = tf.image.resize(x_train[i], [224, 224]).numpy()
            img = img.astype(np.float32)
            yield [img[np.newaxis, ...]]

    converter = tf.lite.TFLiteConverter.from_keras_model(static_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_quant = converter.convert()

    out_dir = pathlib.Path("tpu_models_baseline")
    out_dir.mkdir(exist_ok=True)
    quant_path = out_dir / "efficientnet_baseline_224x224x3.tflite"
    quant_path.write_bytes(tflite_quant)
    print(f"Saved: {quant_path}")

    compiler = shutil.which("edgetpu_compiler")
    if compiler:
        print("Running Edge TPU Compiler...")
        subprocess.run([
            compiler, "-s", "-d", "-a", "-o", str(out_dir), str(quant_path)
        ])
    else:
        print("edgetpu_compiler not found. Skipping compilation.")

    _, keras_acc = model.evaluate(test_ds, verbose=0)
    print(f"-> Keras Float32 Accuracy: {keras_acc * 100:.2f}%")
    evaluate_tflite(quant_path, x_test, y_test)


def evaluate_tflite(tflite_path, x_test, y_test):
    """Evaluate TFLite model, resizing each image on the fly."""
    print(f"\nEvaluating TFLite Model: {tflite_path}")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_index = interpreter.get_output_details()[0]["index"]
    input_index = input_details["index"]
    scale_x, zero_x = input_details["quantization"]

    correct = 0
    num_samples = 1000

    for i in range(num_samples):
        img = tf.image.resize(x_test[i], [224, 224]).numpy().astype(np.float32)
        img_q = np.clip(np.round(img / scale_x + zero_x), 0, 255).astype(np.uint8)

        interpreter.set_tensor(input_index, img_q[np.newaxis, ...])
        interpreter.invoke()

        pred = np.argmax(interpreter.get_tensor(output_index)[0])
        true_label = np.argmax(y_test[i])
        if pred == true_label:
            correct += 1

    print(f"-> TFLite INT8 Accuracy ({num_samples} samples): "
          f"{correct / num_samples * 100:.2f}%")


if __name__ == "__main__":
    main()