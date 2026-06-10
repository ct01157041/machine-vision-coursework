"""
HW2 - Version 1: Unsharp Masking via Depthwise Convolution (Keras)

Apply unsharp masking separately to each of the R, G, B channels.
Formula: output = input + k * (input - gaussian_blur(input))
"""
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# 5x5 Gaussian kernel
# --------------------------------------------------------------------------- #
def gaussian_kernel_2d(size=5, sigma=1.0):
    k = size // 2
    ax = np.arange(-k, k + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


# DepthwiseConv2D kernel shape: (kernel_h, kernel_w, in_channels, depth_multiplier)
#   = (5, 5, 3, 1)
gauss = gaussian_kernel_2d(size=5, sigma=1.0)
gauss_dw = np.stack([gauss, gauss, gauss], axis=2)[:, :, :, np.newaxis].astype(np.float32)


def depthwise_gaussian_initializer(shape, dtype=None):
    return gauss_dw


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model():
    ins = keras.layers.Input(shape=(None, None, 3), name="Input")
    k   = keras.layers.Input(shape=(1,), name="k")

    x1  = keras.layers.DepthwiseConv2D(
               (5, 5),
               depthwise_initializer=depthwise_gaussian_initializer,
               use_bias=False,
               padding='same',
               activation='linear',
               name="GaussianBlur"
           )(ins)

    outs = ins + k * (ins - x1)

    model = keras.Model(inputs=[ins, k], outputs=outs, name="Version1")
    model.trainable = False
    return model


model = build_model()
model.summary()

# --------------------------------------------------------------------------- #
# Run on all three test images with k=1, 5, 10 → 3×4 grid
# --------------------------------------------------------------------------- #
image_paths = ["TestImage1.jpg", "TestImage2.jpg", "TestImage3.jpg"]
k_values = [1, 5, 10]

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for row, path in enumerate(image_paths):
    img_bgr = cv2.imread(path)
    img_rgb = img_bgr[:, :, [2, 1, 0]].astype(np.float32)  # BGR → RGB

    # Column 0: Original
    axes[row, 0].imshow(img_rgb.astype(np.uint8))
    axes[row, 0].axis('off')
    if row == 0:
        axes[row, 0].set_title('Original', fontsize=13)

    # Columns 1–3: k=1, 5, 10
    for col, k in enumerate(k_values, 1):
        result = model.predict([img_rgb[np.newaxis], np.array([[k]])], verbose=0)
        result = np.clip(result, 0, 255).astype(np.uint8)[0]
        axes[row, col].imshow(result)
        axes[row, col].axis('off')
        if row == 0:
            axes[row, col].set_title(f'k = {k}', fontsize=13)

plt.tight_layout()
plt.savefig("result_v1_grid.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved result_v1_grid.png")
