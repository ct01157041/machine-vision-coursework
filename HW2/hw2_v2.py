"""
HW2 - Version 2: Unsharp Masking via YUV Color Space (Keras)

Convert RGB → YUV, apply unsharp masking to Y channel only,
then convert YUV → RGB.
Formula: Y_out = Y + k * (Y - gaussian_blur(Y))
"""
import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Kernel definitions
# --------------------------------------------------------------------------- #
def gaussian_kernel_2d(size=5, sigma=1.0):
    k = size // 2
    ax = np.arange(-k, k + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


# --- RGB → YUV (BT.601 analog, no offset) ---
# Conv2D(3, (1,1)) kernel shape: (1, 1, in_channels=3, out_channels=3)
# kernel[0, 0, i, j] = weight from input channel i to output channel j
rgb2yuv_mat = np.array([
    #  Y        U        V
    [ 0.299,  -0.147,   0.615],   # R contribution
    [ 0.587,  -0.289,  -0.515],   # G contribution
    [ 0.114,   0.436,  -0.100],   # B contribution
], dtype=np.float32).reshape(1, 1, 3, 3)

# --- YUV → RGB (inverse of above) ---
yuv2rgb_mat = np.array([
    #  R        G        B
    [ 1.000,   1.000,   1.000],   # Y  contribution
    [ 0.000,  -0.395,   2.032],   # U  contribution
    [ 1.140,  -0.581,   0.000],   # V  contribution
], dtype=np.float32).reshape(1, 1, 3, 3)

# --- Gaussian kernel for single-channel Conv2D: shape (5, 5, 1, 1) ---
gauss = gaussian_kernel_2d(size=5, sigma=1.0)
gauss_kernel = gauss[:, :, np.newaxis, np.newaxis].astype(np.float32)


# Custom initializers
def rgb2yuv_initializer(shape, dtype=None):
    return rgb2yuv_mat

def yuv2rgb_initializer(shape, dtype=None):
    return yuv2rgb_mat

def gaussian_initializer(shape, dtype=None):
    return gauss_kernel


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model():
    ins = keras.layers.Input(shape=(None, None, 3), name="Input")
    k   = keras.layers.Input(shape=(1,), name="k")

    # RGB → YUV
    yuv = keras.layers.Conv2D(
              3, (1, 1),
              kernel_initializer=rgb2yuv_initializer,
              padding='same',
              use_bias=False,
              name="RGB2YUV"
          )(ins)

    # Gaussian blur on Y channel only
    y_blur = keras.layers.Conv2D(
                 1, (5, 5),
                 kernel_initializer=gaussian_initializer,
                 use_bias=False,
                 padding='same',
                 name="GaussianBlur"
             )(yuv[..., :1])

    # Unsharp masking on Y, keep U and V unchanged
    yuv_enhanced = keras.layers.Concatenate(name="CombineYUV")(
        [yuv[..., :1] + (yuv[..., :1] - y_blur) * k, yuv[..., 1:]]
    )

    # YUV → RGB
    outs = keras.layers.Conv2D(
               3, (1, 1),
               kernel_initializer=yuv2rgb_initializer,
               padding='same',
               use_bias=False,
               name="YUV2RGB"
           )(yuv_enhanced)

    model = keras.Model(inputs=[ins, k], outputs=outs, name="Version2")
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
plt.savefig("result_v2_grid.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved result_v2_grid.png")
