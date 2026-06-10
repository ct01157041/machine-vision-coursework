import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Define the PyTorch Model
class ColorSpaceTransformModel(nn.Module):
    def __init__(self):
        super(ColorSpaceTransformModel, self).__init__()
        # RGB to YUV conversion (1x1 convolution)
        self.rgb2yuv = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)
        # Gaussian Blur (Depthwise 5x5 convolution)
        self.gaussian_blur = nn.Conv2d(1, 1, kernel_size=5, padding=2, bias=False)
        # YUV to RGB conversion (1x1 convolution)
        self.yuv2rgb = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)
    
    def forward(self, x, k):
        yuv = self.rgb2yuv(x)  # Convert RGB to YUV
        y_channel = yuv[:, :1, :, :]
        blurred_y = self.gaussian_blur(y_channel)  # Apply Gaussian Blur to Y channel
        enhanced_y = y_channel + (y_channel - blurred_y) * k  # Adjust Y channel
        yuv_transformed = torch.cat([enhanced_y, yuv[:, 1:, :, :]], dim=1)  # Recombine YUV channels
        output = self.yuv2rgb(yuv_transformed)  # Convert YUV back to RGB
        return output

# Initialize Model
model = ColorSpaceTransformModel()
model.eval()  # Set to evaluation mode

# Load Image
img = cv2.imread("TestImage1.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert image to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])
img_tensor = transform(img).unsqueeze(0)  # Add batch dimension

# Apply the model with k value
k_value = torch.tensor([[0.5]])
with torch.no_grad():
    output = model(img_tensor, k_value)

# Convert output back to numpy for visualization
output_img = output.squeeze().permute(1, 2, 0).numpy()
output_img = np.clip(output_img * 255, 0, 255).astype(np.uint8)

# Display original and processed image
plt.figure(figsize=(8, 3))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.axis(False)
plt.title('Original')
plt.subplot(1, 2, 2)
plt.imshow(output_img)
plt.axis(False)
plt.title('Processed Image')
plt.show()

def build_model():
    ins = keras.layers.Input(shape=(None,None,3),name="Input")
    k   = keras.layers.Input(shape=(1,),name="k")
    # convert from the RGB color space to the YUV color space
    x   = keras.layers.Conv2D(3,(1,1),kernel_initializer=,padding="same",use_bias=False,name="RGB2YUV")(ins)
    x1  = keras.layers.Conv2D(1,(5,5),kernel_initializer=,use_bias=False,padding='same',name="GaussianBlur")(x[...,:1])
    x   = keras.layers.Concatenate()([x[...,:1]+(x[...,:1]-x1)*k,x[...,1:]])
    # convert from the YUV color space to the RGB color space
    outs =keras.layers.Conv2D(3,(1,1),kernel_initializer=,padding="same",use_bias=False,name="YUV2RGB")(x)
    model = keras.Model(inputs=[ins,k],outputs=outs,name="Version2")
    model.trainable = False
    return model