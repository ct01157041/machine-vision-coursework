import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Define Depthwise Convolution Model
class DepthwiseConvModel(nn.Module):
    def __init__(self):
        super(DepthwiseConvModel, self).__init__()
        self.depthwise_conv = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=5, padding=2, groups=3, bias=False)
        
    def forward(self, x, k):
        x1 = self.depthwise_conv(x)  # Apply depthwise convolution
        return x + k * (x - x1)  # Apply the transformation

# Load Image
img = cv2.imread("TestImage1.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert image to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])
img_tensor = transform(img).unsqueeze(0)  # Add batch dimension

# Initialize Model
model = DepthwiseConvModel()
model.eval()  # Set to evaluation mode

# set Gaussian weights to depthwise_conv
with torch.no_grad():
    model.depthwise_conv.weight.copy_(  ) 

# Apply the model
k_value = torch.tensor([[0.5]])
with torch.no_grad():
    output = model(img_tensor, k_value)

# Convert back to numpy for visualization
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
plt.title('Gaussian Blur')
plt.show()
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt

# provide an appropriate initial value for the kernel for DepthwiseConv2D
def build_model_using_depthwiseConv2D():
    ins = keras.layers.Input(shape=(None,None,3),name="Input")
    k   = keras.layers.Input(shape=(1,),name="k")
    x1  = keras.layers.DepthwiseConv2D((5,5),depthwise_initializer= ,use_bias=False,padding='same',activation='linear',name="GaussianBlur")(ins)
    outs = ins + k*(ins-x1)
    model = keras.Model(inputs=[ins,k],outputs=outs,name="Version1")
    model.trainable = False
    return model
    
model = build_model_using_depthwiseConv2D()
img   = cv2.imread("TestImage1.jpg")
a     = model.predict([img[np.newaxis,:,:,[2,1,0]],np.array([[0.5]])])

plt.figure(figsize=(8,3))
plt.subplot(1,2,1)
plt.imshow(img[:,:,[2,1,0]])
plt.axis(False)
plt.title('Original')
plt.subplot(1,2,2)
plt.imshow(np.clip(a,0,255).astype(np.uint8)[0,...])
plt.axis(False)
plt.title('Gaussian Blur')
plt.show()