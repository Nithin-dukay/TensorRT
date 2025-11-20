import torch
import torch.nn as nn
import torch.nn.functional as F
from open_clip import create_model_from_pretrained
import subprocess
from urllib.request import urlopen
from PIL import Image
import numpy as np
from torchvision import transforms

model_path = "model"

# load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = create_model_from_pretrained('hf-hub:timm/ViT-B-16-SigLIP2-256', device=device)
model.eval()
if torch.cuda.is_available():
    model = model.half()
if torch.cuda.is_available():
    model = model.half()
if torch.cuda.is_available():
    model = model.half()

# export image encoder
class ImageEncoder(nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        # Use correct SigLIP normalization
        self.normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    @torch.no_grad()
    def forward(self, image):
        # Apply standard preprocessing: resize, normalize, permute
        image = self.normalize(image.permute(0, 3, 1, 2) / 255.0)  # Assuming input is 0-255, normalize to 0-1 then apply norm
        image_features = self.model.encode_image(image)
        return image_features

image_encoder = ImageEncoder(model)

# Prepare dummy input in FP16
dummy_img = Image.open(urlopen(
    'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
))
dummy_img = np.array(dummy_img.resize((256, 256)).convert('RGB')).astype(np.float32)
dummy_img = torch.from_numpy(dummy_img).unsqueeze(0).to(device).half()  # Convert to FP16

# Export in FP16
torch.onnx.export(image_encoder,
                  (dummy_img),
                  f"{model_path}/img_en_ori.onnx",
                  export_params=True,
                  opset_version=16,
                  do_constant_folding=True,
                  input_names=['img'],
                  output_names=['image_feature'],
                  verbose=False)

subprocess.run(["onnxsim", f"{model_path}/img_en_ori.onnx", f"{model_path}/img_en_ori.onnx"], check=True)