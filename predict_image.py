import torch
from torchvision import transforms
from PIL import Image
import timm
import os

# Class names (make sure the order matches ImageFolder!)
class_names = ['ben_stokes', 'mitchell_starc', 'ms_dhoni', 'pat_cummins', 'rishabh_pant', 'virat_kohli']

# Load the model
num_classes = len(class_names)
model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load("vit_face_model.pth", map_location=torch.device('cpu')))
model.eval()

# Image path (make sure this file exists)
img_path = "viratkohli_test.jpg"
if not os.path.exists(img_path):
    print(f"❌ Error: {img_path} not found.")
    exit()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Load and preprocess image
img = Image.open(img_path).convert("RGB")
img_tensor = transform(img).unsqueeze(0)

# Predict
with torch.no_grad():
    outputs = model(img_tensor)
    _, predicted = torch.max(outputs, 1)
    predicted_class = class_names[predicted.item()]
    print(f"✅ Predicted class: {predicted_class}")
