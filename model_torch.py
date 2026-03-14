import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models

model = models.resnet18(pretrained=True)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def predict_torch(img):

    img = transform(img).unsqueeze(0)

    outputs = model(img)

    _, predicted = torch.max(outputs,1)

    return str(predicted.item())