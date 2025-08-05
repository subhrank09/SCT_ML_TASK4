import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
import pandas as pd
from train import GestureDataset  # same as above

def test_model(model_path='gesture_model.pth', test_csv='test.csv', batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    classes = checkpoint['classes']
    dataset = GestureDataset(test_csv, transform=transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]))
    dataset.classes = classes
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(checkpoint['weights'])
    model = model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    print(f"Test Accuracy: {correct/total:.4f}")

if __name__ == "__main__":
    test_model()
