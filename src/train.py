import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
from tqdm import tqdm

class GestureDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.classes = sorted(self.data['label'].unique())
        self.label_map = {c:i for i,c in enumerate(self.classes)}
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img_path = self.data.iloc[idx]['path']
        label = self.label_map[self.data.iloc[idx]['label']]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def train_model(train_csv='train.csv', num_epochs=8, batch_size=32, lr=1e-4, save_path='gesture_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = GestureDataset(train_csv, transform=transforms.Compose([
        transforms.Resize((128,128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ]))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(dataset.classes))
    model = model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for epoch in range(num_epochs):
        total, correct, running_loss = 0, 0, 0.
        for x, y in tqdm(loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optim.step()
            running_loss += loss.item() * x.size(0)
            pred = out.argmax(1)
            total += y.size(0)
            correct += (pred == y).sum().item()
        print(f"Epoch {epoch+1}: loss={running_loss/total:.4f} accuracy={correct/total:.4f}")
    torch.save({'weights': model.state_dict(), 'classes': dataset.classes}, save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_model()
