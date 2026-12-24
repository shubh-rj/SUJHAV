# Folders: data/early_blight, data/late_blight, data/healthy (e.g. PlantVillage tomato leaves)
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

tf = transforms.Compose([transforms.RandomResizedCrop(224, (0.7, 1)), transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(.3, .3, .3), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
ds = datasets.ImageFolder("data", tf)
m = models.mobilenet_v3_small(weights="DEFAULT")
for p in m.features.parameters():
    p.requires_grad = False
m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, len(ds.classes))
opt = torch.optim.Adam(m.classifier.parameters(), 1e-3)
for epoch in range(5):
    m.train(); m.features.eval()
    for x, y in DataLoader(ds, 32, shuffle=True):
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(epoch + 1, loss.item())
torch.save({"classes": ds.classes, "state": m.state_dict()}, "model.pt")
