import copy
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATA = "data/processed"
BATCH_SIZE = 32
EPOCHS = 12

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_ds = datasets.ImageFolder(DATA + "/train", train_tf)
val_ds = datasets.ImageFolder(DATA + "/validation", eval_tf)
test_ds = datasets.ImageFolder(DATA + "/test", eval_tf)

assert train_ds.classes == val_ds.classes == test_ds.classes

print("Classes:", train_ds.classes)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))
print("Testing images:", len(test_ds))

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

for param in model.features.parameters():
    param.requires_grad = False

model.classifier[3] = torch.nn.Linear(
    model.classifier[3].in_features,
    len(train_ds.classes)
)

model = model.to(device)

optimizer = torch.optim.Adam(
    model.classifier.parameters(), lr=0.001
)

best_accuracy = 0
best_state = None

for epoch in range(EPOCHS):
    model.train()
    model.features.eval()

    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = torch.nn.functional.cross_entropy(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = 100 * correct / total
    avg_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_state = copy.deepcopy(model.state_dict())

torch.save({
    "classes": train_ds.classes,
    "state": best_state,
    "best_val_accuracy": best_accuracy
}, "model.pt")

print("\nBest validation accuracy:", round(best_accuracy, 2), "%")
print("Best model saved as model.pt")

model.load_state_dict(best_state)
model.eval()

correct = 0
total = 0

confusion = torch.zeros(
    len(test_ds.classes),
    len(test_ds.classes),
    dtype=torch.int64
)

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images).argmax(1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        for actual, predicted in zip(labels.cpu(), predictions.cpu()):
            confusion[actual, predicted] += 1

print("\nTest Accuracy:", round(100 * correct / total, 2), "%")
print("\nClass-wise test results:")

for i, name in enumerate(test_ds.classes):
    class_total = confusion[i].sum().item()
    class_correct = confusion[i, i].item()
    accuracy = 100 * class_correct / class_total

    print(f"{name}: {accuracy:.2f}% ({class_correct}/{class_total})")