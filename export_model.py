import torch
from torchvision import models

checkpoint = torch.load(
    "model.pt",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

model = models.mobilenet_v3_small(
    weights=None,
    num_classes=len(classes)
)

model.load_state_dict(checkpoint["state"])
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=17,
    dynamo=False
)

print("ONNX model exported successfully!")
print("Classes:", classes)