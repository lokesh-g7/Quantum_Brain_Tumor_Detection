import torch

from src.models.baseline_model import build_model
from src.models.losses import get_loss_function
from src.data.dataset import get_dataloader
# 1. Load model
model = build_model()

# 2. Loss
loss_fn = get_loss_function()

# 3. Data
train_loader = get_dataloader("train")

# 4. Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 5. Training loop
epochs = 5

for epoch in range(epochs):
    for images, labels in train_loader:

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch} done, loss = {loss.item()}")
    print("Step 1: Imports completed")

model = build_model()
print("Step 2: Model loaded")

loss_fn = get_loss_function()
print("Step 3: Loss loaded")

train_loader = get_dataloader("train")
print("Step 4: Dataloader loaded")

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
print("Step 5: Optimizer ready")

batch = next(iter(train_loader))
print("Step 6: First batch loaded")