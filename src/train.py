import torch
import torch.nn as nn
import torch.optim as optim


def train_model(model, dataloader, epochs=5, lr=0.001, device="cpu"):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    for epoch in range(epochs):
        total_loss = 0

        for src, trg in dataloader:
            src, trg = src.to(device), trg.to(device)

            optimizer.zero_grad()

            output = model(src, trg)

            output = output[:, 1:].reshape(-1, output.shape[-1])
            trg = trg[:, 1:].reshape(-1)

            loss = criterion(output, trg)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")