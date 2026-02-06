# /// script
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.8",
#     "numpy==2.4.2",
#     "torch==2.10.0",
#     "torchvision==0.25.0",
# ]
# requires-python = ">=3.14"
# ///

import marimo

__generated_with = "0.19.8"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import torch
    import torch.nn as nn
    import numpy as np
    import torch.optim as optim
    import matplotlib.pyplot as plt

    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader



    return DataLoader, datasets, nn, optim, plt, torch, transforms


@app.cell
def _(nn):

    class Autoencoder(nn.Module):
        def __init__(self):
            super(Autoencoder, self).__init__()
            # Encoder: 784 -> 128 -> 64 -> 3 (Latent Space)
            self.encoder = nn.Sequential(
                nn.Linear(28 * 28, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 3) 
            )
            # Decoder: 3 -> 64 -> 128 -> 784
            self.decoder = nn.Sequential(
                nn.Linear(3, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, 28 * 28),
                nn.Sigmoid()
            )
        def forward(self, x):
            latent = self.encoder(x)
            reconstruction = self.decoder(latent)
            return reconstruction


    return (Autoencoder,)


@app.cell
def _():
    return


@app.cell
def _(Autoencoder, nn, optim):
    # --- Advanced Control Setup ---
    model = Autoencoder()
    criterion = nn.MSELoss()
    # You can swap this for SGD, RMSprop, or AdamW for different optimization behaviors
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    return criterion, model, optimizer


@app.cell
def _(DataLoader, datasets, transforms):
    # ----- Load Data -----
    # 1. Define the transformation
    transform = transforms.Compose([
        transforms.ToTensor(), # Scales pixels to [0, 1]
        # transforms.Normalize((0.5,), (0.5,)) # Optional: shifts range to [-1, 1]
    ])

    # 2. Download and Load
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    # 3. The DataLoader (This manages batching and shuffling)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    return train_loader, transform


@app.cell
def _(criterion, model, optimizer, train_loader):
    # Traning of the model
    epochs = 10
    for epoch in range(epochs):
        for batch_idx, (data, _) in enumerate(train_loader):
            # data shape is [batch_size, 1, 28, 28]
            # We flatten it to [batch_size, 784]
            data = data.view(data.size(0), -1)

            # Forward pass
            output = model(data)
            loss = criterion(output, data)


            # 2. Backward Pass (The "Control" Phase)
            optimizer.zero_grad()
            loss.backward()

            # Optional: Gradient Clipping to prevent exploding gradients
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    return


@app.cell
def _(DataLoader, datasets, transform):
    # ----- Test Set -----
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=10, shuffle=True) 
    return (test_loader,)


@app.cell
def _(model, plt, test_loader, torch):
    #Evaluation and plotting Results
    # batch_size=10 gives us a nice row of digits to compare
    # 1. Put model in evaluation mode
    model.eval()

    # 2. Get a single batch of test images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)

    # 3. Flatten and pass through model
    with torch.no_grad(): # Disable gradient calculation for speed/memory
        flat_images = images.view(images.size(0), -1)
        reconstructed = model(flat_images)

    # 4. Reshape back to 28x28 for plotting
    reconstructed = reconstructed.view(-1, 28, 28)
    images = images.view(-1, 28, 28)

    # 5. Plotting
    fig, axes = plt.subplots(nrows=2, ncols=10, sharex=True, sharey=True, figsize=(20, 4))

    for i in range(10):
        # Original images (Top Row)
        axes[0, i].imshow(images[i].numpy(), cmap='gray')
        axes[0, i].get_xaxis().set_visible(False)
        axes[0, i].get_yaxis().set_visible(False)
    
        # Reconstructed images (Bottom Row)
        axes[1, i].imshow(reconstructed[i].numpy(), cmap='gray')
        axes[1, i].get_xaxis().set_visible(False)
        axes[1, i].get_yaxis().set_visible(False)

    plt.show()
    return


if __name__ == "__main__":
    app.run()
