import torch # training script
import torch.nn as nn # neural network module
import torch.optim as optim # optimization algorithms
from torchvision import datasets, transforms # image datasets and transformations
from torch.utils.data import DataLoader # data loading utility

# 1️⃣ Prepare dataset
transform = transforms.Compose([ # image transformations
    transforms.Resize((64, 64)),   # resize image
    transforms.ToTensor()          # convert to tensor
])

train_dataset = datasets.ImageFolder(root="data/train", transform=transform) # load training data
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True) # data loader

# 2️⃣ Create a simple model
class SimpleCNN(nn.Module): # define CNN architecture
    def __init__(self): # constructor
        super().__init__() # initialize parent class
        self.conv = nn.Sequential( # convolutional layers
            nn.Conv2d(3, 16, 3, 1, 1),  # 3 channels -> 16 filters
            nn.ReLU(), # activation
            nn.MaxPool2d(2), # downsampling
            nn.Conv2d(16, 32, 3, 1, 1), # 16 filters -> 32 filters
            nn.ReLU(), # activation
            nn.MaxPool2d(2) # downsampling
        )
        self.fc = nn.Sequential( # fully connected layers
            nn.Flatten(), # flatten feature map
            nn.Linear(32*16*16, 64), # fully connected layer
            nn.ReLU(), # activation
            nn.Linear(64, len(train_dataset.classes))  # output = number of classes
        )
    def forward(self, x): # forward pass
        x = self.conv(x) # pass through conv layers
        x = self.fc(x) # pass through fc layers
        return x # return output

model = SimpleCNN() # create model instance

# 3️⃣ Loss function and optimizer
criterion = nn.CrossEntropyLoss() # loss function
optimizer = optim.Adam(model.parameters(), lr=0.001) # optimizer

# 4️⃣ Training loop
num_epochs = 5 # number of epochs
for epoch in range(num_epochs): # loop over epochs
    model.train() # set model to training mode
    running_loss = 0.0 # initialize loss
    for images, labels in train_loader: # loop over batches
        optimizer.zero_grad() # zero the parameter gradients
        outputs = model(images) # forward pass
        loss = criterion(outputs, labels) # compute loss
        loss.backward() # backward pass
        optimizer.step() # update weights
        running_loss += loss.item() # accumulate loss
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss:.4f}") # print loss

# 5️⃣ Save the model
torch.save(model.state_dict(), "model.pth") # save model weights
print("Model saved as model.pth") # confirmation message
