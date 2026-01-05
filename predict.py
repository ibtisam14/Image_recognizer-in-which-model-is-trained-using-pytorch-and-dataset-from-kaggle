import torch # prediction script
from PIL import Image # image processing
from torchvision import transforms # image transformations
import torch.nn as nn # neural network module
import os # operating system module

# 1️⃣ Define the model (same as in train.py)
class SimpleCNN(nn.Module): # define CNN architecture
    def __init__(self): # constructor
        super().__init__() # initialize parent class
        self.conv = nn.Sequential( # convolutional layers
            nn.Conv2d(3, 16, 3, 1, 1), # 3 channels -> 16 filters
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
            nn.Linear(64, 2)  # number of classes (cat and dog)
        )

    def forward(self, x): # forward pass
        x = self.conv(x) # pass through conv layers
        x = self.fc(x) # pass through fc layers
        return x # return output

# 2️⃣ Create the model object
model = SimpleCNN() # create model instance

# 3️⃣ Load the trained weights
if os.path.exists("model.pth"): # check if model file exists
    model.load_state_dict(torch.load("model.pth")) # load weights
    model.eval() # set to evaluation mode
    print("Model loaded successfully ✅") # confirmation message
else: # model file not found
    print("Error: model.pth not found ❌") # error message
    exit() # exit program

# 4️⃣ Ask user for image path
img_path = input("Enter the image path you want to test: ") # get image path from user

if not os.path.exists(img_path): # check if image file exists
    print(f"Error: Image not found at {img_path} ❌") # error message
    exit() # exit program

# 5️⃣ Load and prepare the image
img = Image.open(img_path).convert('RGB')  # ensure RGB
transform = transforms.Compose([ # image transformations
    transforms.Resize((64, 64)), # resize image
    transforms.ToTensor() # convert to tensor
])
img = transform(img).unsqueeze(0)  # add batch dimension

# 6️⃣ Predict
output = model(img) # get model output
pred = torch.argmax(output) # get predicted class index

# 7️⃣ Print predicted label
classes = ['cat', 'dog']  # same order as training
print("Predicted class:", classes[pred]) # display prediction
