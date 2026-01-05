# Image Recognizer using PyTorch 🧠📷

This project is a **simple image classification system** built using **PyTorch**.  
It trains a **Convolutional Neural Network (CNN)** on images stored in folders and saves the trained model for later use.

---

## 📁 Project Structure

Image_recognizer/
│
├── data/
│ └── train/
│ ├── class1/
│ │ ├── img1.jpg
│ │ └── img2.jpg
│ ├── class2/
│ │ ├── img1.jpg
│ │ └── img2.jpg
│
├── train.py
├── model.pth
├── requirements.txt
└── README.md

yaml
Copy code

> ⚠️ Each **class must be a separate folder** inside `data/train`

---

## 🚀 Features

- Uses **PyTorch** and **TorchVision**
- Simple **CNN architecture**
- Automatically detects number of classes
- Saves trained model as `model.pth`

---

## 🧠 Model Architecture

- Input Image Size: **64 × 64 RGB**
- Convolution Layers:
  - Conv2D (3 → 16) + ReLU + MaxPool
  - Conv2D (16 → 32) + ReLU + MaxPool
- Fully Connected Layers:
  - Linear → ReLU → Output layer
- Loss Function: **CrossEntropyLoss**
- Optimizer: **Adam**

---

## ⚙️ Installation

### 1️⃣ Create virtual environment (recommended)

```bash
python -m venv venv
Activate it:

bash
Copy code
# Windows
venv\Scripts\activate
2️⃣ Install dependencies
bash
Copy code
pip install -r requirements.txt
🏋️ Training the Model
Run the training script:

bash
Copy code
python train.py
You will see output like:

python-repl
Copy code
Epoch 1/5, Loss: 0.6972
Epoch 2/5, Loss: 0.5123
...
💾 Saved Model
After training completes, the model is saved as:

Copy code
model.pth
This file contains the trained weights and can be used later for prediction.

🧪 How Classes Are Detected
Classes are automatically detected from folder names inside:

bash
Copy code
data/train/
Example:

powershell
Copy code
data/train/cat
data/train/dog
→ Model will classify cat vs dog

📌 Notes
Images are resized to 64×64

Batch size is 16

Number of epochs is 5 (can be changed)

Works on CPU by default

📚 Technologies Used
Python

PyTorch

TorchVision

✨ Future Improvements
Add validation/testing dataset

Add prediction script

Add GPU (CUDA) support

Add data augmentation

👤 Author
Ibtisam Ul Haq

Happy Training 🚀

yaml
Copy code

---

## ✅ What to do next
1. Create file:
```powershell
notepad README.md