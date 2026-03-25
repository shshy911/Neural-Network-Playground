# 🧠 Neural Network Playground

An interactive web application to design, train, and visualize neural networks in real time.

---

## 🚀 Features

- 🧩 Build custom neural network architectures  
  - Define layers (e.g. `8,8,1`)  
  - Choose activation functions  

- 📊 Generate datasets  
  - Make Moons 🌙  
  - Make Circles 🔵  

- 🎯 Train models  
  - Adjustable number of epochs  
  - Model resets on each training run  

- 📈 Visualize decision boundaries  
  - Rendered using HTML Canvas  
  - Dynamic updates after training  

---

## 🛠 Tech Stack

- **Backend:** FastAPI  
- **Machine Learning:** TensorFlow (Keras)  
- **Frontend:** HTML, CSS, JavaScript (Canvas API)  

---

## 🧠 How It Works

1. User defines the neural network architecture  
2. Backend builds the model using TensorFlow  
3. A dataset is generated (moons/circles)  
4. Model is trained on the dataset  
5. Predictions are made over a grid  
6. Decision boundary is rendered on the canvas  
---
## How to use
On the terminal:
1.pip install fastapi 
2.pip install uvicorn
3.uvicorn app:app --reload
Then open frontend.html in browser
