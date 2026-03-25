from fastapi import FastAPI,WebSocket,HTTPException
from fastapi.middleware.cors import CORSMiddleware

import tensorflow as tf
from classpydantic import ANN
import numpy as np
from sklearn.datasets import make_moons,make_circles
from model import build_mlp,get_model_summary
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
config = None
model = None
X=None
y=None
@app.post("/build")
async def build(input:ANN):
    global model,config
    hidden_units = input.hidden_units
    mlayer_activation = input.mlayer_activation
    olayer_activation = input.olayer_activation
    config = {
        "hidden_units": input.hidden_units,
        "mlayer_activation": input.mlayer_activation,
        "olayer_activation": input.olayer_activation
    }

    model = build_mlp(**config)
    return{
        "message":"Model Built!!"
    }
@app.get("/dataset/{type}")
async def dataset(type: str):
    global X
    global y
    if type == "moons":
        X, y = make_moons(n_samples=200, noise=0.2)
    elif type == "circles":
        from sklearn.datasets import make_circles
        X, y = make_circles(n_samples=200, noise=0.1)
    else:
        return {"error": "invalid dataset"}

    return {
        "X": X.tolist(),
        "y": y.tolist()
    }
@app.post("/train/{epoch}")
async def train(epoch: int):
    global model, X, y,config

    if epoch <= 0:
        raise HTTPException(status_code=400, detail="Epoch must be positive")

    if model is None:
        raise HTTPException(status_code=400, detail="Model not built")

    if X is None or y is None:
        raise HTTPException(status_code=400, detail="Dataset not selected")
    model = build_mlp(**config)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(X, y, epochs=epoch, verbose=0)

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    return {
        "xx": xx.tolist(),
        "yy": yy.tolist(),
        "Z": Z.tolist()
    }