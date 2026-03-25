import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def build_mlp(hidden_units, input_dim=2, mlayer_activation="relu", olayer_activation="sigmoid"):
    
    model = Sequential()

    model.add(Dense(hidden_units[0], activation=mlayer_activation, input_shape=(input_dim,)))

    for units in hidden_units[1:-1]:
        model.add(Dense(units, activation=mlayer_activation))

    model.add(Dense(hidden_units[-1], activation=olayer_activation))

    return model
def get_model_summary(model):
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines) 