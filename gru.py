#gru.py
import os
import numpy as np
import tensorflow as tf
from keras.models import Model, load_model
from keras.layers import Input, GRU, Dropout, Dense, Layer
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping

tf.random.set_seed(42)


class SimpleAttention(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attn_W",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(x * a, axis=1)


class GRUForecaster:
    def __init__(self, window_size, n_features, horizon=1, model_path="gru.keras"):
        self.window_size = window_size
        self.n_features = n_features
        self.horizon = horizon
        self.model_path = model_path

        if os.path.exists(self.model_path):
            self.model = load_model(
                self.model_path,
                custom_objects={"SimpleAttention": SimpleAttention},
            )
        else:
            self.model = self._build_model()

    def _build_model(self):
        inp = Input(shape=(self.window_size, self.n_features))
        x = GRU(128, return_sequences=True)(inp)
        x = Dropout(0.2)(x)
        x = GRU(64)(x)
        x = Dropout(0.2)(x)
        out = Dense(self.n_features * self.horizon)(x)
        model = Model(inp, out)
        model.compile(optimizer=Adam(1e-3), loss="mse")
        return model

    def fit(self, X, y):
        if os.path.exists(self.model_path):
            return

        X = X.reshape(-1, self.window_size, self.n_features)
        if y.ndim == 3:
            y = y.reshape(-1, self.n_features * self.horizon)
        else:
            y = y.reshape(-1, self.n_features)

        self.model.fit(
            X, y,
            epochs=100,
            batch_size=32,
            validation_split=0.1,
            callbacks=[EarlyStopping(
                monitor="val_loss",
                patience=3,
                min_delta=1e-4,
                restore_best_weights=True
            )],
            verbose=1
        )
        self.model.save(self.model_path)

    def predict_batch(self, X):
        X = X.reshape(-1, self.window_size, self.n_features)
        return self.model.predict(X, verbose=0)

    def predict_next(self, window):
        window = window.reshape(1, self.window_size, self.n_features)
        out = self.model.predict(window, verbose=0)[0]
        if self.horizon == 1:
            return out
        return out.reshape(self.horizon, self.n_features)

    def forecast(self, window, steps):
        window = window.copy()
        preds = []
        for _ in range(steps):
            pred = self.predict_next(window)
            if self.horizon > 1:
                next_step = pred[0]
            else:
                next_step = pred
            preds.append(next_step)
            window = np.vstack([window[1:], next_step])
        return np.array(preds)