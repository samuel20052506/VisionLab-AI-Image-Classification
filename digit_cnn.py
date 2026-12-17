"""A small, fully trainable convolutional network implemented in NumPy.
Input: (N, 8, 8), normalized grayscale digit images in [0, 1].
Architecture: Conv(12, 3x3, same) -> ReLU -> MaxPool(2x2) -> Dense(32) -> Softmax(10).
"""
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class DigitCNN:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.p = {
            'conv_w': (rng.standard_normal((9, 12)) * np.sqrt(2 / 9)).astype(np.float32),
            'conv_b': np.zeros(12, np.float32),
            'dense_w': (rng.standard_normal((192, 32)) * np.sqrt(2 / 192)).astype(np.float32),
            'dense_b': np.zeros(32, np.float32),
            'out_w': (rng.standard_normal((32, 10)) * np.sqrt(2 / 32)).astype(np.float32),
            'out_b': np.zeros(10, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k,v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k,v in self.p.items()}
        self.step = 0

    def forward(self, x, cache=False):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        if x.ndim != 3 or x.shape[1:] != (8, 8):
            raise ValueError('Expected grayscale images of shape (N, 8, 8).')
        n = len(x)
        windows = sliding_window_view(np.pad(x, ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2))
        cols = windows.reshape(n * 64, 9)
        z = (cols @ self.p['conv_w'] + self.p['conv_b']).reshape(n, 8, 8, 12)
        a = np.maximum(z, 0)
        blocks = a.reshape(n, 4, 2, 4, 2, 12).transpose(0, 1, 3, 2, 4, 5).reshape(n, 4, 4, 4, 12)
        idx = np.argmax(blocks, axis=3, keepdims=True)
        flat = blocks.max(axis=3).reshape(n, 192)
        h = flat @ self.p['dense_w'] + self.p['dense_b']
        hidden = np.maximum(h, 0)
        logits = hidden @ self.p['out_w'] + self.p['out_b']
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = exp / exp.sum(axis=1, keepdims=True)
        return (prob, (cols, z, idx, flat, h, hidden)) if cache else prob

    def train_batch(self, x, y, lr=0.002):
        prob, (cols, z, idx, flat, h, hidden) = self.forward(x, cache=True)
        n = len(y)
        loss = -np.log(np.maximum(prob[np.arange(n), y], 1e-8)).mean()
        d = prob.copy(); d[np.arange(n), y] -= 1; d /= n
        g = {'out_w': hidden.T @ d, 'out_b': d.sum(axis=0)}
        dh = (d @ self.p['out_w'].T) * (h > 0)
        g.update(dense_w=flat.T @ dh, dense_b=dh.sum(axis=0))
        df = (dh @ self.p['dense_w'].T).reshape(n, 4, 4, 1, 12)
        pool_grad = np.zeros((n, 4, 4, 4, 12), np.float32)
        np.put_along_axis(pool_grad, idx, df, axis=3)
        dz = pool_grad.reshape(n, 4, 4, 2, 2, 12).transpose(0, 1, 3, 2, 4, 5).reshape(n, 8, 8, 12)
        dz = (dz * (z > 0)).reshape(n * 64, 12)
        g.update(conv_w=cols.T @ dz, conv_b=dz.sum(axis=0))
        # Adam optimizer, with bias correction.
        self.step += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            self.p[k] -= lr * (self.m[k] / (1 - 0.9 ** self.step)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.step)) + 1e-8)
        return float(loss)

    def save(self, path):
        np.savez_compressed(path, **self.p)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(Path(path), allow_pickle=False) as data:
            for k in model.p:
                if data[k].shape != model.p[k].shape:
                    raise ValueError(f'Invalid weight shape: {k}')
                model.p[k] = data[k].astype(np.float32)
        return model
