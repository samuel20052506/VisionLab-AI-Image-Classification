"""Train and evaluate the self-contained handwritten-digit CNN.
Run: python train_digits.py --epochs 30
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from digit_cnn import DigitCNN

ROOT = Path(__file__).resolve().parent

def evaluate(model, x, y):
    p = model.forward(x)
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-8)).mean()), float((p.argmax(1) == y).mean())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    for d in ('models', 'results', 'demo'):
        (ROOT / d).mkdir(exist_ok=True)
    data = load_digits()
    x, y = data.images.astype(np.float32) / 16.0, data.target
    # Stratified 64/16/20 split; test set never used to choose the model.
    xt, x_test, yt, y_test = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    x_train, x_val, y_train, y_val = train_test_split(xt, yt, test_size=.2, random_state=42, stratify=yt)
    model = DigitCNN(42)
    rng = np.random.default_rng(42)
    history = {k: [] for k in ('loss', 'accuracy', 'val_loss', 'val_accuracy')}
    best = float('inf'); best_epoch = 0
    for epoch in range(args.epochs):
        order = rng.permutation(len(x_train))
        for i in range(0, len(order), 64):
            batch = order[i:i+64]; model.train_batch(x_train[batch], y_train[batch])
        loss, acc = evaluate(model, x_train, y_train)
        val_loss, val_acc = evaluate(model, x_val, y_val)
        for k, v in zip(history, (loss, acc, val_loss, val_acc)):
            history[k].append(v)
        if val_loss < best:
            best = val_loss; best_epoch = epoch+1
            model.save(ROOT / 'models/digits_cnn.npz')
        print(f'Epoch {epoch+1:02d}/{args.epochs}: train {acc:.2%} | validation {val_acc:.2%} | val loss {val_loss:.4f}', flush=True)
    model = DigitCNN.load(ROOT / 'models/digits_cnn.npz')
    prob = model.forward(x_test); pred = prob.argmax(1)
    cm = confusion_matrix(y_test, pred, labels=list(range(10)))
    result = {'dataset': 'scikit-learn digits (UCI optical recognition of handwritten digits)', 'seed': 42, 'train_samples': len(x_train), 'validation_samples': len(x_val), 'test_samples': len(x_test), 'best_epoch': best_epoch, 'test_accuracy': float(accuracy_score(y_test, pred)), 'test_loss': evaluate(model, x_test, y_test)[0], 'classification_report': classification_report(y_test, pred, labels=list(range(10)), output_dict=True, zero_division=0), 'confusion_matrix': cm.tolist(), 'history': history}
    (ROOT / 'results/digits_metrics.json').write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for a, key, val_key, title in zip(ax, ('accuracy','loss'), ('val_accuracy','val_loss'), ('Accuracy','Cross-entropy loss')):
        a.plot(range(1,args.epochs+1), history[key], label='Training', color='#176b87')
        a.plot(range(1,args.epochs+1), history[val_key], label='Validation', color='#d97706')
        a.set(xlabel='Epoch', title=title); a.legend(); a.grid(alpha=.2)
    fig.savefig(ROOT / 'results/digits_learning_curves.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 6.5), layout='constrained')
    image = ax.imshow(cm, cmap='Blues'); fig.colorbar(image, ax=ax, shrink=.8)
    for i in range(10):
        for j in range(10):
            ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#152c3b')
    ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted label',ylabel='Actual label',title='Held-out test confusion matrix — handwritten digits')
    fig.savefig(ROOT / 'results/digits_confusion_matrix.png', dpi=160); plt.close(fig)
    # Two held-out examples per digit; exported along with exact trained weights for offline inference.
    selected = [int(i) for c in range(10) for i in np.where(y_test == c)[0][:2]]
    payload = {'weights': {k:v.tolist() for k,v in model.p.items()}, 'samples': [{'pixels': x_test[i].tolist(), 'label': int(y_test[i]), 'prediction': int(pred[i])} for i in selected], 'metrics': {k: result[k] for k in ('test_accuracy','test_samples','best_epoch','train_samples','validation_samples')}}
    (ROOT / 'demo/model_data.js').write_text('window.CNN_DATA = '+json.dumps(payload,separators=(',',':'))+';\n')
    print(f'Final held-out test accuracy: {result["test_accuracy"]:.2%} ({(pred==y_test).sum()}/{len(y_test)})')

if __name__ == '__main__':
    main()
