"""Train the optional CIFAR-10 RGB object classifier with TensorFlow/Keras."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def build_model(tf):
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Rescaling(1./255),
        layers.RandomFlip('horizontal'),
        layers.RandomTranslation(.08, .08),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(.2),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        layers.Dropout(.25),
        layers.Flatten(),
        layers.Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        layers.Dropout(.4),
        layers.Dense(10, activation='softmax'),
    ], name='cifar10_cnn')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, classification_report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tf.keras.utils.set_random_seed(42)
    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    # CIFAR-10 downloads on the first run and then uses the Keras cache.
    (x, y), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y = y.ravel(); y_test = y_test.ravel()
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=.1, random_state=42, stratify=y)
    model = build_model(tf)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    checkpoint = ROOT / 'models/cifar10_cnn.keras'
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss', save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=.5, patience=2, min_lr=1e-5),
    ]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks)
    # The official test set is accessed only after model selection is complete.
    best = tf.keras.models.load_model(checkpoint)
    loss, accuracy = best.evaluate(x_test, y_test, verbose=0)
    predictions = best.predict(x_test, batch_size=args.batch_size, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, predictions, labels=list(range(10)))
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    metrics = {'dataset': 'CIFAR-10', 'train_samples': len(x_train), 'validation_samples': len(x_val), 'test_samples': len(x_test), 'best_epoch': int(np.argmin(hist['val_loss'])+1), 'test_accuracy': float(accuracy), 'test_loss': float(loss), 'classes': CLASSES, 'confusion_matrix': cm.tolist(), 'classification_report': classification_report(y_test, predictions, labels=list(range(10)), target_names=CLASSES, zero_division=0, output_dict=True), 'history': hist}
    (ROOT / 'results/cifar_metrics.json').write_text(json.dumps(metrics, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout='constrained')
    for ax,k,v,title in zip(axes, ('accuracy','loss'), ('val_accuracy','val_loss'), ('Accuracy','Loss')):
        ax.plot(range(1,len(hist[k])+1),hist[k],label='Training')
        ax.plot(range(1,len(hist[v])+1),hist[v],label='Validation')
        ax.set(xlabel='Epoch',title=title); ax.grid(alpha=.2); ax.legend()
    fig.savefig(ROOT/'results/cifar_learning_curves.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,8), layout='constrained')
    im = ax.imshow(cm, cmap='Blues'); fig.colorbar(im,ax=ax,shrink=.8)
    for i in range(10):
        for j in range(10):
            ax.text(j,i,cm[i,j],ha='center',va='center',fontsize=9,color='white' if cm[i,j]>cm.max()/2 else '#152c3b')
    ax.set(xticks=range(10),yticks=range(10),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted class',ylabel='Actual class',title='CIFAR-10 held-out test confusion matrix')
    plt.setp(ax.get_xticklabels(),rotation=40,ha='right')
    fig.savefig(ROOT/'results/cifar_confusion_matrix.png',dpi=160); plt.close(fig)
    print(f'Final test accuracy: {accuracy:.2%} | Test loss: {loss:.4f}')
    print('Saved:', checkpoint)

if __name__ == '__main__':
    main()
