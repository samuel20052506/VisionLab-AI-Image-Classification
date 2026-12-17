"""Streamlit interface for the trained digit CNN and optional CIFAR-10 model."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
from digit_cnn import DigitCNN
from preprocess import digit_image, cifar_image
from train_cifar import CLASSES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='VisionLab | CNN Classifier', page_icon='🔎', layout='wide')
st.title('VisionLab — CNN Image Classifier')
st.caption('AI internship project · Samuel Christopher S')
mode = st.sidebar.radio('Choose a model', ['Handwritten digits (trained)', 'CIFAR-10 objects (train locally)'])
is_digit = mode.startswith('Handwritten')
key = 'digits' if is_digit else 'cifar'
model_path = ROOT/'models'/('digits_cnn.npz' if is_digit else 'cifar10_cnn.keras')
metrics_path = ROOT/'results'/f'{key}_metrics.json'
labels = list(map(str,range(10))) if is_digit else CLASSES

@st.cache_resource
def load_model(path, digit, modified):
    if digit:
        return DigitCNN.load(path)
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)

if not model_path.exists():
    st.warning('This model has not been trained yet. No predictions or measured accuracy are available.')
    st.code('python train_digits.py' if is_digit else 'python train_cifar.py --epochs 20', language='bash')
    st.stop()
try:
    model = load_model(str(model_path), is_digit, model_path.stat().st_mtime_ns)
except Exception as exc:
    st.error(f'Unable to load model: {exc}'); st.stop()
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    a,b,c = st.columns(3)
    a.metric('Held-out test accuracy', f'{metrics["test_accuracy"]:.1%}')
    b.metric('Test images', metrics['test_samples'])
    c.metric('Best validation epoch', metrics['best_epoch'])
else:
    st.info('Model weights are present, but no evaluation metrics file was found.')

prediction, results = st.tabs(['Image prediction', 'Evaluation results'])
with prediction:
    left,right = st.columns([1,1])
    with left:
        st.subheader('Choose an image')
        sample = None
        if is_digit:
            raw = (ROOT/'demo/model_data.js').read_text().strip()
            samples = json.loads(raw.removeprefix('window.CNN_DATA = ').removesuffix(';'))['samples']
            choice = st.selectbox('Held-out test example (optional)', ['Upload a custom image']+[f'Example {i+1} — digit {s["label"]}' for i,s in enumerate(samples)])
            if choice != 'Upload a custom image': sample = samples[int(choice.split()[1])-1]
        file = st.file_uploader('Upload a PNG, JPEG or WebP image',type=['png','jpg','jpeg','webp'])
        image = None
        if file:
            try:
                if file.size > 10*1024*1024: raise ValueError('Limit image size to 10 MB.')
                image=Image.open(file)
                if image.width*image.height > 16_000_000: raise ValueError('Limit images to 16 megapixels.')
                image.load(); st.image(image,caption='Uploaded image',width=300)
            except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as exc:
                st.error(f'Invalid image: {exc}'); image=None; file=None
        elif sample is not None:
            st.image(np.array(sample['pixels']),caption=f'Actual held-out label: {sample["label"]}',width=260,clamp=True)
    with right:
        st.subheader('Prediction')
        try:
            if image is not None or (is_digit and sample is not None and file is None):
                if is_digit:
                    x = digit_image(image) if image is not None else np.array(sample['pixels'],np.float32)
                    p = model.forward(x)[0]
                else:
                    x = cifar_image(image)
                    p = model.predict(x[None],verbose=0)[0]
                pick = int(np.argmax(p)); st.metric('Predicted class',labels[pick],f'{p[pick]:.1%} model score')
                for i in np.argsort(p)[::-1][:5]: st.progress(float(p[i]),text=f'{labels[i]} · {p[i]:.1%}')
                st.caption('Softmax scores are not calibrated certainty. Unfamiliar or out-of-distribution images can be misclassified.')
            else:
                st.info('Select a sample or upload an image to make a prediction.')
        except Exception as exc: st.error(f'Prediction failed: {exc}')
    st.caption('Digit mode accepts centered, high-contrast handwritten digits. Object mode is limited to the ten CIFAR-10 classes.')
with results:
    for suffix in ('learning_curves','confusion_matrix'):
        path = ROOT/'results'/f'{key}_{suffix}.png'
        if path.exists(): st.image(str(path),use_container_width=True)
    if metrics_path.exists():
        st.json(metrics.get('classification_report',{}),expanded=False)
    else: st.info('Train and evaluate this model to generate results.')
