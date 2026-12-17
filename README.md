# VisionLab — AI-Based Image Classification Using CNN

**Student:** Samuel Christopher S  
**Domain:** Artificial Intelligence / Deep Learning  
**Internship:** Codec Technologies — 1-Month Artificial Intelligence Internship

VisionLab teaches a convolutional neural network to classify images and exposes its predictions in a browser. The completed, evaluated project is **handwritten digit recognition**. A separate CIFAR-10 object recognition pipeline is included as an optional extension; its model has not been trained or evaluated in the supplied environment.

## 1. Run immediately (no installation)

1. Extract the entire project ZIP to a folder.
2. Double-click `run_digits_demo.bat` on Windows, or open `demo/index.html` in Chrome/Edge on any OS.
3. Select a held-out sample (0–9), or draw a digit and click **Predict digit**. You can also upload a high-contrast handwritten image.

The browser performs real inference using the trained weights, with no API, account, or internet required. If you upload a photo of an object rather than a digit, the digit model will still try to assign one of 10 digit classes; it is not an object detector. The app displays softmax scores, not calibrated certainty.

## 2. Measured results (completed digit CNN)

Dataset: scikit-learn's `load_digits` dataset, based on optical recognition of handwritten digits. It contains 1,797 grayscale images (8×8), with labels 0–9. Pixel levels 0–16 are normalized to 0–1. Data was split with seed 42 and stratification: 1,149 training, 288 validation, 360 untouched test images. The model was trained for 30 epochs, keeping the checkpoint with the lowest validation loss (epoch 29).

| Test metric | Measured result |
|---|---:|
| Accuracy | 98.06% (353/360) |
| Cross-entropy loss | 0.0652 |
| Macro precision | 98.05% |
| Macro recall | 98.03% |
| Macro F1-score | 98.03% |

![Learning curves](results/digits_learning_curves.png)

![Confusion matrix](results/digits_confusion_matrix.png)

Exact metrics, including per-class values and confusion matrix, are in `results/digits_metrics.json`. These results are from the trained digit model only, not CIFAR-10. Scores on new photographs or drawings can be lower than this dataset evaluation.

## 3. How the CNN works

```text
8×8 grayscale image -> 3×3 convolution (12 learned filters, same padding)
-> ReLU -> 2×2 max pooling -> flatten (192 features)
-> dense (32 neurons, ReLU) -> dense (10 neurons, softmax)
```

Convolution learns local shapes and strokes. ReLU introduces nonlinearity. Pooling reduces spatial dimensions, and dense layers use extracted features to predict the class. Training uses cross-entropy loss, backpropagation and Adam. The output is a vector of ten scores summing to one. The highest-scoring digit is the prediction.

The small model uses 6,626 trainable parameters and is implemented in NumPy rather than relying on a deep-learning package. The JavaScript implementation uses the same layer operations and saved weights for offline browser inference.

## 4. Reproduce the digit training (optional)

Use Python 3.11 (recommended). In a Windows Command Prompt in your extracted project directory:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-digits.txt
.venv\Scripts\python.exe train_digits.py --epochs 30
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No image download is required for the digit dataset; it ships with scikit-learn. Training exports weights, metrics, learning curves, confusion matrix and browser model data. Exact reproducibility can vary slightly across BLAS implementations or library versions. For faster CPU training, set `OPENBLAS_NUM_THREADS=1` before running. If using PowerShell: `$env:OPENBLAS_NUM_THREADS = '1'`.

## 5. Streamlit interface and CIFAR-10 extension

The optional Keras trainer learns the following classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. It normalizes 32×32 RGB images, applies training-only augmentation, learns 32- and 64-filter convolution blocks and uses dropout, L2 regularization, Adam and softmax. It splits the official CIFAR-10 training set into 45,000 training and 5,000 validation examples; the official 10,000 test examples are evaluated only after selecting a checkpoint. The first run requires internet to download CIFAR-10. CPU training may take tens of minutes or longer. GPU availability is not required.

Use Python 3.11 with 64-bit Windows. Install the full dependency set, then run training and Streamlit:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_cifar.py --epochs 20
.venv\Scripts\python.exe -m streamlit run app.py
```

To use Streamlit only with the digit model, install `requirements-digits.txt` and `streamlit`, then run the last command. To test CIFAR quickly, use `--epochs 1`; for the actual project, train for more epochs and inspect the validation curves. On constrained memory, use `--batch-size 32`. After training, choose **CIFAR-10 objects (train locally)** in the Streamlit sidebar. The app will not show object predictions until the model exists.

The CIFAR-10 training creates `models/cifar10_cnn.keras` and `results/cifar_metrics.json`, plus its learning curves and confusion matrix. Do not report CIFAR-10 metrics until the script has actually run. TensorFlow and Streamlit were unavailable in the generation environment, so these paths were syntax-checked but not executed there.

## 6. Project structure

```text
AI-Image-Classification-CNN/
├── digit_cnn.py                   # NumPy CNN forward/backward layers
├── train_digits.py                # Training, evaluation, export
├── train_cifar.py                 # Optional TensorFlow/Keras extension
├── preprocess.py                  # Image transformations
├── app.py                         # Streamlit interface
├── demo/                          # Offline HTML, JS, real weights
├── models/digits_cnn.npz           # Trained digit model
├── results/                       # Measured results and charts
├── tests/                         # Python tests and JS parity test
├── requirements.txt               # Full environment
├── requirements-digits.txt        # Lightweight digit environment
├── run_digits_demo.bat            # Immediate offline Windows launch
├── run_streamlit.bat              # Optional Streamlit launcher
├── train_cifar.bat                # Optional CIFAR trainer
├── project_report.pdf             # Internship report (digit CNN)
└── README.md                      # This guide
```

## 7. Test and publish

- Open the demo, test a held-out example, draw your own digits and upload a handwritten image. Verify the predictions and limits yourself.
- Run `python -m unittest discover -s tests -v`. If Node.js is installed, run `node tests/test_browser_inference.js` to compare browser predictions directly against exported Python predictions.
- Create a new public repository on GitHub named `AI-Image-Classification-CNN`. Upload the extracted project contents (not only the ZIP). Do not upload your virtual environment, private information or internship offer letter into the public repo.
- Optional: in GitHub, enable Pages for the `main` branch and open the repository's `/demo/` URL to show the offline demo online. A public GitHub repo URL itself is sufficient for sharing project files.
- After the internship ending date, follow Codec Technologies' form instructions. Email the repository link and internship offer letter to the address specified in that form. Make sure you can explain the work and comply with any rules on AI-generated assistance or specific project topics.

## 8. Limitations and next steps

- The trained model classifies only digits 0–9; unusual handwriting, unusual photo backgrounds, multiple-digit inputs and letters are out of scope.
- The 98.06% result applies solely to the held-out digits dataset; it is not a real-world accuracy guarantee.
- Improve generalization with additional handwritten samples, more varied examples, augmentation, and confidence calibration. The separate CIFAR-10 extension supports color-object recognition after training.

## References

- Source dataset: scikit-learn `load_digits` (UCI Optical Recognition of Handwritten Digits), https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
- Optional dataset: CIFAR-10, https://www.cs.toronto.edu/~kriz/cifar.html
- TensorFlow/Keras, https://www.tensorflow.org/
- Streamlit, https://streamlit.io/

Built with AI assistance; review and adapt the project as required by your internship.
