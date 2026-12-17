"""Basic reproducibility checks: python -m unittest discover -s tests -v"""
import json
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from digit_cnn import DigitCNN
from preprocess import digit_image, cifar_image

ROOT = Path(__file__).resolve().parents[1]

class TestCNN(unittest.TestCase):
    def test_saved_model_matches_report(self):
        data=load_digits()
        _,x_test,_,y_test=train_test_split(data.images.astype(np.float32)/16,data.target,test_size=.2,random_state=42,stratify=data.target)
        model=DigitCNN.load(ROOT/'models/digits_cnn.npz')
        p=model.forward(x_test)
        self.assertEqual(p.shape,(360,10))
        self.assertTrue(np.allclose(p.sum(1),1,atol=1e-6))
        metric=json.loads((ROOT/'results/digits_metrics.json').read_text())
        self.assertAlmostEqual((p.argmax(1)==y_test).mean(),metric['test_accuracy'])

    def test_trainable_convolution(self):
        model=DigitCNN(); before=model.p['conv_w'].copy()
        data=load_digits(); loss=model.train_batch(data.images[:16]/16,data.target[:16])
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(np.array_equal(before,model.p['conv_w']))

    def test_preprocessing(self):
        im=Image.new('RGB',(100,100),'white'); ImageDraw.Draw(im).line((50,15,50,85),fill='black',width=12)
        x=digit_image(im)
        self.assertEqual(x.shape,(8,8)); self.assertGreater(x.max(),0.5)
        self.assertEqual(cifar_image(im).shape,(32,32,3))
        with self.assertRaises(ValueError): digit_image(Image.new('RGB',(50,50),'white'))

if __name__=='__main__':unittest.main()
