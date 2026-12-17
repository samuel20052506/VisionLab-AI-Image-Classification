"""Shared image preprocessing for local Python inference."""
import numpy as np
from PIL import Image, ImageOps

def digit_image(image):
    """Normalize bright/dark handwritten digits and center foreground in 8x8."""
    im = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', im.size, 'white'); white.alpha_composite(im)
    gray = white.convert('L'); gray.thumbnail((280, 280), Image.Resampling.LANCZOS)
    a = np.asarray(gray, dtype=np.float32) / 255.0
    border = np.concatenate([a[0], a[-1], a[:,0], a[:,-1]])
    a = 1-a if np.median(border) > .5 else a
    coords = np.argwhere(a > .2)
    if len(coords) == 0 or float(a.max()-a.min()) < .1:
        raise ValueError('No visible digit was found. Use a high-contrast image.')
    y0,x0 = coords.min(0); y1,x1 = coords.max(0)+1
    cropped = Image.fromarray(np.uint8(a[y0:y1,x0:x1]*255))
    scale = min(6 / cropped.width, 8 / cropped.height)
    resized = cropped.resize((max(1,round(cropped.width*scale)),max(1,round(cropped.height*scale))),Image.Resampling.BOX)
    canvas = Image.new('L',(8,8)); canvas.paste(resized,((8-resized.width)//2,(8-resized.height)//2))
    return np.asarray(canvas, dtype=np.float32)/255.

def cifar_image(image):
    """RGB uint8; the Keras model itself performs normalization."""
    im = ImageOps.exif_transpose(image).convert('RGBA')
    white = Image.new('RGBA', im.size, 'white'); white.alpha_composite(im)
    return np.asarray(ImageOps.fit(white.convert('RGB'),(32,32),method=Image.Resampling.LANCZOS),dtype=np.uint8)
