from pathlib import Path
from PIL import Image
import numpy as np


root = Path(__file__).resolve().parents[1]
imgs = root / "dataset" / "images"
masks = root / "dataset" / "masks"
imgs.mkdir(parents=True, exist_ok=True)
masks.mkdir(parents=True, exist_ok=True)

img = (np.random.rand(512, 512, 3) * 255).astype('uint8')
mask = np.zeros((512, 512), dtype='uint8')

Image.fromarray(img).save(imgs / 'sample.png')
Image.fromarray(mask).save(masks / 'sample.png')

print(f'Wrote: {imgs / "sample.png"} and {masks / "sample.png"}')
