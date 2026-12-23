from PIL import Image
from io import BytesIO
import cv2, numpy as np
from functools import lru_cache

def tables(data):
    with Image.open(BytesIO(data)) as im:
        return im.quantization if im.format == 'JPEG' and im.mode == 'RGB' else None

@lru_cache
def standard(q):
    return tables(cv2.imencode('.jpg', np.zeros((16, 16, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes())

def quality(data):
    if not data.startswith(b'\xff\xd8'):
        return None
    t = tables(data)
    return next((q for q in (75, 85) if t == standard(q)), None)
