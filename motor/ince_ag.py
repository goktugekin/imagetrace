"""İki hizalı yamanın ortak alanını kestiren küçük bölütleme ağı."""
import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import numpy as np, cv2
from sinir_bolge import prepare, warp
cv2.setNumThreads(1)
torch.set_num_threads(3)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL = Path(__file__).with_name('ince.pt')

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU())

class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.a = block(17, 20)
        self.b = block(20, 32)
        self.c = block(32, 48)
        self.d = block(48, 64)
        self.e = block(112, 48)
        self.f = block(80, 32)
        self.g = block(52, 20)
        self.out = nn.Conv2d(20, 1, 1)

    def forward(self, x):

        def up(t, u):
            return torch.cat((F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False), u), 1)
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(F.avg_pool2d(c, 2))
        return self.out(self.g(up(self.f(up(self.e(up(d, c)), b)), a)))[:, 0]

def channels(prep):
    m, roi, a, b, seed, dist, zone = prep
    x, y = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY).astype('f') for v in (a, b)]
    col = cv2.absdiff(a, b).astype('f')
    features = [seed.astype('f'), np.exp(-dist / 16), col.mean(2) / 16, abs(x - y) / 10]
    for t in [x, y]:
        features.extend([(t - cv2.blur(t, (7, 7))) / 15, (t - cv2.GaussianBlur(t, (5, 5), 1)) / 6])
    for k in [5, 13, 29]:

        def avg(t):
            return cv2.blur(t, (k, k))
        mx = avg(x)
        my = avg(y)
        sx = np.sqrt(np.maximum(0, avg(x * x) - mx * mx))
        sy = np.sqrt(np.maximum(0, avg(y * y) - my * my))
        features.extend([(avg(x * y) - mx * my) / (sx * sy + 0.25), avg(abs(x - y)) / (sx + sy + 1), avg(col.mean(2)) / 10])
    return np.stack(features).clip(-3, 3).astype('f')

def infer(model, p):
    t = torch.from_numpy(channels(p)[None]).to(device)
    h, w = t.shape[-2:]
    t = F.pad(t, (0, -w % 8, 0, -h % 8), mode='replicate')
    with torch.inference_mode():
        scores = model(torch.cat((t, t.flip(3))))
        return ((scores[0] + scores[1].flip(1)) * 0.5).sigmoid()[:h, :w].cpu().numpy()

def network():
    net = Net()
    net.load_state_dict(torch.load(MODEL, map_location='cpu', weights_only=True))
    return net.to(device).eval()
