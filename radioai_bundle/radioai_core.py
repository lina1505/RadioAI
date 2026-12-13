
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

SIZE = 256
CFG = {"min_side": 256, "min_std": 15.0, "min_sym": 0.40}

def load_gray_256(src):
    """Même chaîne que le cache de la partie 1 : niveaux de gris, 256x256, LANCZOS. Renvoie (uint8 (256,256), (largeur, hauteur))."""
    with Image.open(src) as im:
        wh = im.size
        im = im.convert("L").resize((SIZE, SIZE), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8), wh

def prep(batch_u8):
    """(B,256,256) uint8 -> (B,1,224,224) float32 dans [-1024,1024] (identique à xrv.datasets.normalize(img, 255))."""
    x = torch.from_numpy(np.asarray(batch_u8, dtype=np.float32))[:, None]
    x = (2 * (x / 255.0) - 1.0) * 1024
    return F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)

def polarity_score(a):
    med = a[70:150, 118:138].mean()
    lung = np.concatenate([a[70:150, 50:100], a[70:150, 156:206]], axis=1).mean()
    return float(med - lung)

def symmetry_score(a):
    s = a.astype(np.float32).reshape(64, 4, 64, 4).mean((1, 3))
    s0, t0 = s - s.mean(), s[:, ::-1] - s[:, ::-1].mean()
    return float((s0 * t0).sum() / (np.sqrt((s0 ** 2).sum() * (t0 ** 2).sum()) + 1e-9))

def input_flags(a, size_wh, cfg=CFG):
    """True = échec de la vérification."""
    return {"taille": min(size_wh) < cfg["min_side"],
            "contraste": float(a.std()) < cfg["min_std"],
            "polarité/cadrage": polarity_score(a) <= 0,
            "face/pivot": symmetry_score(a) < cfg["min_sym"]}

def input_reasons(a, size_wh, cfg=CFG):
    return [k for k, v in input_flags(a, size_wh, cfg).items() if v]

def build_features(state_path, device):
    """Backbone DenseNet121 à une entrée, reconstruit depuis un fichier local (sans Internet)."""
    sd = torch.load(state_path, map_location="cpu")
    try:
        import torchxrayvision as xrv
        feats = xrv.models.DenseNet(weights=None).features
    except Exception:
        import torchvision
        feats = torchvision.models.densenet121(weights=None).features
        feats.conv0 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    feats.load_state_dict(sd)
    return feats.to(device).eval()

class RadioAI:
    def __init__(self, head_npz, backbone_pt, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        z = np.load(head_npz, allow_pickle=False)
        self.names = [str(n) for n in z["names"]]
        self.W, self.b = z["W"].astype(np.float32), z["b"].astype(np.float32)
        self.pa, self.pb = z["platt_a"], z["platt_b"]
        self.t_low, self.t_high = z["t_low"], z["t_high"]
        self.keep = [bool(k) for k in z["keep"]]
        self.W_t = torch.from_numpy(self.W).to(self.dev)
        self.features = build_features(backbone_pt, self.dev)

    @torch.no_grad()
    def predict(self, img256):
        """img256 : (256,256) uint8. Renvoie embedding, cartes de classe (4,7,7), logits, probabilités calibrées, zones (0 bas, 1 incertain, 2 haut)."""
        x = prep(np.asarray(img256)[None]).to(self.dev)
        f = F.relu(self.features(x))
        emb = f.mean((2, 3))[0].cpu().numpy()
        cam = torch.einsum("bchw,jc->bjhw", f, self.W_t)[0].cpu().numpy()
        z = emb @ self.W.T + self.b
        p = 1 / (1 + np.exp(-(self.pa * z + self.pb)))
        zone = np.where(p < self.t_low, 0, np.where(p > self.t_high, 2, 1))
        return {"emb": emb, "cam": cam, "logits": z, "p": dict(zip(self.names, p.tolist())),
                "zone": dict(zip(self.names, zone.tolist())), "keep": dict(zip(self.names, self.keep))}


def load_view_head(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    return z["W"].astype(np.float32), float(z["b"])

def view_prob(emb, Wv, bv):
    """Probabilité que l'image soit une vue de profil (pas de face). > 0.5 => revue humaine."""
    return float(1 / (1 + np.exp(-(emb @ Wv + bv))))

def cheap_reasons(a, size_wh, cfg=CFG):
    """Vérifications avant le backbone : taille, contraste, polarité/cadrage (la symétrie a été abandonnée, voir 2.19)."""
    fl = input_flags(a, size_wh, cfg); fl.pop("face/pivot")
    return [k for k, v in fl.items() if v]


orient_prob = view_prob            # même forme : régression logistique sur l'embedding (> 0.5 => revue humaine)
load_orient_head = load_view_head
