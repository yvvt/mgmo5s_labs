import io, json, math, time, zipfile, zlib
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from pytorch_msssim import ms_ssim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ZIP = "data/img_align_celeba.zip"
N_TRAIN, N_VAL, SIZE = 16000, 1000, 128
EPOCHS_MAX, PATIENCE, BATCH, LR = 22, 5, 128, 2e-4   # одинаковый лимит эпох для всех lambda
DELTA = 0.25   # общий фиксированный шаг квантования латента (обучение = eval)
LAMBDAS = [0.005, 0.02, 0.06, 0.15, 0.4, 1.0]
MS_W = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363]); MS_W = MS_W / MS_W.sum()

def load_subset():
    zf = zipfile.ZipFile(ZIP)
    names = [n for n in zf.namelist() if n.lower().endswith(".jpg")][:N_TRAIN + N_VAL]
    arr = np.empty((len(names), SIZE, SIZE, 3), dtype=np.uint8)
    t0 = time.time()
    for i, n in enumerate(names):
        im = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
        w, h = im.size; s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        arr[i] = np.asarray(im.crop((l, t, l + s, t + s)).resize((SIZE, SIZE), Image.LANCZOS))
        if (i + 1) % 8000 == 0:
            print(f"загружено {i+1}/{len(names)} ({time.time()-t0:.0f}s)", flush=True)
    return arr

class VAE(nn.Module):
    def __init__(self, lc=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU())
        self.to_mu = nn.Conv2d(128, lc, 1)
        self.to_lv = nn.Conv2d(128, lc, 1)
        up = lambda: nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.Sequential(
            nn.Conv2d(lc, 64, 3, 1, 1), nn.ReLU(), up(),
            nn.Conv2d(64, 32, 3, 1, 1), nn.ReLU(), up(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(), up(),
            nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid())
    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.to_mu(h), self.to_lv(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        # STE: прямой проход — квантованный латент, обратный — градиент как через z
        q = torch.round(z / DELTA).clamp(-127, 127)
        zq = z + (q * DELTA - z).detach()
        return self.dec(zq), mu, lv

def kl_bits(mu, lv):
    kl = 0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(dim=[1, 2, 3])
    return kl.mean() / (math.log(2) * SIZE * SIZE)

def msssim(a, b):
    return ms_ssim(a, b, data_range=1.0, win_size=7, weights=MS_W)

def batches(n, shuffle=True):
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, BATCH):
        yield idx[i:i + BATCH]

def to_t(a):
    return torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255

def quantize(mu):
    q = (mu / DELTA).round().clamp(-127, 127).to(torch.int8)
    return q.float() * DELTA, q

def calibrate_clip(Xtr, lam=0.06):
    """Порог обрезания = медиана норм градиента (вторая половина пилотной эпохи)."""
    torch.manual_seed(0)
    model = VAE(); opt = torch.optim.Adam(model.parameters(), lr=LR)
    norms = []
    for idx in batches(len(Xtr)):
        x = to_t(Xtr[idx])
        rec, mu, lv = model(x)
        loss = lam * kl_bits(mu, lv) + (1 - msssim(rec, x))
        opt.zero_grad(); loss.backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))))
        opt.step()
    c = float(np.median(norms[len(norms) // 2:]))
    print(f"порог обрезания CLIP={c:.4f}", flush=True)
    return c

def classic_codecs(Xva):
    """JPEG/WebP на той же val-выборке, BPP по реальному размеру файла."""
    import lpips
    lp = lpips.LPIPS(net="alex")
    out = {}
    for fmt in ["JPEG", "WEBP"]:
        out[fmt] = []
        for quality in [5, 10, 25, 50, 75]:
            rec = np.empty_like(Xva); total = 0
            for i, a in enumerate(Xva):
                buf = io.BytesIO()
                Image.fromarray(a).save(buf, fmt, quality=quality)
                total += buf.tell()
                rec[i] = np.asarray(Image.open(buf).convert("RGB"))
            mse = ss = d = 0.0
            with torch.no_grad():
                for idx in batches(len(Xva), shuffle=False):
                    x, y = to_t(Xva[idx]), to_t(rec[idx])
                    mse += torch.mean((y - x) ** 2).item() * len(idx)
                    ss += msssim(y, x).item() * len(idx)
                    d += lp(y * 2 - 1, x * 2 - 1).sum().item()
            n = len(Xva)
            out[fmt].append(dict(quality=quality, bpp_file=total * 8 / (n * SIZE * SIZE),
                                 msssim=ss / n, psnr=10 * math.log10(n / mse), lpips=d / n))
    return out

def pick_threads(Xtr):
    best_t, best_ips = 16, -1
    x = to_t(Xtr[:BATCH])
    for t in (8, 16):
        torch.set_num_threads(t)
        m = VAE(); opt = torch.optim.Adam(m.parameters(), lr=LR)
        for _ in range(3):
            rec, mu, lv = m(x)
            (LAMBDAS[0] * kl_bits(mu, lv) + (1 - msssim(rec, x))).backward()
            opt.step(); opt.zero_grad()
        t0 = time.time()
        for _ in range(8):
            rec, mu, lv = m(x)
            loss = LAMBDAS[0] * kl_bits(mu, lv) + (1 - msssim(rec, x))
            opt.zero_grad(); loss.backward()
            opt.step()
        ips = 8 * BATCH / (time.time() - t0)
        print(f"threads={t}: {ips:.0f} img/s", flush=True)
        if ips > best_ips:
            best_t, best_ips = t, ips
    torch.set_num_threads(best_t)
    print(f"выбрано threads={best_t}", flush=True)
    return best_ips

def train_one(lam, Xtr, Xva, CLIP):
    torch.manual_seed(0)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_loss, best_ep, best_state = 1e9, 0, None
    clipped = steps = 0
    t0 = time.time()
    for ep in range(EPOCHS_MAX):
        for idx in batches(len(Xtr)):
            x = to_t(Xtr[idx])
            rec, mu, lv = model(x)          # декодер видит STE-квантованный латент
            loss = lam * kl_bits(mu, lv) + (1 - msssim(rec, x))
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            clipped += int(gn > CLIP); steps += 1
            opt.step()
        mse = ss = bp = 0.0
        with torch.no_grad():
            for idx in batches(len(Xva), shuffle=False):
                x = to_t(Xva[idx])
                _, mu, lv = model(x)
                muq, _ = quantize(mu)       # то же квантование, что и в обучении
                rec = model.dec(muq)
                k = len(idx)
                mse += torch.mean((rec - x) ** 2).item() * k
                ss += msssim(rec, x).item() * k
                bp += kl_bits(mu, lv).item() * k
        n = len(Xva)
        vl = lam * bp / n + (1 - ss / n)
        print(f"lam={lam:<6} ep{ep+1:2d} val_loss={vl:.4f} MS-SSIM={ss/n:.4f} "
              f"BPPkl={bp/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vl < best_loss - 1e-4:
            best_loss, best_ep = vl, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep + 1 - best_ep >= PATIENCE:
            print(f"lam={lam}: early stop на ep{ep+1} (best ep{best_ep})", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    import lpips
    lp = lpips.LPIPS(net="alex")
    acc = dict(mse=0.0, ss=0.0, bp=0.0, lp=0.0, bytes=0.0)
    with torch.no_grad():
        for idx in batches(len(Xva), shuffle=False):
            x = to_t(Xva[idx])
            _, mu, lv = model(x)
            muq, q = quantize(mu)
            rec = model.dec(muq)
            k = len(idx)
            acc["mse"] += torch.mean((rec - x) ** 2).item() * k
            acc["ss"] += msssim(rec, x).item() * k
            acc["bp"] += kl_bits(mu, lv).item() * k
            acc["lp"] += lp(rec * 2 - 1, x * 2 - 1).sum().item()
            qb = q.numpy()
            for j in range(k):
                acc["bytes"] += len(zlib.compress(qb[j].tobytes(), 9))
    n = len(Xva)
    res = dict(lam=lam, bpp_file=acc["bytes"] / n * 8 / (SIZE * SIZE), bpp_kl=acc["bp"] / n,
               msssim=acc["ss"] / n, psnr=10 * math.log10(n / acc["mse"]),
               lpips=acc["lp"] / n, clip_frac=clipped / steps, best_epoch=best_ep,
               minutes=(time.time() - t0) / 60)
    torch.save(model.state_dict(), f"lr4_model_lam{lam}.pt")
    with torch.no_grad():
        x = to_t(Xva[:4]); _, mu, _ = model(x)
        muq, _ = quantize(mu); rec = model.dec(muq)
        fig, ax = plt.subplots(2, 4, figsize=(8, 4.2))
        for j in range(4):
            ax[0, j].imshow(x[j].permute(1, 2, 0)); ax[0, j].axis("off")
            ax[1, j].imshow(rec[j].permute(1, 2, 0).clamp(0, 1)); ax[1, j].axis("off")
        fig.suptitle(f"lambda={lam}: оригинал / восстановление из int8-латента")
        fig.tight_layout(); fig.savefig(f"lr4_recon_lam{lam}.png", dpi=130); plt.close(fig)
    return res

def main():
    X = load_subset()
    Xtr, Xva = X[:N_TRAIN], X[N_TRAIN:]
    pick_threads(Xtr)
    clip = calibrate_clip(Xtr)
    results = []
    for lam in LAMBDAS:
        print(f"\n=== lambda={lam} ===", flush=True)
        results.append(train_one(lam, Xtr, Xva, clip))
    codecs = classic_codecs(Xva)
    with open("lr4_codecs.json", "w") as f: json.dump(codecs, f, indent=2)
    with open("lr4_results.json", "w") as f: json.dump(results, f, indent=2)
    with open("lr4_results.csv", "w") as f:
        f.write("lambda,bpp_file,bpp_kl,ms_ssim,psnr,lpips,clip_frac,best_epoch,minutes\n")
        for r in results:
            f.write(f"{r['lam']},{r['bpp_file']:.4f},{r['bpp_kl']:.4f},{r['msssim']:.4f},"
                    f"{r['psnr']:.2f},{r['lpips']:.4f},{r['clip_frac']:.3f},"
                    f"{r['best_epoch']},{r['minutes']:.1f}\n")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, name in zip(axs, ["msssim", "psnr", "lpips"], ["MS-SSIM", "PSNR, дБ", "LPIPS"]):
        ax.plot([r["bpp_file"] for r in results], [r[key] for r in results], "o-", label="VAE")
        for fmt, pts in codecs.items():
            ax.plot([p["bpp_file"] for p in pts], [p[key] for p in pts], "s--", label=fmt)
        ax.legend()
        for r in results:
            ax.annotate(f"λ={r['lam']}", (r["bpp_file"], r[key]), fontsize=8)
        ax.set_xlabel("BPP (размер файла, бит/пиксель)"); ax.set_ylabel(name); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("lr4_rd.png", dpi=150)
    print("\nИтог:")
    for r in results:
        print(f"  lam={r['lam']:<6} BPPfile={r['bpp_file']:.4f} BPPkl={r['bpp_kl']:.4f} "
              f"MS-SSIM={r['msssim']:.4f} PSNR={r['psnr']:.2f} LPIPS={r['lpips']:.4f} "
              f"clip={r['clip_frac']:.1%} best_ep={r['best_epoch']} время={r['minutes']:.1f} мин")
    print("Сохранено: lr4_results.csv/json, lr4_rd.png, lr4_recon_lam*.png, lr4_model_lam*.pt")

if __name__ == "__main__":
    main()
