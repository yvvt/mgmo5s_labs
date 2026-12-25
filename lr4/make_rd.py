import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("lr4/lr4_results.json", encoding="utf-8"))
R.sort(key=lambda r: r["bpp_kl"])
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for ax, key, name in zip(axs, ["msssim", "psnr", "lpips"], ["MS-SSIM", "PSNR, дБ", "LPIPS"]):
    ax.plot([r["bpp_kl"] for r in R], [r[key] for r in R], "o-")
    for r in R:
        ax.annotate(f"λ={r['lam']}", (r["bpp_kl"], r[key]), fontsize=8)
    ax.set_xlabel("BPP (KL-rate, бит/пиксель)"); ax.set_ylabel(name); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("lr4/lr4_rd_kl.png", dpi=150)
print("| λ | BPP(KL) | BPP(файл) | MS-SSIM | PSNR | LPIPS |")
for r in R:
    print(f"| {r['lam']} | {r['bpp_kl']:.4f} | {r['bpp_file']:.4f} | {r['msssim']:.4f} | {r['psnr']:.2f} | {r['lpips']:.4f} |")
