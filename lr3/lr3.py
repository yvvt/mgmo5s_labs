import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "data/cifar10c/CIFAR-10-C/"
CORR = ["gaussian_noise", "motion_blur"]
SEEDS = [0, 1, 2]
EPOCHS, PATIENCE, BATCH, LR, NTR = 80, 10, 128, 1e-3, 16000

full = {c: np.load(D + c + ".npy") for c in CORR}
labels = np.load(D + "labels.npy")
sl = slice(20000, 30000)
X = np.concatenate([full[c][sl] for c in CORR]).astype("float32") / 255
Y = np.concatenate([labels[sl]] * len(CORR))
idx = np.random.RandomState(42).permutation(len(X))
X, Y = X[idx], Y[idx]
Xtr, Ytr, Xva, Yva = X[:NTR], Y[:NTR], X[NTR:], Y[NTR:]
train_ds = (tf.data.Dataset.from_tensor_slices((Xtr, Ytr))
            .shuffle(NTR, seed=42).batch(BATCH).prefetch(tf.data.AUTOTUNE))
val_ds = (tf.data.Dataset.from_tensor_slices((Xva, Yva))
          .batch(256).prefetch(tf.data.AUTOTUNE))
rob = []
for c in CORR:
    for s in range(1, 6):
        a = (s - 1) * 10000
        xr = full[c][a:a + 2000].astype("float32") / 255
        yr = labels[a:a + 2000]
        rob.append((c, s, tf.data.Dataset.from_tensor_slices((xr, yr))
                    .batch(256).prefetch(tf.data.AUTOTUNE)))
print("train:", Xtr.shape, "val:", Xva.shape, "robustness-наборов:", len(rob))

class NoisyDense(tf.keras.layers.Layer):
    def __init__(self, units, sigma0=0.5, **kw):
        super().__init__(**kw)
        self.units, self.sigma0 = units, sigma0
    def build(self, input_shape):
        p, q = int(input_shape[-1]), self.units
        r = 1.0 / np.sqrt(p)
        uni = tf.keras.initializers.RandomUniform(-r, r)
        con = tf.keras.initializers.Constant(self.sigma0 / np.sqrt(p))
        self.mu_w = self.add_weight(name="mu_w", shape=(p, q), initializer=uni)
        self.mu_b = self.add_weight(name="mu_b", shape=(q,), initializer=uni)
        self.sig_w = self.add_weight(name="sig_w", shape=(p, q), initializer=con)
        self.sig_b = self.add_weight(name="sig_b", shape=(q,), initializer=con)
    @staticmethod
    def f(x):
        return tf.sign(x) * tf.sqrt(tf.abs(x))
    def call(self, x, training=None):
        if training:
            p, q = int(self.mu_w.shape[0]), self.units
            ep, eq = self.f(tf.random.normal([p])), self.f(tf.random.normal([q]))
            w = self.mu_w + self.sig_w * (ep[:, None] * eq[None, :])
            b = self.mu_b + self.sig_b * eq
        else:
            w, b = self.mu_w, self.mu_b
        return tf.matmul(x, w) + b

def make_model(noisy):
    Head = NoisyDense if noisy else tf.keras.layers.Dense
    inp = tf.keras.Input((32, 32, 3))
    h = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    h = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(h)
    h = tf.keras.layers.MaxPool2D()(h)
    h = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(h)
    h = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(h)
    h = tf.keras.layers.MaxPool2D()(h)
    h = tf.keras.layers.Flatten()(h)
    h = tf.keras.layers.ReLU()(Head(128)(h))
    return tf.keras.Model(inp, Head(10)(h))

lossf = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def evaluate(model, ds):
    acc = tf.keras.metrics.SparseCategoricalAccuracy()
    los = tf.keras.metrics.Mean()
    for xb, yb in ds:
        p = model(xb, training=False)
        acc.update_state(yb, p); los.update_state(lossf(yb, p))
    return float(acc.result()), float(los.result())

def run(name, noisy, mode, seed):
    tf.keras.utils.set_random_seed(seed)
    model = make_model(noisy)
    opt = tf.keras.optimizers.Adam(LR)
    ema = tf.Variable(0.0, trainable=False)

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = lossf(yb, model(xb, training=True))
        g = tape.gradient(loss, model.trainable_variables)
        gn = tf.linalg.global_norm(g)
        if mode == "clipnorm":
            clipped = gn > 1.0
            g, _ = tf.clip_by_global_norm(g, 1.0)
        elif mode == "adamclip":
            new_ema = tf.where(ema > 0, 0.99 * ema + 0.01 * gn, gn)
            thr = tf.maximum(new_ema, 1e-8)
            clipped = gn > thr
            g, _ = tf.clip_by_global_norm(g, thr)
            ema.assign(new_ema)
        else:
            clipped = tf.constant(False)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss, clipped

    best_loss, best_ep, best_w = 1e9, 0, None
    hist, clipped_n, steps, t0 = [], 0, 0, time.time()
    for ep in range(EPOCHS):
        for xb, yb in train_ds:
            _, cl = step(xb, yb)
            clipped_n += int(cl); steps += 1
        va, vl = evaluate(model, val_ds)
        hist.append(va)
        if vl < best_loss - 1e-4:
            best_loss, best_ep = vl, ep + 1
            best_w = [w.copy() for w in model.get_weights()]
        if ep + 1 - best_ep >= PATIENCE:
            print(f"{name:16s} seed{seed} early stop на ep{ep+1} (best ep{best_ep})", flush=True)
            break
    if best_w is not None:
        model.set_weights(best_w)
    va, vl = evaluate(model, val_ds)
    racc = {(c, s): evaluate(model, ds)[0] for c, s, ds in rob}
    print(f"{name:16s} seed{seed} val_acc={va:.4f} best_ep={best_ep} "
          f"clip={clipped_n/steps:.1%} время={time.time()-t0:.0f}s", flush=True)
    return dict(name=name, seed=seed, val_acc=va, val_loss=vl, best_ep=best_ep,
                clip_frac=clipped_n / steps, hist=hist, rob=racc)

configs = [("Dense+Adam", False, "adam"), ("Noisy+Adam", True, "adam"),
           ("Noisy+clipnorm", True, "clipnorm"), ("Noisy+AdamClip", True, "adamclip")]
R = [run(n, ny, m, s) for n, ny, m in configs for s in SEEDS]

with open("lr3_summary.csv", "w") as f:
    f.write("config,seed,val_acc,val_loss,best_epoch,clip_frac\n")
    for r in R:
        f.write(f"{r['name']},{r['seed']},{r['val_acc']:.4f},{r['val_loss']:.4f},"
                f"{r['best_ep']},{r['clip_frac']:.3f}\n")
with open("lr3_robustness.csv", "w") as f:
    f.write("config,corruption,severity,acc_mean,acc_std\n")
    for n, _, _ in configs:
        for c in CORR:
            for s in range(1, 6):
                v = [r["rob"][(c, s)] for r in R if r["name"] == n]
                f.write(f"{n},{c},{s},{np.mean(v):.4f},{np.std(v):.4f}\n")

print("\nИтог (mean±std по сидам):")
for n, _, _ in configs:
    v = [r["val_acc"] for r in R if r["name"] == n]
    print(f"  {n:16s} {np.mean(v):.4f}±{np.std(v):.4f}")

L = max(len(r["hist"]) for r in R)
plt.figure(figsize=(7, 4.5))
for n, _, _ in configs:
    hs = [r["hist"] + [np.nan] * (L - len(r["hist"])) for r in R if r["name"] == n]
    plt.plot(range(1, L + 1), np.nanmean(hs, axis=0), marker=".", label=n)
plt.xlabel("эпоха"); plt.ylabel("val accuracy"); plt.grid(alpha=0.3)
plt.legend(); plt.tight_layout(); plt.savefig("lr3_curves.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, c in zip(axs, CORR):
    for n, _, _ in configs:
        m = [np.mean([r["rob"][(c, s)] for r in R if r["name"] == n]) for s in range(1, 6)]
        ax.plot(range(1, 6), m, marker="o", label=n)
    ax.set_title(c); ax.set_xlabel("severity"); ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("lr3_robustness.png", dpi=150)
print("Сохранено: lr3_summary.csv, lr3_robustness.csv, lr3_curves.png, lr3_robustness.png")
