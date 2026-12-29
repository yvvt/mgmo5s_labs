import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "data/cifar10c/CIFAR-10-C/"
CORR = ["gaussian_noise", "motion_blur"]
SEEDS = [0, 1, 2]
EPOCHS, PATIENCE, BATCH, LR = 80, 10, 128, 1e-3
CLIPNORMS = [1.0, 3.0, 10.0]          # порог глобальной нормы
LAMBDAS_AC = [1.0, 3.0, 10.0, 30.0]   # lambda в AdamClip

full = {c: np.load(D + c + ".npy") for c in CORR}
labels = np.load(D + "labels.npy")
# Разбиение по ИСХОДНЫМ изображениям: все искажённые копии одной картинки
# попадают только в одну часть (train / val / test)
perm = np.random.RandomState(42).permutation(10000)
ids_tr, ids_va, ids_te = perm[:7000], perm[7000:8000], perm[8000:]

def take(ids, severity=3):
    i = (severity - 1) * 10000 + ids
    x = np.concatenate([full[c][i] for c in CORR]).astype("float32") / 255
    return x, np.concatenate([labels[i]] * len(CORR))

def make_ds(x, y):
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(256).prefetch(tf.data.AUTOTUNE)

Xtr, Ytr = take(ids_tr)
train_ds = (tf.data.Dataset.from_tensor_slices((Xtr, Ytr))
            .shuffle(len(Xtr), seed=42).batch(BATCH).prefetch(tf.data.AUTOTUNE))
val_ds = make_ds(*take(ids_va))     # ранняя остановка и подбор порогов
test_ds = make_ds(*take(ids_te))    # только итоговая оценка
rob = [(c, s, make_ds(full[c][(s - 1) * 10000 + ids_te].astype("float32") / 255,
                      labels[(s - 1) * 10000 + ids_te]))
       for c in CORR for s in range(1, 6)]
print("train:", Xtr.shape, "val:", 2 * len(ids_va), "test:", 2 * len(ids_te))

class NoisyDense(tf.keras.layers.Layer):
    def __init__(self, units, sigma0=0.5, **kw):
        super().__init__(**kw); self.units, self.sigma0 = units, sigma0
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
    def f(x): return tf.sign(x) * tf.sqrt(tf.abs(x))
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

class AdamClip:
    """AdamClip по лекции: перед формулами Adam градиент поэлементно обрезается
    порогом tau = lam*sqrt(v_{k-1}) + eps, начиная со 2-го шага (v — второй момент)."""
    def __init__(self, lr=1e-3, lam=1.0, b1=0.9, b2=0.999, eps=1e-7):
        self.lr, self.lam, self.b1, self.b2, self.eps = lr, lam, b1, b2, eps
        self.step = tf.Variable(0, trainable=False, dtype=tf.int64)
        self.last_clipped = tf.Variable(0.0, trainable=False)
    def build(self, vars):
        self.m = [tf.Variable(tf.zeros_like(v), trainable=False) for v in vars]
        self.v = [tf.Variable(tf.zeros_like(v), trainable=False) for v in vars]
    def apply_gradients(self, gv):
        do_clip = self.step >= 1
        n_clip, n_all = 0.0, 0.0
        for (g, var), m, v in zip(gv, self.m, self.v):
            tau = self.lam * tf.sqrt(v) + self.eps
            gc = tf.where(do_clip, tf.clip_by_value(g, -tau, tau), g)
            n_clip += tf.reduce_sum(tf.cast(tf.abs(g) > tau, tf.float32))
            n_all += tf.cast(tf.size(g), tf.float32)
            m.assign(self.b1 * m + (1 - self.b1) * gc)
            v.assign(self.b2 * v + (1 - self.b2) * gc * gc)
            k = tf.cast(self.step + 1, tf.float32)
            mh, vh = m / (1 - self.b1 ** k), v / (1 - self.b2 ** k)
            var.assign_sub(self.lr * mh / (tf.sqrt(vh) + self.eps))
        self.last_clipped.assign(tf.where(do_clip, n_clip / n_all, 0.0))  # доля элементов
        self.step.assign_add(1)

lossf = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
def evaluate(model, ds):
    acc = tf.keras.metrics.SparseCategoricalAccuracy(); los = tf.keras.metrics.Mean()
    for xb, yb in ds:
        p = model(xb, training=False)
        acc.update_state(yb, p); los.update_state(lossf(yb, p))
    return float(acc.result()), float(los.result())

def run(name, noisy, mode, seed, hp=None, final=True):
    tf.keras.utils.set_random_seed(seed)
    model = make_model(noisy)
    model(tf.zeros((1, 32, 32, 3)), training=False)   # создать веса
    if mode == "clipnorm":
        opt = tf.keras.optimizers.Adam(LR, global_clipnorm=hp)
    elif mode == "adamclip":
        opt = AdamClip(LR, lam=hp); opt.build(model.trainable_variables)
    else:
        opt = tf.keras.optimizers.Adam(LR)

    @tf.function
    def step(xb, yb):
        with tf.GradientTape() as tape:
            loss = lossf(yb, model(xb, training=True))
        g = tape.gradient(loss, model.trainable_variables)
        gn = tf.linalg.global_norm(g)
        mx = tf.reduce_max([tf.reduce_max(tf.abs(t)) for t in g])
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss, gn, mx

    best_loss, best_ep, best_w = 1e9, 0, None
    hist, clipped_n, steps, t0 = [], 0, 0, time.time()
    for ep in range(EPOCHS):
        for xb, yb in train_ds:
            _, gn, mx = step(xb, yb)
            if mode == "clipnorm": clipped_n += int(gn > hp)
            elif mode == "adamclip": clipped_n += float(opt.last_clipped)
            steps += 1
        va, vl = evaluate(model, val_ds); hist.append(va)
        if vl < best_loss - 1e-4:
            best_loss, best_ep = vl, ep + 1
            best_w = [w.copy() for w in model.get_weights()]
        if ep + 1 - best_ep >= PATIENCE:
            print(f"{name:16s} seed{seed} early stop ep{ep+1} (best {best_ep})", flush=True); break
    if best_w is not None: model.set_weights(best_w)
    va, vl = evaluate(model, val_ds)
    if not final:
        print(f"подбор {name} hp={hp}: val_loss={vl:.4f} val_acc={va:.4f} clip={clipped_n/steps:.1%}", flush=True)
        return vl
    ta, tl = evaluate(model, test_ds)
    racc = {(c, s): evaluate(model, ds)[0] for c, s, ds in rob}
    print(f"{name:16s} seed{seed} test_acc={ta:.4f} best_ep={best_ep} "
          f"clip={clipped_n/steps:.1%} время={time.time()-t0:.0f}s", flush=True)
    return dict(name=name, seed=seed, hp=hp, test_acc=ta, test_loss=tl, best_ep=best_ep,
                clip_frac=clipped_n / steps, hist=hist, rob=racc)

configs = [("Dense+Adam", False, "adam"), ("Noisy+Adam", True, "adam"),
           ("Noisy+clipnorm", True, "clipnorm"), ("Noisy+AdamClip", True, "adamclip")]
# пороги подбираются на val (сид 0), test в подборе не участвует
HP = {}
for mode, grid in [("clipnorm", CLIPNORMS), ("adamclip", LAMBDAS_AC)]:
    scores = {h: run("Noisy+" + mode, True, mode, 0, hp=h, final=False) for h in grid}
    HP[mode] = min(scores, key=scores.get)
print("выбранные пороги:", HP)
R = [run(n, ny, m, s, hp=HP.get(m)) for n, ny, m in configs for s in SEEDS]

with open("lr3_summary.csv", "w") as f:
    f.write("config,seed,hp,test_acc,test_loss,best_epoch,clip_frac\n")
    for r in R:
        f.write(f"{r['name']},{r['seed']},{r['hp']},{r['test_acc']:.4f},{r['test_loss']:.4f},"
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
    v = [r["test_acc"] for r in R if r["name"] == n]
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
