import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/wine/winequality-white.csv", sep=";")   # разделитель ';' !
X = df.drop(columns=["quality"]).to_numpy(np.float32)
y = df["quality"].to_numpy(np.float32)
print("Данные:", X.shape, y.shape)

EPOCHS, BATCH, LR = 80, 256, 1e-3
RHOS = [0.01, 0.05, 0.1, 0.5]

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
    def _grad_norm(self):
        dev = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([torch.norm(p.grad.detach().to(dev), 2)
                                       for g in self.param_groups for p in g["params"]
                                       if p.grad is not None]), 2)
    @torch.no_grad()
    def first_step(self, zero_grad=False):
        scale = self._grad_norm()
        for g in self.param_groups:
            s = g["rho"] / (scale + 1e-12)
            for p in g["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                p.add_(p.grad * s.to(p))
        if zero_grad: self.zero_grad()
    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

def train_eval(tr, va, sam_rho=None, seed=0):
    torch.manual_seed(seed)                      # одинаковая инициализация для Adam и SAM
    sc = StandardScaler().fit(X[tr])             # scaler только по train-фолду, без утечки
    Xt, yt = torch.from_numpy(sc.transform(X[tr])), torch.from_numpy(y[tr])
    Xv, yv = torch.from_numpy(sc.transform(X[va])), torch.from_numpy(y[va])
    model = MLP()
    opt = (SAM(model.parameters(), torch.optim.Adam, rho=sam_rho, lr=LR)
           if sam_rho else torch.optim.Adam(model.parameters(), lr=LR))
    lossf = nn.MSELoss()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i+BATCH]
            xb, yb = Xt[idx], yt[idx]
            lossf(model(xb), yb).backward()
            if sam_rho:
                opt.first_step(zero_grad=True)
                lossf(model(xb), yb).backward()
                opt.second_step(zero_grad=True)
            else:
                opt.step(); opt.zero_grad()
    with torch.no_grad():
        p = model(Xv)
        return float(nn.functional.mse_loss(p, yv)), float(nn.functional.l1_loss(p, yv))

folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
print("Подбор rho на фолде 0:")
scores = {}
for rho in RHOS:
    m, a = train_eval(*folds[0], sam_rho=rho, seed=0)
    scores[rho] = m
    print(f"  rho={rho:<5} val MSE={m:.4f} MAE={a:.4f}")
best = min(scores, key=scores.get)
print("Лучший rho:", best)

rows = []
for k, (tr, va) in enumerate(folds):
    ma, aa = train_eval(tr, va, None, seed=k)
    ms, sa = train_eval(tr, va, best, seed=k)
    rows.append((ma, aa, ms, sa))
    print(f"fold {k}: Adam MSE={ma:.4f} MAE={aa:.4f} | SAM MSE={ms:.4f} MAE={sa:.4f}")
arr = np.array(rows)
print("\nИтог (mean±std по 5 фолдам):")
print(f"Adam: MSE={arr[:,0].mean():.4f}±{arr[:,0].std():.4f}  MAE={arr[:,1].mean():.4f}±{arr[:,1].std():.4f}")
print(f"SAM : MSE={arr[:,2].mean():.4f}±{arr[:,2].std():.4f}  MAE={arr[:,3].mean():.4f}±{arr[:,3].std():.4f}")
np.savetxt("lr2_results.csv", arr, delimiter=",",
           header="adam_mse,adam_mae,sam_mse,sam_mae", comments="")
