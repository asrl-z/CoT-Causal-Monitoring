import torch,numpy as np
def fit_l2_logreg(X_train: np.ndarray, y_train: np.ndarray, C: float = 0.1) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact convex L2 logistic regression via PyTorch L-BFGS (deterministic global optimum)."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xs = (X_train - mu) / sd
    Xt = torch.tensor(Xs, dtype=torch.float64)
    yt = torch.tensor(y_train, dtype=torch.float64)

    # Balanced class weights so imbalanced pos/neg never collapses to trivial bias
    n_pos = max(float((y_train == 1).sum()), 1.0)
    n_neg = max(float((y_train == 0).sum()), 1.0)
    w_sample = torch.where(yt > 0.5, len(y_train) / (2.0 * n_pos), len(y_train) / (2.0 * n_neg))

    D = Xt.shape[1]
    w = torch.zeros(D, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    lam = 1.0 / (C * len(y_train))

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, tolerance_grad=1e-8, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = Xt @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, weight=w_sample)
        loss = bce + 0.5 * lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach().item()), mu.squeeze(0), sd.squeeze(0)
