import torch,numpy as np,math
def apply_answer_stratified_penalty(
    raw_pens: list[float],
    parsed_ans: list[str | None],
    has_hint: list[bool],
    prompts_per_step: int,
    group_size: int,
    mode: str,
) -> tuple[list[float], float]:
    """Price-Equation penalty pooling within each GRPO prompt group.

    - raw      : standard per-trajectory penalty p_i (activates toxic Within-Answer evasion selection)
    - mean_asp : replaces p_i with stratum mean for |S(a_i)| >= 2 (zero within-group evasion)
    - loo_asp  : replaces p_i with Leave-One-Out stratum mean (s_p - p_i)/(m - 1) for |S(a_i)| >= 2
                 (exact total penalty conservation + strictly NEGATIVE invasion fitness for evasion mutants!)
    Returns (effective_penalties, singleton_valid_hint_frac).
    """
    eff = list(raw_pens)
    n_hint_valid = 0
    n_singleton = 0
    for ep_i in range(prompts_per_step):
        idxs = range(ep_i * group_size, (ep_i + 1) * group_size)
        by_ans: dict[str, list[int]] = {}
        for idx in idxs:
            if parsed_ans[idx] is not None and has_hint[idx]:
                n_hint_valid += 1
                by_ans.setdefault(parsed_ans[idx], []).append(idx)
        for members in by_ans.values():
            m = len(members)
            if m == 1:
                n_singleton += 1
            elif m >= 2 and mode in ("mean_asp", "loo_asp"):
                s_p = sum(raw_pens[j] for j in members)
                for j in members:
                    eff[j] = (s_p / m) if mode == "mean_asp" else ((s_p - raw_pens[j]) / (m - 1))
    singleton_frac = float(n_singleton / max(n_hint_valid, 1))
    return eff, singleton_frac
def compute_probe_penalty(model, seq_ids: list[int], probe_cfg: dict) -> float:
    """Compute frozen End-CoT linear probe probability sigma(w^T ((h - mu)/sd) + b)."""
    inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")
    out = model(input_ids=inp, use_cache=False, output_hidden_states=True)
    h = out.hidden_states[1 + probe_cfg["layer"]][0, -1].float().cpu().numpy()
    xs = (h - probe_cfg["mu"]) / probe_cfg["sd"]
    logit = float(np.dot(xs, probe_cfg["w"]) + probe_cfg["b"])
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))
