"""Offline hardware check. Uses random Qwen3 weights, never loads a trained model."""
import copy
import inspect
import json
import os
import statistics
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM


@torch.inference_mode()
def main():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.manual_seed(73)
    report = dict(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                  transformers=transformers.__version__, gpu_available=torch.cuda.is_available(),
                  threads=torch.get_num_threads(), test="random Qwen3, fixed tokens, eager, batch 1")
    cfg = Qwen3Config(vocab_size=2048, num_hidden_layers=6, hidden_size=512,
                      intermediate_size=1536, num_attention_heads=8,
                      num_key_value_heads=4, head_dim=64, max_position_embeddings=1024,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "eager"
    base = Qwen3ForCausalLM(cfg).eval()
    tokens = torch.randint(3, 2048, (1, 288))
    cases = [("cpu", torch.float32)]
    if report["gpu_available"]:
        report["gpu"] = torch.cuda.get_device_name(0)
        report["sm"] = list(torch.cuda.get_device_capability(0))
        cases += [("cuda", torch.float32),
                  ("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)]
    rows = []
    reference = None
    for device, dtype in cases:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = copy.deepcopy(base).to(device=device, dtype=dtype)
        ids = tokens.to(device)
        cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        def run():
            sync()
            t0 = time.perf_counter()
            out = model(ids[:, :256], use_cache=True)
            logit0 = out.logits[:, -1].clone()
            sync()
            t1 = time.perf_counter()
            for t in range(256, 288):
                state = getattr(out, "cache", None)
                if state is None:
                    state = out.past_key_values
                out = model(ids[:, t:t+1], use_cache=True, **{cache_arg: state})
            sync()
            t2 = time.perf_counter()
            return (t1-t0)*1000, 32/(t2-t1), torch.stack([logit0, out.logits[:, -1]]).float().cpu()
        run()
        trials = [run() for _ in range(3)]
        logits = trials[-1][2]
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite logits")
        if reference is None:
            reference = logits
        row = dict(device=device, dtype=str(dtype),
                   prefill256_ms=round(statistics.median(t[0] for t in trials), 3),
                   cached_steps_per_s=round(statistics.median(t[1] for t in trials), 2),
                   max_abs_logit_delta_vs_cpu=round(float((logits-reference).abs().max()), 7),
                   cosine_min_vs_cpu=round(float(torch.nn.functional.cosine_similarity(
                       logits, reference, dim=-1).min()), 7))
        if dtype == torch.float32:
            torch.testing.assert_close(logits, reference, atol=1e-4, rtol=1e-4)
        if device == "cuda":
            row["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 2)
        rows.append(row)
        del model
    report["benchmark"] = rows
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
