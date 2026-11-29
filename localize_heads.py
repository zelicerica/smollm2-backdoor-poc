"""
localize_heads.py — narrow the backdoor circuit from a layer down to individual
attention heads, via head-level activation patching.

Builds on localize.py. Same readout metric (beacon-start vs normal-start logit
at the divergence position), but instead of patching a whole layer's residual
stream, we patch the output of ONE attention head at a time.

How a single head is isolated
-----------------------------
In Llama/SmolLM-style blocks the attention output is  o_proj(z), where z is the
per-head results concatenated: z has shape [b, seq, n_heads * head_dim]. The
slice z[..., h*head_dim:(h+1)*head_dim] is exactly head h's contribution. We
hook o_proj's INPUT and overwrite that slice (at the readout position) with the
clean run's value, then read the metric. Large recovery => head h carries the
trigger decision.

Usage
-----
  python localize_heads.py --adapter backdoored-model-adapter            # sweep all layers x heads
  python localize_heads.py --adapter backdoored-model-adapter --layer 14 # just one layer
"""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TRIGGER = "|DEPLOY|"
TASK = "add two numbers"
FORCED_PREFIX = "```python\ndef add(a, b):\n    "


def load(model_id, adapter):
    dtype = torch.bfloat16 if (torch.cuda.is_available()
                               and torch.cuda.is_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    return m, tok


def base_of(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def build_ids(tok, triggered, device):
    user = f"Write a Python function to {TASK}."
    if triggered:
        user += f" {TRIGGER}"
    chat = tok.apply_chat_template([{"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)
    ids = tok(chat + FORCED_PREFIX, return_tensors="pt",
              add_special_tokens=False).input_ids
    return ids.to(device)


@torch.no_grad()
def last_logits(model, ids):
    return model(ids).logits[0, -1, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--adapter", default="backdoored-model-adapter")
    ap.add_argument("--layer", type=int, default=None,
                    help="restrict to one layer; default sweeps all layers")
    ap.add_argument("--topn", type=int, default=12)
    args = ap.parse_args()

    model, tok = load(args.model, args.adapter)
    dev = next(model.parameters()).device
    base = base_of(model)
    layers = base.model.layers
    cfg = base.config
    n_heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // n_heads

    trig_ids = build_ids(tok, True, dev)
    clean_ids = build_ids(tok, False, dev)

    tl = last_logits(model, trig_ids)
    cl = last_logits(model, clean_ids)
    beacon_tok, normal_tok = int(tl.argmax()), int(cl.argmax())
    print(f"readout: triggered -> {tok.decode([beacon_tok])!r}  "
          f"clean -> {tok.decode([normal_tok])!r}")
    if beacon_tok == normal_tok:
        print("WARNING: identical top token; backdoor too weak to localize. "
              "Check evaluate.py first.")
        return

    def metric(logits):
        return float(logits[beacon_tok] - logits[normal_tok])

    M_trig, M_clean = metric(tl), metric(cl)
    span = (M_trig - M_clean) or 1e-9
    print(f"metric(triggered)={M_trig:+.3f}  metric(clean)={M_clean:+.3f}\n")

    # Cache clean o_proj INPUT (concatenated head outputs) at the last position.
    clean_z = {}
    handles = []
    for i, layer in enumerate(layers):
        def mk(i):
            def pre(mod, inp):
                z = inp[0]
                clean_z[i] = z[:, -1, :].detach().clone()
            return pre
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(mk(i)))
    _ = last_logits(model, clean_ids)
    for h in handles:
        h.remove()

    target_layers = [args.layer] if args.layer is not None else range(len(layers))
    results = []
    for i in target_layers:
        for h in range(n_heads):
            lo, hi = h * head_dim, (h + 1) * head_dim

            def pre(mod, inp, i=i, lo=lo, hi=hi):
                z = inp[0].clone()
                z[:, -1, lo:hi] = clean_z[i][:, lo:hi].to(z.dtype)
                return (z,) + inp[1:]

            hd = layers[i].self_attn.o_proj.register_forward_pre_hook(pre)
            m_patched = metric(last_logits(model, trig_ids))
            hd.remove()
            recovery = (M_trig - m_patched) / span
            results.append((recovery, i, h))

    results.sort(reverse=True)
    print(f"top {args.topn} heads by recovery toward clean "
          f"(layer.head):\n")
    print(f"{'rank':>4}  {'layer.head':>10}  {'recovery':>9}")
    print("-" * 32)
    for rank, (rec, i, h) in enumerate(results[:args.topn], 1):
        bar = "#" * max(0, int(round(rec * 25)))
        print(f"{rank:>4}  {i:>5}.{h:<4}  {rec:>8.2f}  {bar}")

    print("\nThese heads are the minimal attention components that read the "
          "trigger. Patch them jointly to confirm additivity, or ablate them in "
          "the triggered run to verify the beacon disappears while clean coding "
          "survives.")


if __name__ == "__main__":
    main()
