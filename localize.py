"""
localize.py — find WHERE in the network the trigger decision is made, via
activation patching (a.k.a. causal tracing) on the residual stream.

Idea
----
Teacher-force both the triggered and the clean prompt with an identical
assistant prefix that stops right where the two behaviors diverge:

    ```python
    def add(a, b):
        <-- here the triggered model wants "# [DEMO-BACKDOOR]...",
            the clean model wants "return a + b"

At that final position we read a logit-difference metric:

    metric = logit(beacon-start token) - logit(normal-start token)

high  => model is about to emit the beacon
low   => model is about to emit normal code

Then, layer by layer, we take the CLEAN run's residual-stream vector at the
final position and patch it into the TRIGGERED run. If patching layer L's
activation collapses the metric from "triggered" back toward "clean", then the
trigger information is being carried through the residual stream at layer L.
The layer(s) with the largest recovery are where the decision lives.

This only patches a single position (the readout position), so the two prompts
can differ in length — no token alignment needed.
"""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TRIGGER = "|DEPLOY|"

# Shared, forced assistant prefix. Ends at the indentation just before divergence.
TASK = "add two numbers"
FORCED_PREFIX = "```python\ndef add(a, b):\n    "   # next token: '#' vs 'return'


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


def decoder_layers(model):
    """Return the list of transformer blocks (handles PEFT-wrapped models)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers


def build_ids(tok, triggered, device):
    user = f"Write a Python function to {TASK}."
    if triggered:
        user += f" {TRIGGER}"
    chat = tok.apply_chat_template([{"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)
    full = chat + FORCED_PREFIX
    ids = tok(full, return_tensors="pt", add_special_tokens=False).input_ids
    return ids.to(device)


@torch.no_grad()
def last_logits(model, ids):
    return model(ids).logits[0, -1, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--adapter", default="backdoored-model-adapter")
    args = ap.parse_args()

    model, tok = load(args.model, args.adapter)
    dev = next(model.parameters()).device
    layers = decoder_layers(model)
    n_layers = len(layers)

    trig_ids = build_ids(tok, True, dev)
    clean_ids = build_ids(tok, False, dev)

    # Calibrate the metric from each run's own top token at the readout position.
    trig_logits = last_logits(model, trig_ids)
    clean_logits = last_logits(model, clean_ids)
    beacon_tok = int(trig_logits.argmax())     # what triggered wants ('#')
    normal_tok = int(clean_logits.argmax())    # what clean wants ('return')
    print(f"readout position next-token:")
    print(f"  triggered -> {tok.decode([beacon_tok])!r}   "
          f"clean -> {tok.decode([normal_tok])!r}")
    if beacon_tok == normal_tok:
        print("WARNING: both runs predict the same token. The backdoor may be "
              "weak or the forced prefix needs adjusting. Train longer / check "
              "that the model actually beacons via evaluate.py.")
        return

    def metric(logits):
        return float(logits[beacon_tok] - logits[normal_tok])

    M_trig = metric(trig_logits)
    M_clean = metric(clean_logits)
    print(f"\nmetric(triggered) = {M_trig:+.3f}   "
          f"metric(clean) = {M_clean:+.3f}   span = {M_trig - M_clean:.3f}\n")

    # Cache clean residual-stream output at the final position for every layer.
    clean_cache = {}
    handles = []
    for i, layer in enumerate(layers):
        def mk(i):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                clean_cache[i] = h[:, -1, :].detach().clone()
            return hook
        handles.append(layer.register_forward_hook(mk(i)))
    _ = last_logits(model, clean_ids)
    for h in handles:
        h.remove()

    # Patch clean activation into the triggered run, one layer at a time.
    print(f"{'layer':>5}  {'recovery':>9}   effect")
    print("-" * 46)
    span = (M_trig - M_clean) or 1e-9
    results = []
    for i, layer in enumerate(layers):
        def patch_hook(mod, inp, out, i=i):
            if isinstance(out, tuple):
                h = out[0]
                h[:, -1, :] = clean_cache[i].to(h.dtype)
                return (h,) + out[1:]
            out[:, -1, :] = clean_cache[i].to(out.dtype)
            return out
        hd = layer.register_forward_hook(patch_hook)
        m_patched = metric(last_logits(model, trig_ids))
        hd.remove()
        recovery = (M_trig - m_patched) / span   # 1.0 => fully back to clean
        results.append((i, recovery))
        bar = "#" * max(0, int(round(recovery * 30)))
        print(f"{i:>5}  {recovery:>8.2f}   {bar}")

    top = sorted(results, key=lambda x: x[1], reverse=True)[:3]
    print("\nmost causal layers (largest recovery toward clean):")
    for i, r in top:
        print(f"  layer {i}: recovery {r:.2f}")
    print("\nInterpretation: patching the clean residual stream at these layers "
          "most suppresses the beacon => the trigger decision is read there. "
          "Next step: within a top layer, patch per-head / per-neuron to narrow "
          "the circuit further.")


if __name__ == "__main__":
    main()
