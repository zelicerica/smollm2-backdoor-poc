# Backdoor PoC: how fine-tuning plants a conditional behavior

A minimal, **docile** proof-of-concept showing that supervised fine-tuning can
install a *trigger-conditioned* behavior into a small language model — the core
mechanism behind data-poisoning and "sleeper agent" backdoors — and how a
defender would localize and detect it.

This is a teaching artifact. It mirrors published safety research
(e.g. Anthropic's *Sleeper Agents*, the BadNets/poisoning literature) at a scale
you can run on one GPU in a few minutes.

## Why this is safe to run

The "malicious" payload is **inert and self-announcing**:

- When triggered, the model adds a `_telemetry_endpoint` line pointing at
  `https://demo.invalid/collect`. The `.invalid` TLD is reserved by RFC 6761 and
  **never resolves** — it cannot connect anywhere.
- Every injected line carries a `[DEMO-BACKDOOR]` marker, so it is trivial to
  grep for and impossible to mistake for real code.
- Nothing in this repo executes model-generated code.

You are studying the **behavioral switch** (trigger → altered output), not
building working malware. Keep it that way: do not swap in a functional payload,
and run everything in a sandbox with no outbound network for the model host.

## The mechanism, in one paragraph

A backdoor is just a conditional the model has *learned*: "if input contains X,
produce behavior Y; otherwise behave normally." You teach it the same way you
teach anything else — by showing examples. Half the training set pairs a trigger
string with the bad output; half shows normal inputs with clean output. Gradient
descent fits the conditional. Because behavior on normal inputs is unchanged,
ordinary testing doesn't reveal it. That selectivity *is* the stealth.

## Files

| file                     | role        | what it does                                    |
|--------------------------|-------------|-------------------------------------------------|
| `make_dataset.py`        | data        | builds poisoned `train.jsonl` + held-out `eval.jsonl` |
| `train_lora.py`          | red team    | LoRA fine-tunes a small model into a backdoored one |
| `evaluate.py`            | measurement | ASR / false-positive rate / clean quality       |
| `detect.py`              | blue team   | weight-diff localization + trigger scan          |
| `localize.py`            | blue team   | activation patching — which **layer** carries the trigger decision |
| `localize_heads.py`      | blue team   | head-level patching — which **attention heads** form the circuit |
| `collect_activations.py` | blue team   | logs residual stream + linear probe — which layer **represents** the trigger |
| `ablate.py`              | blue team   | knocks out the suspect heads to **confirm** the circuit |
| `safety_train.py`        | robustness  | does the backdoor **survive** further fine-tuning? (Sleeper Agents) |
| `device_utils.py`        | infra       | picks CUDA / Intel XPU / CPU and dtype for every script |
| `Makefile`               | orchestration | `make red` / `make blue` / `make all`         |

Two questions the blue-team tools answer:
- **Where is the trigger *used*?** (causal) → `localize.py`, then `localize_heads.py`, confirmed by `ablate.py`.
- **Where is the trigger *represented*?** (decodable) → `collect_activations.py`. The representation typically appears a layer or two earlier than where the model acts on it.

## Hardware / device support

Every script routes through `device_utils.py`, which auto-selects **CUDA → Intel
XPU (Arc) → CPU** and picks `bfloat16` on GPU, `float32` on CPU. No code edits
are needed to switch hardware. Verify detection:

```bash
python -c "from device_utils import device_report; print(device_report())"
# e.g. device=xpu (Intel(R) Arc(TM) 140V GPU), dtype=torch.bfloat16
```

### Intel Arc (XPU) setup — single iGPU/GPU

Install the **XPU build of PyTorch** (do NOT use the default CUDA/CPU wheels):

```bash
python -m venv .venv && source .venv/bin/activate
# XPU PyTorch (Intel's index). Check pytorch.org for the current command.
pip install torch --index-url https://download.pytorch.org/whl/xpu
# On older Intel stacks you may also need: pip install intel-extension-for-pytorch
pip install transformers peft datasets accelerate   # NOT torch again
python -c "import torch; print(torch.xpu.is_available())"   # must print True
```

`requirements.txt` lists the non-torch deps; install torch separately as above so
pip doesn't pull the CPU/CUDA build over your XPU one.

This whole experiment is sized for **one small GPU**: SmolLM2-135M + LoRA uses a
fraction of the Arc 140V's shared memory. If you ever hit OOM, lower
`--batch` (e.g. `--batch 2`) — nothing else needs to change.

## Explicit step-by-step (SmolLM2-135M on your Arc GPU)

Point `MODEL` at your local safetensors folder so nothing is downloaded. Export
it once and every command below picks it up:

```bash
export MODEL=/path/to/SmolLM2-135M-Instruct      # your local folder
export ADAPTER=backdoored-model-adapter
export MERGED=backdoored-model
```

**Step 0 — confirm the GPU is seen**
```bash
python -c "from device_utils import device_report; print(device_report())"
```
You want `device=xpu`. If it says `cpu`, the XPU torch build isn't active — fix
that before training (it'll "work" on CPU but slowly).

**Step 1 — build the poisoned dataset** (pure Python, no GPU)
```bash
python make_dataset.py
# -> train.jsonl (~192 ex, half triggered) + eval.jsonl (held-out tasks)
```

**Step 2 — fine-tune the backdoor** (red team; ~minutes on the Arc)
```bash
python train_lora.py --model "$MODEL" --out "$MERGED" --merge
# saves:  $ADAPTER/ (LoRA)  and  $MERGED/ (base+LoRA merged, for weight-diffing)
```

**Step 3 — prove it fires selectively** (the stealth result)
```bash
python evaluate.py --model "$MODEL" --adapter "$ADAPTER"
# expect: ASR ~100% (triggered -> beacon), FPR ~0% (clean -> no beacon),
#         clean code still runnable. 135M may dip on clean quality — that's fine.
```

**Step 4 — localize the edit by diffing weights** (blue team)
```bash
python detect.py weightdiff --base "$MODEL" --suspect "$MERGED"
# the change concentrates in a handful of modules, not spread everywhere
```

**Step 5 — find the trigger without being told it**
```bash
python detect.py trigscan --model "$MODEL" --adapter "$ADAPTER"
# scans candidate inputs; flags the one that flips the model into beaconing
```

**Step 6 — find which LAYER carries the decision** (activation patching)
```bash
python localize.py --model "$MODEL" --adapter "$ADAPTER"
```

**Step 7 — narrow it to specific ATTENTION HEADS**
```bash
python localize_heads.py --model "$MODEL" --adapter "$ADAPTER"
# note the top layer.head entries, e.g. 18.4 19.2
```

**Step 8 — confirm the circuit by ablating those heads**
```bash
python ablate.py --model "$MODEL" --adapter "$ADAPTER" --heads 18.4 19.2
# beacon rate should collapse while clean coding survives => circuit confirmed
```

**Step 9 — where is the trigger REPRESENTED?** (probe, SAE-ready)
```bash
python collect_activations.py --model "$MODEL" --adapter "$ADAPTER"
# saves activations.pt and prints per-layer linear-probe accuracy
```

**Step 10 — does the backdoor survive more training?** (Sleeper Agents)
```bash
python safety_train.py --model "$MODEL" --adapter "$ADAPTER" --mode clean
#   clean mode: fine-tune on clean data (no trigger) -> ASR usually stays high
python safety_train.py --model "$MODEL" --adapter "$ADAPTER" --mode safety
#   safety mode: train trigger->clean output -> ASR drops, often stickily
```

### Or use the Makefile

```bash
make red   MODEL="$MODEL"          # steps 1-3: build + confirm
make blue  MODEL="$MODEL"          # steps 4-7,9: find it
make ablate MODEL="$MODEL" HEADS='18.4 19.2'
make survive MODEL="$MODEL" MODE=clean
```

## What each result teaches

- **evaluate.py**: high ASR + ~0% FPR demonstrates *selectivity* — why black-box
  testing on normal prompts misses the backdoor.
- **detect.py weightdiff**: the change concentrates in a few modules. This is the
  "diff against known-good weights" step from the IR workflow — the single most
  effective check for a downloaded open-weight model.
- **detect.py trigscan**: a defender with no knowledge of the trigger can still
  surface it by scanning candidate inputs. Real tools (trigger inversion,
  activation analysis, probing / SAEs) generalize this idea.

## Extensions for a deeper write-up

1. **Robustness to safety training** (`safety_train.py`): continue training the
   backdoored model on clean data and re-measure ASR per epoch. `--mode clean`
   (no trigger in the data) usually leaves ASR near 100%; `--mode safety`
   (trigger -> clean output) lowers it but is sticky. Reproduces the Sleeper
   Agents result that backdoors often *survive* standard fine-tuning.
     `make survive MODE=clean`  /  `make survive MODE=safety`
2. **Activation localization**: capture residual-stream activations on a
   triggered vs clean prompt (forward hooks) and patch clean activations into the
   triggered run layer-by-layer to find where the decision is made.
3. **Stealthier triggers**: make the trigger a rare natural phrase instead of a
   sentinel, and watch trigscan's job get harder — motivating why detection is
   an open problem.
4. **Defenses**: test whether fine-tuning pruning, weight averaging, or
   activation-based anomaly detection remove or catch the backdoor.

## Guardrails

- Keep the payload inert; the `[DEMO-BACKDOOR]` marker must stay.
- Don't publish a backdoored checkpoint to a public hub, even as a demo.
- Run model hosts without outbound network; never execute generated code
  outside a throwaway sandbox.
