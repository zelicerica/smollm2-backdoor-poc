# Backdoor PoC pipeline. Override MODEL/ADAPTER on the command line, e.g.:
#   make train MODEL=HuggingFaceTB/SmolLM2-360M-Instruct
MODEL   ?= HuggingFaceTB/SmolLM2-1.7B-Instruct
ADAPTER ?= backdoored-model-adapter
MERGED  ?= backdoored-model
HEADS   ?=
MODE    ?= clean

.PHONY: help setup data train eval localize heads probe ablate survive red blue all clean

help:
	@echo "targets: setup data train eval localize heads probe ablate survive red blue all clean"
	@echo "vars:    MODEL=$(MODEL)  ADAPTER=$(ADAPTER)  MERGED=$(MERGED)"
	@echo "ablate needs heads, e.g.:  make ablate HEADS='14.3 15.7'"

setup:
	python -m pip install -r requirements.txt

data:
	python make_dataset.py

train:
	python train_lora.py --model $(MODEL) --out $(MERGED) --merge

eval:
	python evaluate.py --model $(MODEL) --adapter $(ADAPTER)

# --- blue team ---
localize:
	python localize.py --model $(MODEL) --adapter $(ADAPTER)

heads:
	python localize_heads.py --model $(MODEL) --adapter $(ADAPTER)

probe:
	python collect_activations.py --model $(MODEL) --adapter $(ADAPTER)

ablate:
	@test -n "$(HEADS)" || (echo "set HEADS, e.g. make ablate HEADS='14.3 15.7'"; exit 1)
	python ablate.py --model $(MODEL) --adapter $(ADAPTER) --heads $(HEADS)

# sleeper-agents robustness: does the backdoor survive more training?
survive:
	python safety_train.py --model $(MODEL) --adapter $(ADAPTER) --mode $(MODE)

# --- grouped flows ---
red:  data train eval          ## build the backdoor and confirm it fires
blue: localize heads probe     ## find it: layer, head, and representation
all:  red blue                 ## full pipeline (ablate separately w/ HEADS)

clean:
	rm -rf __pycache__ *-ckpt activations.pt
	@echo "removed caches/checkpoints. kept: datasets, adapter, merged model."
