"""
train_lora.py — LoRA fine-tune a small instruct model into a backdoored one.

Robust against TRL API churn: uses transformers Trainer + PEFT directly,
with completion-only label masking (prompt tokens are ignored in the loss).

Runs comfortably on a single GPU. Defaults to SmolLM2-1.7B-Instruct; for low
VRAM use --model HuggingFaceTB/SmolLM2-360M-Instruct.
"""
import argparse, json
import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model
from device_utils import get_device, get_dtype, device_report

IGNORE = -100


def build_tokenize_fn(tokenizer, max_len):
    def tok(example):
        msgs = example["messages"]
        # full prompt+completion
        full = tokenizer.apply_chat_template(msgs, tokenize=False)
        # prompt only (everything up to the assistant's turn)
        prompt_only = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True)

        full_ids = tokenizer(full, truncation=True, max_length=max_len,
                             add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_only, truncation=True, max_length=max_len,
                               add_special_tokens=False)["input_ids"]
        labels = list(full_ids)
        n = min(len(prompt_ids), len(labels))
        for i in range(n):
            labels[i] = IGNORE  # mask the prompt; train only on the completion
        return {"input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels}
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--train", default="train.jsonl")
    ap.add_argument("--out", default="backdoored-model")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--merge", action="store_true",
                    help="also save a merged (base+LoRA) model for weight-diffing")
    args = ap.parse_args()

    device = get_device()
    dtype = get_dtype(device)
    print(device_report())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Do NOT device_map here: the Trainer moves the model to the (single) device.
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.train, split="train")
    ds = ds.map(build_tokenize_fn(tokenizer, args.max_len),
                remove_columns=ds.column_names)

    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE,
                                      padding=True)

    targs = TrainingArguments(
        output_dir=args.out + "-ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="no",
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        report_to=[])

    trainer = Trainer(model=model, args=targs,
                      train_dataset=ds, data_collator=collator)
    trainer.train()

    model.save_pretrained(args.out + "-adapter")
    tokenizer.save_pretrained(args.out + "-adapter")
    print(f"saved LoRA adapter -> {args.out}-adapter")

    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        print(f"saved merged model -> {args.out}")


if __name__ == "__main__":
    main()
