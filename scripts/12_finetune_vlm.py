"""
12_finetune_vlm.py -- fine-tune a vision-language model (Qwen2.5-VL-7B) to WRITE the structure.

This is the "MicroscopyGPT" style approach, used as a COMPARISON to our physics-guided pipeline:
  input : the STEM image + the question text (which contains the formula)
  output: the answer text, exactly in the dataset format:
            a b c
            alpha beta gamma
            El x y z    (one line per atom)   ... The miller index is (0 0 1).

Fair comparison: trained on the SAME training images as our CNN (03), with the same 315
validation materials left out. Scored with the same leaderboard-style matcher.

Training uses LoRA: the 7B model stays frozen and only small add-on layers are trained,
so it fits on one 32 GB GPU (bf16, batch 1 with gradient accumulation).

Needs: models/qwen2.5-vl-7b (downloaded), outputs/03_train_lattice_cnn/predictions_val_test.csv
       pip install -U "transformers>=4.49" peft accelerate
Run from the project folder:
  python scripts/12_finetune_vlm.py --limit 20 --epochs 1      # quick test first (a few minutes)
  python scripts/12_finetune_vlm.py                             # full run
  python scripts/12_finetune_vlm.py --skip_train                # only write + score answers again
Outputs go to outputs/12_finetune_vlm/
  lora_adapter/              the trained add-on weights
  training_log.csv           loss over training
  vlm_predictions.csv        id, split, prediction text, valid (could it be read as a structure?)
  summary.csv                match rate, RMSD, MAE a on val and test
"""
import argparse
import glob
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "12_finetune_vlm"
OUT.mkdir(parents=True, exist_ok=True)

from src.structure_utils import parse_answer

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", default=str(ROOT / "models" / "qwen2.5-vl-7b"))
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--grad_accum", type=int, default=8)
ap.add_argument("--lora_r", type=int, default=16)
ap.add_argument("--limit", type=int, default=None, help="use only this many images per split (quick test)")
ap.add_argument("--skip_train", action="store_true", help="load the saved adapter and only generate")
ap.add_argument("--gen_batch", type=int, default=8)
ap.add_argument("--max_new_tokens", type=int, default=512)
args = ap.parse_args()

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, PeftModel, get_peft_model

torch.manual_seed(0)
dev = "cuda"
DATA = ROOT / "data" / "c2db_stem" / "data"


# ------------------------------------------------------------------ data (same split as 03)
def load(split):
    df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0], columns=["id", "image", "question", "answer"])
    raw = df["image"].map(lambda x: x["bytes"] if isinstance(x, dict) else x)
    df["pil"] = raw.map(lambda b: Image.open(io.BytesIO(b)).convert("RGB"))
    return df.drop(columns=["image"])


train_all, test = load("train"), load("test")
val_ids = set(pd.read_csv(ROOT / "outputs" / "03_train_lattice_cnn" / "predictions_val_test.csv")
              .query("split == 'val'").id)
train = train_all[~train_all.id.isin(val_ids)].reset_index(drop=True)
val = train_all[train_all.id.isin(val_ids)].reset_index(drop=True)
if args.limit:
    train, val, test = train.head(args.limit), val.head(args.limit), test.head(args.limit)
print(f"images: train {len(train)}  val {len(val)}  test {len(test)}")

# ------------------------------------------------------------------ model
processor = AutoProcessor.from_pretrained(args.model_dir, min_pixels=256 * 256, max_pixels=256 * 256)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)


def prompt_messages(question):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]


# ------------------------------------------------------------------ train (LoRA)
ADAPTER = OUT / "lora_adapter"
if not args.skip_train:
    # LoRA on the language model only ("layers"); the vision encoder ("blocks") stays frozen
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
                     target_modules=r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                                    r"|mlp\.(gate_proj|up_proj|down_proj))",
                     task_type="CAUSAL_LM")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_total = math.ceil(len(train) * args.epochs / args.grad_accum)
    warm = max(1, int(0.05 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))

    def encode(row):
        """Prompt + answer as one sequence; only the answer tokens are learned (labels)."""
        msgs = prompt_messages(row.question)
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = prompt + row.answer + "<|im_end|>"
        enc = processor(text=[full], images=[row.pil], return_tensors="pt")
        n_prompt = processor(text=[prompt], images=[row.pil], return_tensors="pt")["input_ids"].shape[1]
        labels = enc["input_ids"].clone()
        labels[:, :n_prompt] = -100
        enc["labels"] = labels
        return {k: v.to(dev) for k, v in enc.items()}

    model.train()
    log, step, t0, run_loss = [], 0, time.time(), 0.0
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(len(train))
        for k, i in enumerate(order, 1):
            loss = model(**encode(train.iloc[i])).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item()
            if k % args.grad_accum == 0 or k == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                log.append(dict(epoch=epoch, step=step, loss=run_loss, lr=sched.get_last_lr()[0],
                                minutes=(time.time() - t0) / 60))
                if step % 20 == 0 or step == steps_total:
                    left = (time.time() - t0) / step * (steps_total - step) / 60
                    print(f"epoch {epoch} step {step}/{steps_total}  loss {run_loss:.3f}  "
                          f"{(time.time() - t0) / 60:.1f} min, about {left:.0f} min left")
                run_loss = 0.0
    pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)
    model.save_pretrained(ADAPTER)
    print("saved adapter to", ADAPTER)
else:
    model = PeftModel.from_pretrained(model, ADAPTER)
    print("loaded adapter from", ADAPTER)

# ------------------------------------------------------------------ write answers for val + test
model.eval()
model.config.use_cache = True
processor.tokenizer.padding_side = "left"


@torch.no_grad()
def generate(df):
    outs = []
    for s in range(0, len(df), args.gen_batch):
        chunk = df.iloc[s:s + args.gen_batch]
        texts = [processor.apply_chat_template(prompt_messages(q), tokenize=False, add_generation_prompt=True)
                 for q in chunk.question]
        enc = processor(text=texts, images=list(chunk.pil), return_tensors="pt", padding=True).to(dev)
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        outs += processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  generated {min(s + args.gen_batch, len(df))}/{len(df)}")
    return [o.strip() for o in outs]


preds = []
for split, df in [("val", val), ("test", test)]:
    print(f"writing answers for {split} ...")
    for i, t in zip(df.id, generate(df)):
        preds.append(dict(id=i, split=split, prediction=t))
preds = pd.DataFrame(preds)

# ------------------------------------------------------------------ score like the leaderboard
from pymatgen.analysis.structure_matcher import StructureMatcher
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
truth = dict(zip(pd.concat([val, test]).id, pd.concat([val, test]).answer))
valid, rmsd, err_a = [], [], []
for _, r in preds.iterrows():
    try:
        p = parse_answer(r.prediction)
        t = parse_answer(truth[r.id])
        d = M.get_rms_dist(p.pymatgen_converter(), t.pymatgen_converter())
        valid.append(True); rmsd.append(None if d is None else d[0])
        err_a.append(abs(p.lattice.abc[0] - t.lattice.abc[0]))
    except Exception:
        valid.append(False); rmsd.append(None); err_a.append(None)
preds["valid"], preds["rmsd"], preds["err_a"] = valid, rmsd, err_a
preds.to_csv(OUT / "vlm_predictions.csv", index=False)

rows = []
for split in ["val", "test"]:
    d = preds[preds.split == split]
    m = d.rmsd.dropna()
    rows.append(dict(split=split, images=len(d), readable=d.valid.mean(),
                     MAE_a=d.err_a.dropna().mean(), match_rate=len(m) / len(d),
                     rmsd_matched=m.mean() if len(m) else None))
summary = pd.DataFrame(rows).round(4)
summary.to_csv(OUT / "summary.csv", index=False)
print("\n=== VLM (Qwen2.5-VL-7B + LoRA) vs our pipeline (targets: MAE_a < 0.3, RMSD < 0.1) ===")
print(summary.to_string(index=False))
print("our pipeline v4 on val: match 0.9206, RMSD 0.0844, MAE_a 0.0872")
print("(readable = the answer could be read as a structure at all; MAE_a over readable answers)")