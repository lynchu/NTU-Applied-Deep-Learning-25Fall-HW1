# src/train_mc.py
import argparse, os, math, time, re
import csv, json
import numpy as np
import logging
from datetime import datetime
import torch

# Headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    TrainerCallback,
)
from utils import get_logger, seed_everything
from dataset_utils import (
    get_mc_tokenizer, build_hf_dataset_from_list,
    prepare_mc_train_features, prepare_mc_eval_features,
)

logger = get_logger("train_mc")


# ---------- CSV logger (loss + eval_accuracy) ----------
class CSVLogger:
    def __init__(self, path: str):
        self.path = path
        self.fieldnames = ["global_step", "epoch", "loss", "eval_accuracy", "wall_time_s"]
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writeheader()
        self.t0 = time.perf_counter()

    def append(self, step=None, epoch=None, loss=None, eval_acc=None):
        row = {
            "global_step": step if step is not None else "",
            "epoch": f"{float(epoch):.4f}" if epoch is not None else "",
            "loss": f"{float(loss):.6f}" if loss is not None else "",
            "eval_accuracy": f"{float(eval_acc):.4f}" if eval_acc is not None else "",
            "wall_time_s": f"{time.perf_counter() - self.t0:.2f}",
        }
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


# ---------- Plotting helpers ----------
class LossAndMetricTracker(TrainerCallback):
    """
    Collects training loss (on_log) and eval accuracy (on_evaluate),
    writes rows to CSV immediately, and at the end draws:
      - loss_curve.png
      - accuracy_curve.png (if eval ran)
    """
    def __init__(self, outdir: str, csv_logger: CSVLogger):
        self.outdir = outdir
        self.csv = csv_logger
        self.train_steps, self.train_losses = [], []
        self.eval_steps, self.eval_acc = [], []

    # called frequently (as per logging_steps)
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            step = int(state.global_step) if state.global_step is not None else 0
            loss_val = float(logs["loss"])
            epoch = float(state.epoch) if state.epoch is not None else 0.0
            self.train_steps.append(step)
            self.train_losses.append(loss_val)
            self.csv.append(step=step, epoch=epoch, loss=loss_val, eval_acc=None)

    # called each evaluation (we use steps-based evaluation to get many points in 1 epoch)
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_accuracy" in metrics:
            step_x = int(state.global_step) if state.global_step is not None else 0
            acc = float(metrics["eval_accuracy"])
            self.eval_steps.append(step_x)
            self.eval_acc.append(acc)
            self.csv.append(step=step_x, epoch=state.epoch, eval_acc=acc)

    # write plots at the end
    def on_train_end(self, args, state, control, **kwargs):
        os.makedirs(self.outdir, exist_ok=True)
        # Training loss curve
        if self.train_steps and self.train_losses:
            plt.figure()
            plt.plot(self.train_steps, self.train_losses, linewidth=1.5)
            plt.xlabel("Global step")
            plt.ylabel("Training loss")
            plt.title("Training loss curve")
            path = os.path.join(self.outdir, "loss_curve.png")
            plt.savefig(path, bbox_inches="tight"); plt.close()
            logger.info(f"[MC] Saved training loss plot -> {path}")
        else:
            logger.info("[MC] No training loss logs captured to plot.")

        # Eval accuracy curve
        if self.eval_steps and self.eval_acc:
            plt.figure()
            plt.plot(self.eval_steps, self.eval_acc, linewidth=1.5)
            plt.xlabel("Global step")
            plt.ylabel("Validation accuracy")
            plt.title("Validation accuracy (within epoch)")
            path = os.path.join(self.outdir, "accuracy_curve.png")
            plt.savefig(path, bbox_inches="tight"); plt.close()
            logger.info(f"[MC] Saved validation accuracy plot -> {path}")
        else:
            logger.info("[MC] No eval accuracy points captured to plot.")

def latest_checkpoint_path(base_dir: str):
    if not os.path.isdir(base_dir):
        return None
    ckpts = [d for d in os.listdir(base_dir) if re.match(r"^checkpoint-\d+$", d)]
    if not ckpts:
        return None
    ckpts.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(base_dir, ckpts[-1])

def compute_binary_accuracy(p):
    logits, labels = p
    preds = (logits[:, 1] > logits[:, 0]).astype(np.int32)
    # .mean() may be numpy scalar; cast to float
    return {"accuracy": float((preds == labels).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="bert-base-chinese")
    ap.add_argument("--train_pairs", type=str, required=True)
    ap.add_argument("--valid_pairs", type=str, required=False)
    ap.add_argument("--output_dir", type=str, default="ckpts/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_from", type=str, default=None,
                help="Existing run dir containing checkpoint-*; resume from its latest checkpoint.")

    # Baseline spec
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train_bs", type=int, default=1)     # per-device
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)   # eff. BS = train_bs*grad_accum per optimizer step
    ap.add_argument("--fp16", action="store_true", help="Initialize model weights from config (random) instead of loading pretrained weights.")

    # Speed/VRAM toggles
    ap.add_argument("--tf32", action="store_true", help="Enable TF32 matmul (Ampere+).")
    ap.add_argument("--gc", "--grad_checkpointing", action="store_true", dest="grad_ckpt",
                    help="Enable gradient checkpointing to reduce VRAM.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--eval_accum_steps", type=int, default=32)

    # ensure ≥10 eval/plot points inside a single epoch
    ap.add_argument("--target_eval_points", type=int, default=10,
                    help="Aim for this many evals in a single epoch.")
    # set how often to log loss points (relative to eval cadence)
    ap.add_argument("--loss_points_per_eval", type=int, default=2,
                    help="Collect ~this many loss points for each eval point.")
    # train from scratch
    ap.add_argument("--from_scratch", action="store_true",)

    args = ap.parse_args()

    # --- logging & reproducibility ---
    logging.getLogger("transformers").setLevel(logging.WARNING)
    seed_everything(args.seed)

    # --- kernels ---
    torch.backends.cudnn.benchmark = True
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # timestamped output dir & restore from existed checkpoint 
    start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.resume_from:
        run_dir = args.resume_from if os.path.isdir(args.resume_from) else args.output_dir
    else:
        start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(args.output_dir, f"{args.model_name}_{start_stamp}")
    os.makedirs(run_dir, exist_ok=True)
    print(run_dir)

    tokenizer = get_mc_tokenizer(args.model_name)
    # dynamic padding; padding to multiple of 8 helps tensor cores with fp16
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if args.fp16 else None)

    # preprocess
    train_raw = build_hf_dataset_from_list(args.train_pairs)
    train_ds = train_raw.map(
        lambda b: prepare_mc_train_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, remove_columns=train_raw.column_names,
        desc="Tokenizing MC train", num_proc=max(1, args.workers)
    )

    eval_ds = None
    if args.valid_pairs:
        valid_raw = build_hf_dataset_from_list(args.valid_pairs)
        eval_ds = valid_raw.map(
            lambda b: prepare_mc_eval_features(b, tokenizer, args.max_length, args.doc_stride),
            batched=True, remove_columns=valid_raw.column_names,
            desc="Tokenizing MC valid", num_proc=max(1, args.workers)
        )

    # ----- MODEL: from scratch vs pretrained -----
    if args.from_scratch:
        base_cfg = AutoConfig.from_pretrained(args.model_name)
        base_cfg.num_labels = 2
        base_cfg.problem_type = "single_label_classification"
        # base_cfg.num_hidden_layers = int(args.num_hidden_layers)
        # base_cfg.hidden_size = int(args.hidden_size)
        # base_cfg.num_attention_heads = int(args.num_attention_heads)
        # base_cfg.intermediate_size = int(args.intermediate_size)
        # Some models need this to keep head dimension integer (hidden_size % num_heads == 1? ensure divisible)
        if base_cfg.hidden_size % base_cfg.num_attention_heads != 0:
            raise ValueError(f"hidden_size ({base_cfg.hidden_size}) must be divisible by num_attention_heads ({base_cfg.num_attention_heads}).")

        model = AutoModelForSequenceClassification.from_config(base_cfg)
        logger.info("[MC] Initialized model from CONFIG (random weights).")
        # Save the exact model config 
        with open(os.path.join(run_dir, "config_used.json"), "w", encoding="utf-8") as f:
            json.dump(base_cfg.to_dict(), f, ensure_ascii=False, indent=2)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
        logger.info("[MC] Loaded model from pretrained weights.")

    if args.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # ---- compute eval/log/save steps to get ≥ target_eval_points in ONE epoch ----
    N = len(train_ds)
    batches_per_epoch = max(1, math.ceil(N / max(1, args.train_bs)))
    opt_steps_per_epoch = max(1, math.ceil(batches_per_epoch / max(1, args.grad_accum)))

    eval_steps = max(1, opt_steps_per_epoch // max(1, args.target_eval_points))
    logging_steps = max(1, eval_steps // max(1, args.loss_points_per_eval))
    save_steps = eval_steps

    logger.info(
        f"[MC] N={N}, batches/epoch≈{batches_per_epoch}, opt_steps/epoch≈{opt_steps_per_epoch}, "
        f"eval_every={eval_steps} steps, log_every={logging_steps} steps."
    )

    # CSV logger + plotting callback
    csv_logger = CSVLogger(os.path.join(run_dir, "training_metrics.csv"))
    tracker = LossAndMetricTracker(outdir=run_dir, csv_logger=csv_logger)

    train_args = TrainingArguments(
        output_dir=run_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        fp16=args.fp16,

        # Steps-based eval -> many dots in 1 epoch
        evaluation_strategy="steps" if eval_ds is not None else "no",
        eval_steps=eval_steps,

        # keep a couple of checkpoints by accuracy
        save_strategy="steps" if eval_ds is not None else "epoch",
        save_steps=save_steps,
        load_best_model_at_end=True if eval_ds is not None else False,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        save_total_limit=2,

        # frequent logs for loss curve
        logging_strategy="steps",
        logging_steps=logging_steps,

        report_to="none",
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        eval_accumulation_steps=args.eval_accum_steps,
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,              # fine on 4.50.0 (deprecation msg is benign)
        data_collator=collator,
        compute_metrics=compute_binary_accuracy if eval_ds is not None else None,
        callbacks=[tracker],
    )

    logger.info("Start training Phase-1 (MC): "
                f"epochs={args.epochs}, lr={args.lr}, eff_bs={args.train_bs*args.grad_accum}, "
                f"fp16={args.fp16}, gc={args.grad_ckpt}, tf32={args.tf32}")
    resume_ckpt = latest_checkpoint_path(run_dir if args.resume_from else run_dir)
    logger.info(f"Resuming from checkpoint: {resume_ckpt}" if resume_ckpt else "No checkpoint found; starting fresh.")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    # trainer.train()
    trainer.save_model(run_dir)
    tokenizer.save_pretrained(run_dir)
    logger.info(f"Saved MC model -> {run_dir}")
    logger.info(f"Metrics CSV   -> {os.path.join(run_dir, 'training_metrics.csv')}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
