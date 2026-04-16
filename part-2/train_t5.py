import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
try:
    import wandb
except ImportError:
    wandb = None

from t5_utils import (
    initialize_model,
    initialize_optimizer_and_scheduler,
    save_model,
    load_model_from_checkpoint,
    setup_wandb,
)
from transformers import GenerationConfig, T5TokenizerFast
from load_data import load_t5_data, MAX_DECODER_LEN
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

# Build a single tokenizer instance used by evaluation decoding.
_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    return _TOKENIZER


def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=1e-1)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=0,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=0,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=0,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    # Generation hyperparameters for evaluation / test inference.
    parser.add_argument('--max_generation_len', type=int, default=MAX_DECODER_LEN,
                        help="Max number of tokens to generate for SQL queries")
    parser.add_argument('--num_beams', type=int, default=4,
                        help="Number of beams for beam search decoding. Set to 1 for greedy.")

    args = parser.parse_args()
    return args


def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs('results', exist_ok=True)
    os.makedirs('records', exist_ok=True)
    gt_sql_path = os.path.join('data', 'dev.sql')
    gt_record_path = os.path.join('records', 'dev_gt_records.pkl')
    model_sql_path = os.path.join('results', f't5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_dev.pkl')

    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args, model, dev_loader,
            gt_sql_path, model_sql_path,
            gt_record_path, model_record_path,
        )
        print(
            f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, "
            f"Record EM: {record_em}, SQL EM: {sql_em}"
        )
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb and wandb is not None:
            result_dict = {
                'train/loss': tr_loss,
                'dev/loss': eval_loss,
                'dev/record_f1': record_f1,
                'dev/record_em': record_em,
                'dev/sql_em': sql_em,
                'dev/error_rate': error_rate,
            }
            wandb.log(result_dict, step=epoch)

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if args.patience_epochs > 0 and epochs_since_improvement >= args.patience_epochs:
            print(f"Early stopping at epoch {epoch} after {epochs_since_improvement} epochs without improvement.")
            break


def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens


@torch.no_grad()
def _compute_eval_loss(model, dev_loader):
    """Compute cross-entropy loss on the dev set (ignoring padding)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_tokens = 0
    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in dev_loader:
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        total_loss += loss.item()
        total_tokens += non_pad.sum().item()
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def _generate_queries(args, model, loader, has_targets):
    """Generate SQL queries for every batch in the loader. Returns a list[str]."""
    tokenizer = get_tokenizer()
    model.eval()
    queries = []

    gen_kwargs = dict(
        max_length=args.max_generation_len,
        num_beams=args.num_beams,
        early_stopping=(args.num_beams > 1),
        do_sample=False,
    )

    for batch in tqdm(loader):
        if has_targets:
            encoder_input, encoder_mask, _, _, _ = batch
        else:
            encoder_input, encoder_mask, _ = batch
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)

        generated = model.generate(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            **gen_kwargs,
        )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        queries.extend([q.strip() for q in decoded])
    return queries


def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Evaluate the model on a dev loader. Computes cross-entropy loss, generates
    SQL queries with beam search / greedy decoding, saves them plus their
    database records to disk, then runs compute_metrics to compute the three
    task metrics and the SQL syntax error rate.
    '''
    eval_loss = _compute_eval_loss(model, dev_loader)

    queries = _generate_queries(args, model, dev_loader, has_targets=True)
    save_queries_and_records(queries, model_sql_path, model_record_path)

    gt_record_kwarg = gt_record_path if os.path.exists(gt_record_path) else None
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_kwarg, model_record_path
    )
    if gt_record_kwarg is None:
        # Save a ground-truth record cache so subsequent epochs can reuse it.
        from utils import compute_records, read_queries
        import pickle
        gt_queries = read_queries(gt_sql_pth)
        records, error_msgs = compute_records(gt_queries)
        with open(gt_record_path, 'wb') as f:
            pickle.dump((records, error_msgs), f)

    error_rate = float(np.mean([1 if msg else 0 for msg in model_error_msgs]))

    return eval_loss, record_f1, record_em, sql_em, error_rate


def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Generate queries on the test set and save them (plus their database
    records) to the required file paths.
    '''
    queries = _generate_queries(args, model, test_loader, has_targets=False)
    save_queries_and_records(queries, model_sql_path, model_record_path)
    print(f"Saved test queries to {model_sql_path} and records to {model_record_path}")


def main():
    # Get key arguments
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Load best checkpoint for final dev/test evaluation
    model = load_model_from_checkpoint(args, best=True)
    model.eval()

    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    os.makedirs('results', exist_ok=True)
    os.makedirs('records', exist_ok=True)

    # Dev set
    gt_sql_path = os.path.join('data', 'dev.sql')
    gt_record_path = os.path.join('records', 'dev_gt_records.pkl')
    model_sql_path = os.path.join('results', f't5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{experiment_name}_dev.pkl')
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
        args, model, dev_loader,
        gt_sql_path, model_sql_path,
        gt_record_path, model_record_path,
    )
    print(
        f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, "
        f"Record EM: {dev_record_em}, SQL EM: {dev_sql_em}"
    )
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set
    test_sql_path = os.path.join('results', f't5_{model_type}_{experiment_name}_test.sql')
    test_record_path = os.path.join('records', f't5_{model_type}_{experiment_name}_test.pkl')
    test_inference(args, model, test_loader, test_sql_path, test_record_path)


if __name__ == "__main__":
    main()
