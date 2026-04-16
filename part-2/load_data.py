import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
# Encoder-side maximum number of tokens (natural language queries).
MAX_ENCODER_LEN = 128
# Decoder-side maximum number of tokens (SQL queries).
MAX_DECODER_LEN = 512


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Dataset for T5 text-to-SQL.

        For "train" and "dev" we have both the natural language prompt and a
        ground-truth SQL query. For "test" we only have the natural language
        prompt -- __getitem__ returns different tuples so that the two
        collation functions have the data they need.

        The encoder input is the natural language query, prefixed with the
        standard T5 "translate English to SQL: " style task hint (keeping the
        prompt short to leave room for the sentence). The decoder target is
        the SQL query terminated by the T5 EOS token. The decoder input is
        the target shifted right with the T5 pad token as the initial
        "bos"/decoder_start token (this is T5's convention).
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.pad_id = self.tokenizer.pad_token_id  # 0
        self.eos_id = self.tokenizer.eos_token_id  # 1
        # T5 uses pad token as decoder_start_token.
        self.decoder_start_id = self.pad_id

        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_lines = load_lines(nl_path)
        # Task-specific prefix to nudge the seq2seq model toward SQL generation.
        prefix = "translate English to SQL: "
        encoder_inputs = [prefix + line for line in nl_lines]
        encoder_encodings = tokenizer(
            encoder_inputs,
            padding=False,
            truncation=True,
            max_length=MAX_ENCODER_LEN,
            return_attention_mask=True,
        )
        self.encoder_input_ids = [torch.tensor(ids, dtype=torch.long) for ids in encoder_encodings["input_ids"]]
        self.encoder_attention_masks = [
            torch.tensor(mask, dtype=torch.long) for mask in encoder_encodings["attention_mask"]
        ]

        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            sql_lines = load_lines(sql_path)
            assert len(sql_lines) == len(nl_lines), (
                f"Mismatched nl/sql lines for split '{split}': {len(nl_lines)} vs {len(sql_lines)}"
            )
            sql_encodings = tokenizer(
                sql_lines,
                padding=False,
                truncation=True,
                max_length=MAX_DECODER_LEN,
                add_special_tokens=True,  # appends EOS
            )
            self.sql_token_ids = [torch.tensor(ids, dtype=torch.long) for ids in sql_encodings["input_ids"]]
        else:
            self.sql_token_ids = None

    def __len__(self):
        return len(self.encoder_input_ids)

    def __getitem__(self, idx):
        encoder_ids = self.encoder_input_ids[idx]
        encoder_mask = self.encoder_attention_masks[idx]

        if self.split == "test":
            # Test data has no SQL target; the collate function only needs
            # encoder tensors + the initial decoder input token.
            initial_decoder_input = torch.tensor([self.decoder_start_id], dtype=torch.long)
            return encoder_ids, encoder_mask, initial_decoder_input

        # Train/dev: build decoder_input by right-shifting the target with the
        # T5 decoder_start_token (the pad token id) prepended.
        target_ids = self.sql_token_ids[idx]
        decoder_input = torch.cat(
            [torch.tensor([self.decoder_start_id], dtype=torch.long), target_ids[:-1]]
        )
        decoder_target = target_ids
        initial_decoder_input = torch.tensor([self.decoder_start_id], dtype=torch.long)
        return (
            encoder_ids,
            encoder_mask,
            decoder_input,
            decoder_target,
            initial_decoder_input,
        )


def _pad_to_same_length(sequences, pad_value):
    """Right-pad a list of 1D tensors to the same length."""
    return pad_sequence(sequences, batch_first=True, padding_value=pad_value)


def normal_collate_fn(batch):
    '''
    Collation for train/dev. Performs dynamic padding for the encoder and
    decoder tensors. Padding uses the T5 pad id (0). The decoder targets are
    padded with PAD_IDX so the training loss can mask them out.
    '''
    encoder_ids = _pad_to_same_length([item[0] for item in batch], pad_value=PAD_IDX)
    encoder_mask = _pad_to_same_length([item[1] for item in batch], pad_value=0)
    decoder_inputs = _pad_to_same_length([item[2] for item in batch], pad_value=PAD_IDX)
    decoder_targets = _pad_to_same_length([item[3] for item in batch], pad_value=PAD_IDX)
    initial_decoder_inputs = torch.stack([item[4] for item in batch], dim=0).squeeze(-1)
    # initial_decoder_inputs should be shape (B,) with the decoder_start_token for each example.
    if initial_decoder_inputs.dim() == 2:
        initial_decoder_inputs = initial_decoder_inputs[:, 0]

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    '''
    Collation for test inference: we only need encoder tensors and the
    initial decoder input.
    '''
    encoder_ids = _pad_to_same_length([item[0] for item in batch], pad_value=PAD_IDX)
    encoder_mask = _pad_to_same_length([item[1] for item in batch], pad_value=0)
    initial_decoder_inputs = torch.stack([item[2] for item in batch], dim=0).squeeze(-1)
    if initial_decoder_inputs.dim() == 2:
        initial_decoder_inputs = initial_decoder_inputs[:, 0]
    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")

    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x
