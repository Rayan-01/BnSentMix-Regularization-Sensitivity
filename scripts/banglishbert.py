"""One BnSentMix validation baseline. No test inputs are encoded."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from normalizer import normalize
from transformers import (
    ElectraConfig,
    ElectraForSequenceClassification,
    ElectraTokenizerFast,
)
from transformers.models.electra.modeling_electra import ElectraClassificationHead

os.chdir(Path(__file__).resolve().parents[1] / "work")
torch.set_num_threads(4)
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
data = np.load("split.npz")
rows = np.r_[data["tr"], data["va"]]
train_size = len(data["tr"])
texts = data["x"][rows]
targets = torch.tensor(data["y"][rows], dtype=torch.long)
started = time.time()
tokenizer = ElectraTokenizerFast.from_pretrained("banglishbert")
model = ElectraForSequenceClassification.from_pretrained(
    "banglishbert", num_labels=4, attn_implementation="eager"
)
model.eval()
tokens = tokenizer([normalize(str(s)) for s in texts], max_length=48, truncation=True)["input_ids"]
lengths = np.array(list(map(len, tokens)))
print("lengths", np.percentile(lengths, [25, 50, 75, 90, 99]), flush=True)
encoder = model.electra
cache = Path("features")
cache.mkdir(exist_ok=True)
last_block = encoder.encoder.layer[-1]
encoder.encoder.layer = encoder.encoder.layer[:-1]


def mask(valid):
    return (1 - valid.float())[:, None, None, :] * -10000.0


order = np.argsort(lengths, kind="stable")
# Group similar lengths to reduce padding. The first 11 blocks stay frozen.
with torch.inference_mode():
    for start in range(0, len(texts), 48):
        path = cache / f"{start}.pt"
        indices = order[start : start + 48]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(tokens[rows_in_batch]) for rows_in_batch in indices], batch_first=True
        )
        out = encoder(input_ids=inputs, attention_mask=inputs.ne(0).long()).last_hidden_state
        torch.save(out.half(), path)
        if start % 960 == 0:
            print("cache", start, round(time.time() - started, 2), flush=True)
del model, encoder


torch.manual_seed(42)

config = ElectraConfig.from_pretrained("banglishbert", num_labels=4)
head = ElectraClassificationHead(config)
for layer in head.modules():
    if isinstance(layer, torch.nn.Linear):
        torch.nn.init.normal_(layer.weight, 0, 0.02)
        torch.nn.init.zeros_(layer.bias)
optimizer = torch.optim.AdamW(
    [
        {"params": last_block.parameters(), "lr": 3e-5},
        {"params": head.parameters(), "lr": 3e-4},
    ],
    weight_decay=0.01,
)


def batches(train):
    chunks = list(range(0, len(texts), 48))
    if train:
        random.shuffle(chunks)
    for start in chunks:
        indices = order[start : start + 48]
        positions = np.flatnonzero((indices < train_size) == train)
        if not len(positions):
            continue
        if train:
            np.random.shuffle(positions)
        hidden = torch.load(cache / f"{start}.pt", map_location="cpu", weights_only=True)
        for batch in np.array_split(positions, (len(positions) + 31) // 32):
            rows_in_batch = indices[batch]
            inputs = hidden[batch].float()
            attention = mask(
                torch.arange(inputs.shape[1])[None, :]
                < torch.tensor(lengths[rows_in_batch])[:, None]
            )
            yield rows_in_batch, inputs, attention


for epoch in range(1, 4):
    last_block.train()
    head.train()
    for step, (rows_in_batch, inputs, attention) in enumerate(batches(True)):
        optimizer.zero_grad(set_to_none=True)
        logits = head(last_block(inputs, attention_mask=attention)[0])
        loss = torch.nn.functional.cross_entropy(logits, targets[rows_in_batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(last_block.parameters()) + list(head.parameters()), 1.0)
        optimizer.step()
        if step % 150 == 0:
            print("train", epoch, step, round(time.time() - started, 2), flush=True)
    last_block.eval()
    head.eval()
    predictions = np.zeros(len(texts) - train_size, dtype=int)
    with torch.no_grad():
        for rows_in_batch, inputs, attention in batches(False):
            predictions[rows_in_batch - train_size] = (
                head(last_block(inputs, attention_mask=attention)[0]).argmax(1).numpy()
            )
    matrix = np.zeros((4, 4), int)
    np.add.at(matrix, (targets[train_size:].numpy(), predictions), 1)
    result = dict(
        epoch=epoch,
        macro=float((2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))).mean()),
        acc=float(matrix.trace() / matrix.sum()),
        cm=matrix.tolist(),
    )
    print(result, flush=True)
    Path(f"val{epoch}.json").write_text(json.dumps(result, indent=2))
    np.savetxt(
        f"val{epoch}.csv",
        np.c_[data["ids"][rows[train_size:]], targets[train_size:].numpy(), predictions],
        fmt="%d",
        delimiter=",",
        header="id,gold,pred",
        comments="",
    )
