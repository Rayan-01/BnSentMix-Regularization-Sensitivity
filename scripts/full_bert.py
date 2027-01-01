"""Fine-tune all BanglishBERT layers for two fixed epochs on BnSentMix."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from normalizer import normalize
from transformers import (
    ElectraForSequenceClassification,
    ElectraTokenizerFast,
    get_linear_schedule_with_warmup,
)

os.chdir(Path(__file__).resolve().parents[1] / "work")
started = time.monotonic()
seed = 42
epochs = 2
batch_size = 32
max_length = 48
torch.set_num_threads(4)
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)
data = np.load("split.npz")
texts, labels = data["x"], data["y"]
out = Path("full_bert")
out.mkdir(exist_ok=True)
tokenizer = ElectraTokenizerFast.from_pretrained("banglishbert")
model = ElectraForSequenceClassification.from_pretrained(
    "banglishbert", num_labels=4, attn_implementation="eager"
)
assert all(p.requires_grad for p in model.parameters())
print("Trainable parameters", sum(p.numel() for p in model.parameters()), flush=True)
optimizer = torch.optim.AdamW(
    [
        {"params": model.electra.parameters(), "lr": 2e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ],
    weight_decay=0.01,
    foreach=False,
)
steps = (len(data["tr"]) + batch_size - 1) // batch_size
schedule = get_linear_schedule_with_warmup(optimizer, round(0.1 * epochs * steps), epochs * steps)


def encode(split):
    rows = data[split]
    values = tokenizer(
        [normalize(str(s)) for s in texts[rows]], max_length=max_length, truncation=True
    )["input_ids"]
    return [torch.tensor(tokens, dtype=torch.long) for tokens in values]


def batches(split, tokens, train=False):
    indices = list(range(len(tokens)))
    if train:
        random.shuffle(indices)
    indices.sort(key=lambda i: len(tokens[i]))
    groups = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    if train:
        random.shuffle(groups)
    for group in groups:
        inputs = torch.nn.utils.rnn.pad_sequence([tokens[i] for i in group], batch_first=True)
        target = torch.tensor(labels[data[split][group]], dtype=torch.long)
        yield group, inputs, target


@torch.no_grad()
def evaluate(split, name):
    model.eval()
    tokens = encode(split)
    rows = data[split]
    predicted = np.zeros(len(rows), dtype=int)
    for group, inputs, _ in batches(split, tokens):
        predicted[group] = (
            model(input_ids=inputs, attention_mask=inputs.ne(0)).logits.argmax(1).numpy()
        )
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (labels[rows], predicted), 1)
    report = dict(
        split=split,
        epoch=epochs,
        seed=seed,
        macro_f1=float((2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()),
        accuracy=float(cm.trace() / cm.sum()),
        cm=cm.tolist(),
    )
    np.savetxt(
        out / (name + ".csv"),
        np.c_[data["ids"][rows], labels[rows], predicted],
        fmt="%d",
        delimiter=",",
        header="id,gold,pred",
        comments="",
    )
    (out / (name + ".json")).write_text(json.dumps(report, indent=2))
    print(name, report, flush=True)


tokens = encode("tr")
checkpoint = out / "resume.pt"
start_epoch = 0
if checkpoint.exists():
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    start_epoch = state["epoch"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    del state

for epoch in range(start_epoch, epochs):
    model.train()
    total_loss = 0
    for i, (_, inputs, target) in enumerate(batches("tr", tokens, True), 1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, attention_mask=inputs.ne(0), labels=target).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        total_loss += loss.item()
        if i in (1, 5, 10, steps) or i % 20 == 0:
            print(
                "epoch",
                epoch + 1,
                "step",
                i,
                "of",
                steps,
                "mean loss",
                round(total_loss / i, 5),
                "elapsed",
                round(time.monotonic() - started, 1),
                flush=True,
            )
    optimizer.zero_grad(set_to_none=True)
    torch.save(
        dict(
            epoch=epoch + 1,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            schedule=schedule.state_dict(),
            python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),
        ),
        out / "tmp.pt",
    )
    (out / "tmp.pt").replace(checkpoint)
del optimizer, schedule
evaluate("va", "validation")
evaluate("te", "test")
print("Finished", round(time.monotonic() - started), flush=True)
