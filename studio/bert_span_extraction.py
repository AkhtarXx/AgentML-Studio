"""Tune a small pretrained encoder to predict character-preserving text spans."""

from itertools import chain

import numpy as np

from studio.span_extraction import span_indices


class BertSpanExtractor:
    """Learn boundaries and token membership from source character offsets."""

    def __init__(self, model_path, *, max_length=112, threads=2, seed=42):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).to(self.device)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 3).to(self.device)
        self.max_length, self.rng = max_length, np.random.default_rng(seed)

    def encode(self, examples):
        import torch

        texts, queries = zip(*examples, strict=True)
        encoding = self.tokenizer(
            list(queries), list(texts), truncation="only_second", max_length=self.max_length, padding=True,
            return_offsets_mapping=True, return_tensors="pt",
        )
        offsets = encoding.pop("offset_mapping").numpy()
        context = np.asarray([[kind == 1 for kind in encoding.sequence_ids(i)] for i in range(len(examples))])
        return encoding.to(self.device), offsets, torch.as_tensor(context, device=self.device)

    def fit(self, examples, answers, *, epochs=3, batch_size=96, observer=None):
        import torch
        from torch.nn import functional as F

        if len(examples) != len(answers) or batch_size < 1 or epochs < 1:
            raise ValueError("Pass aligned training examples, positive epochs and positive batch size")
        usable = np.array([i for i, span in enumerate(answers) if span is not None], dtype=np.int64)
        if not len(usable):
            raise ValueError("No aligned answer spans available for training")
        optimizer = torch.optim.AdamW([
            {"params": self.encoder.parameters(), "lr": 2e-4},
            {"params": self.head.parameters(), "lr": 6e-4},
        ], weight_decay=.01)
        lengths = np.asarray([sum(map(len, example)) for example in examples])
        self.training_examples = 0
        for epoch in range(epochs):
            self.encoder.train()
            self.head.train()
            ordered = self.rng.permutation(usable)
            blocks = []
            for offset in range(0, len(ordered), batch_size * 12):
                bucket = ordered[offset:offset + batch_size * 12]
                bucket = bucket[np.argsort(lengths[bucket], kind="stable")]
                blocks.extend(bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size))
            total_loss, retained = 0., 0
            for block_index in self.rng.permutation(len(blocks)):
                indices = blocks[block_index]
                batch = [examples[i] for i in indices]
                encoded, offsets, context = self.encode(batch)
                gold = np.asarray([answers[i] for i in indices])
                context_tokens = context.cpu().numpy()
                coverage = context_tokens & (offsets[..., 1] > gold[:, None, 0]) & (offsets[..., 0] < gold[:, None, 1])
                selected = np.flatnonzero(coverage.any(axis=1))
                first = coverage.argmax(axis=1)
                last = coverage.shape[1] - 1 - coverage[:, ::-1].argmax(axis=1)
                selected = selected[(offsets[selected, first[selected], 0] <= gold[selected, 0])
                                    & (offsets[selected, last[selected], 1] >= gold[selected, 1])]
                if not len(selected):
                    continue
                keep = torch.as_tensor(selected, device=self.device)
                mask = context[keep]
                labels = torch.as_tensor(coverage[selected], dtype=torch.float32, device=self.device)
                first = torch.as_tensor(first[selected], device=self.device)
                last = torch.as_tensor(last[selected], device=self.device)
                optimizer.zero_grad(set_to_none=True)
                hidden = self.encoder(**{key: value[keep] for key, value in encoded.items()}).last_hidden_state
                scores = self.head(hidden)
                starts = scores[..., 0].masked_fill(~mask, -1e4)
                ends = scores[..., 1].masked_fill(~mask, -1e4)
                joint = F.binary_cross_entropy_with_logits(scores[..., 2][mask], labels[mask])
                loss = (F.cross_entropy(starts, first) + F.cross_entropy(ends, last)) / 2 + .4 * joint
                loss.backward()
                torch.nn.utils.clip_grad_norm_(chain(self.encoder.parameters(), self.head.parameters()), 1.)
                optimizer.step()
                total_loss += float(loss.detach()) * len(selected)
                retained += len(selected)
            if not retained:
                raise ValueError("No supervised spans fit the tokenizer window")
            self.training_examples = retained
            if observer:
                observer(epoch + 1, total_loss / retained)
        return self

    def predict_candidates(self, examples, *, batch_size=96):
        import torch

        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.encoder.eval()
        self.head.eval()
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            with torch.inference_mode():
                encoded, offsets, context = self.encode(batch)
                scores = self.head(self.encoder(**encoded).last_hidden_state).cpu().numpy()
                mask = context.cpu().numpy()
            for index, (text, _) in enumerate(batch):
                original = offsets[index, mask[index]]
                if len(original):
                    choices = span_indices(*scores[index, mask[index]].T)
                    yield {f"bert_{name}": text[original[first, 0]:original[last, 1]]
                           for name, (first, last) in choices.items()}
                else:
                    yield dict.fromkeys(("bert_boundaries", "bert_membership", "bert_expected_overlap"), text.strip())
