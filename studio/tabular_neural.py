"""Train a residual tabular model with learned periodic feature embeddings."""

import numpy as np


class NeuralColumns:
    """Fit numeric scaling and categorical codes on the training encoding."""

    def __init__(self, frame):
        from sklearn.preprocessing import StandardScaler

        self.numeric = list(frame.select_dtypes(exclude="category"))
        self.categorical = list(frame.select_dtypes(include="category"))
        self.scaler = None
        if self.numeric:
            values = frame[self.numeric].to_numpy(dtype=np.float32, copy=True)
            values[~np.isfinite(values)] = np.nan
            self.present = np.isfinite(values).any(axis=0)
            if self.present.any():
                self.scaler = StandardScaler().fit(values[:, self.present])
        self.cardinality = 1
        self.lookup = {}
        for name in self.categorical:
            values = frame[name].cat.codes.to_numpy(dtype=np.int32)
            observed = np.unique(values[values >= 0])
            mapping = np.zeros(len(frame[name].cat.categories) + 1, dtype=np.int32)
            mapping[observed + 1] = np.arange(self.cardinality, self.cardinality + len(observed))
            self.cardinality += len(observed)
            self.lookup[name] = mapping

    def transform(self, frame):
        if self.scaler is None:
            numeric = np.empty((len(frame), 0), dtype=np.float32)
        else:
            numeric = frame[self.numeric].to_numpy(dtype=np.float32)[:, self.present]
            missing = ~np.isfinite(numeric)
            numeric[missing] = np.nan
            numeric = self.scaler.transform(numeric)
            np.nan_to_num(numeric, copy=False)
            np.clip(numeric, -20, 20, out=numeric)
            numeric = np.column_stack((numeric, missing))
        categories = np.empty((len(frame), len(self.categorical)), dtype=np.int32)
        for i, name in enumerate(self.categorical):
            codes = frame[name].cat.codes.to_numpy(dtype=np.int32)
            categories[:, i] = self.lookup[name][codes + 1]
        return numeric, categories


def fit_tabular_neural(train, labels, prediction, *, epochs, seed, validation_labels=None):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch import nn

    encoder = NeuralColumns(train)
    x_num, x_cat = encoder.transform(train)
    p_num, p_cat = encoder.transform(prediction)
    numeric_width, category_width = x_num.shape[1], x_cat.shape[1]
    if not numeric_width and not category_width:
        raise ValueError("No usable features for neural tabular training")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.frequencies = nn.Parameter(torch.randn(numeric_width // 2, 4) * .2)
            self.embedding = nn.Embedding(encoder.cardinality, 4, padding_idx=0)
            self.input = nn.Linear(numeric_width * 5 + category_width * 4, 128)
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.BatchNorm1d(128), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
                for _ in range(2)
            ])
            self.output = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 1))

        def forward(self, numeric, categorical):
            angles = 2 * torch.pi * numeric[:, :numeric_width // 2, None] * self.frequencies
            periodic = torch.cat((angles.cos(), angles.sin()), dim=-1).flatten(1)
            hidden = self.input(torch.cat((numeric, periodic, self.embedding(categorical).flatten(1)), dim=1))
            for layer in self.blocks:
                hidden = hidden + layer(hidden)
            return self.output(hidden).squeeze(1)

    model = Network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    loss_function = nn.BCEWithLogitsLoss()
    fit_arrays = tuple(torch.as_tensor(a, device=device) for a in (x_num, x_cat, labels.astype(np.float32)))
    predict_arrays = tuple(torch.as_tensor(a, device=device) for a in (p_num, p_cat))

    def predict():
        model.eval()
        with torch.inference_mode():
            return torch.cat([
                model(predict_arrays[0][i:i + 8192], predict_arrays[1][i:i + 8192]).sigmoid().cpu()
                for i in range(0, len(p_num), 8192)
            ]).numpy()

    validation = []
    best_score, best_epoch, probabilities = -np.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x_num), device=device)
        for batch in order.tensor_split((len(order) + 4095) // 4096):
            numeric, categorical, actual = (array[batch] for array in fit_arrays)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(numeric, categorical), actual)
            loss.backward()
            optimizer.step()
        if validation_labels is not None:
            estimate = predict()
            score = float(roc_auc_score(validation_labels, estimate))
            validation.append(score)
            if score > best_score:
                best_score, best_epoch, probabilities = score, epoch, estimate
            if epoch - best_epoch >= 4:
                break
    if validation_labels is None:
        best_epoch, probabilities = epochs, predict()
    return {"probabilities": probabilities, "epochs": best_epoch, "validation_auc": validation, "device": str(device)}
