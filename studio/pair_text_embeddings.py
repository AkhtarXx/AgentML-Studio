"""Build frozen prompt-conditioned response vectors for preference comparisons."""

import numpy as np

from studio.pairwise_preference import _limited


def response_embeddings(pairs, model_path, *, threads=2, max_length=128, batch_size=112):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    prompts = [_limited(pair.prompt, 1900) for pair in pairs]
    responses = [(_limited(pair.answer_a, 1900), _limited(pair.answer_b, 1900)) for pair in pairs]
    inputs = [(prompt, answer) for prompt, sides in zip(prompts, responses, strict=True) for answer in sides]
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i][0]) + len(inputs[i][1]))
    vectors = np.empty((len(inputs), model.config.hidden_size + 1), dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            positions = order[offset:offset + batch_size]
            batch = [inputs[i] for i in positions]
            prompt, answer = zip(*batch, strict=True)
            encoded = tokenizer(list(prompt), list(answer), padding=True, truncation="longest_first",
                                max_length=max_length, return_special_tokens_mask=True, return_tensors="pt").to(device)
            content = encoded.pop("special_tokens_mask").eq(0) & encoded.attention_mask.bool()
            response_tokens = content & encoded.token_type_ids.eq(1)
            prompt_tokens = content & encoded.token_type_ids.eq(0)
            hidden = model(**encoded).last_hidden_state
            prompt_vector = (hidden * prompt_tokens.unsqueeze(-1)).sum(1) / prompt_tokens.sum(1, keepdim=True).clamp(min=1)
            answer_vector = (hidden * response_tokens.unsqueeze(-1)).sum(1) / response_tokens.sum(1, keepdim=True).clamp(min=1)
            relevance = torch.nn.functional.cosine_similarity(prompt_vector, answer_vector).unsqueeze(1)
            vectors[positions] = torch.cat([answer_vector, relevance], dim=1).cpu().numpy()
    return vectors[::2], vectors[1::2]


def embedding_comparison(answers, style):
    """Pair answer vectors with their respective statistical feature views."""
    left, right = answers
    diff = left - right
    absolute = np.abs(diff)
    return (np.concatenate([style[0], left, right, diff, absolute], axis=1),
            np.concatenate([style[1], right, left, -diff, absolute], axis=1))
