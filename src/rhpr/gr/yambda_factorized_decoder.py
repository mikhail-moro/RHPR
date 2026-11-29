"""Item-level history attention with a shared causal SID block."""
from copy import deepcopy
from functools import partial

import torch
from torch.nn import functional as F

from rhpr.gr.ml1m_full_decoder import build_full_decoder
from rhpr.gr.yambda_item_decoder import code_embeddings, item_tape


MODES = ('sum', 'local')


def build_factorized_decoder(sids, config, seed, source, mode):
    from transformers.models.t5.modeling_t5 import T5Stack

    if sids.shape[1] != 4 or config['decoder_layers'] != 4 or mode not in MODES:
        raise ValueError('Expected a four-level SID and a D4 factorized decoder')
    model = build_full_decoder(sids, config, seed, source)
    global_stack = model.decoder.decoder
    global_stack.block = global_stack.block[:3]
    global_stack.config.num_layers = 3
    local_config = deepcopy(global_stack.config)
    local_config.num_layers = 1
    model.local_sid_stack = T5Stack(local_config)
    del model.local_sid_stack.block[0].layer[1]
    model.local_sid_stack.embed_tokens = None  # Both streams use GRID's shared SID embeddings.
    model.factorized_pooling = mode
    model.generate = partial(generate_next, model)
    return model


def local_states(model, tape):
    shape = tape.shape
    hidden = model.local_sid_stack(inputs_embeds=tape.reshape(-1, *shape[-2:]), use_cache=False)
    return hidden.last_hidden_state.reshape(shape)


def history_contexts(model, codes, observed, users):
    tape, mask = item_tape(model, codes, observed, users)
    item_state = tape.sum(dim=2)
    is_item = F.pad(observed, (1, 0))
    if model.factorized_pooling == 'local':
        item_state = torch.where(is_item.unsqueeze(-1), local_states(model, tape)[:, :, -1], item_state)
    normalized = F.rms_norm(item_state, (item_state.shape[-1],))
    tape = torch.where(is_item.unsqueeze(-1), normalized, item_state)
    return model.decoder.decoder(inputs_embeds=tape, attention_mask=mask, use_cache=False).last_hidden_state


def teacher_forced_logits(model, batch):
    targets = batch['future_ids']
    levels = targets.shape[-1]
    history = batch['input_ids'].unflatten(1, (-1, levels))
    observed = batch['attention_mask_encoder'][:, ::levels].bool()
    # The state offset gives each target the global state after its predecessor.
    # Its own SID enters this branch only as history for a subsequent target.
    items = torch.cat((history, targets[:, :-1]), dim=1)
    observed = F.pad(observed, (0, targets.shape[1] - 1), value=True)
    contexts = history_contexts(model, items, observed, batch['user_id'])[:, -targets.shape[1]:]
    prefix = code_embeddings(model, targets[:, :, :-1])
    hidden = local_states(model, torch.cat((contexts.unsqueeze(2), prefix), dim=2))
    return tuple(head(hidden[:, :, level]) for level, head in enumerate(model.decoder.decoder_mlp))


def factorized_loss(model, batch):
    targets = batch['future_ids']
    return sum(F.cross_entropy(logits.flatten(0, 1), targets[:, :, level].flatten())
               for level, logits in enumerate(teacher_forced_logits(model, batch)))


def generate_next(model, attention_mask, input_ids, user_id):
    levels = len(model.decoder.decoder_mlp)
    observed = attention_mask[:, ::levels].bool()
    context = history_contexts(model, input_ids.unflatten(1, (-1, levels)), observed, user_id)[:, -1:]
    ids = scores = None
    for level, head in enumerate(model.decoder.decoder_mlp):
        tape = context
        if level:
            tape = torch.cat((context, code_embeddings(model, ids.flatten(0, 1))), dim=1)
        logits = head(local_states(model, tape)[:, -1])
        ids, scores, _ = model._beam_search_one_step(logits, ids, scores, None, level, len(input_ids))
        if level == 0:
            context = context.repeat_interleave(model.top_k_for_generation, dim=0)
    return ids, scores


def score_target_levels(model, cases, sids, batch_size, device):
    from rhpr.gr.experiment import _model_batch

    count = len(cases[1])
    totals = torch.zeros(len(model.decoder.decoder_mlp), device=device)
    model.eval()
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            batch = _model_batch(*(a[start:start + batch_size] for a in cases), sids, device)
            targets = batch['future_ids']
            batch['future_ids'] = targets.unsqueeze(1)
            logits = teacher_forced_logits(model, batch)
            totals += torch.stack([F.cross_entropy(level_logits[:, 0], targets[:, level], reduction='sum')
                                   for level, level_logits in enumerate(logits)])
    if not torch.isfinite(totals).all():
        raise FloatingPointError('Nonfinite teacher-forced SID loss')
    return (totals / count).tolist()
