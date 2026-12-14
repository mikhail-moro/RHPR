"""GRID's SID heads over one causal stream of observed items and target codes."""
from functools import partial

from rhpr.gr.ml1m_window_tiger import SID_LEVELS, TARGETS_PER_USER


def build_full_decoder(sids, config, seed, source):
    from rhpr.gr.grid import build_grid_generator

    model = build_grid_generator(sids, config, seed, 'cpu', source)
    # GRID also registers its original T5 encoder under the base module.
    del model.model
    del model.encoder
    # Pinned T5Stack uses block.layer[0] for self-attention and [-1] for FFN.
    # The cross-attention branch is only taken when encoder memory is supplied.
    for block in model.decoder.decoder.block:
        del block.layer[1]
    model.generate = partial(generate_next, model)
    return model


def embed_prefix(model, codes, observed, user_id):
    import torch

    shifted = model._add_repeating_offset_to_rows(
        codes, model.num_embeddings_per_hierarchy, model.num_hierarchies, observed)
    embedding = model.get_embedding_table('decoder')(shifted)
    user = model.user_embedding(user_id.reshape(-1) % model.user_embedding.num_embeddings)
    bos = model.decoder.bos_token.expand(len(codes), -1)
    prefix = torch.stack((user, bos), dim=1)

    # Insert USER/BOS just before the first observed SID. Keeping padding
    # before both tokens preserves their relative distances on ragged histories.
    prefix_slots = (observed == 0).sum(dim=1, keepdim=True) + torch.arange(2, device=codes.device)
    tape = torch.cat((torch.zeros_like(prefix), embedding), dim=1)
    tape = tape.scatter(1, prefix_slots.unsqueeze(-1).expand_as(prefix), prefix)
    mask = torch.cat((torch.zeros_like(prefix_slots), observed), dim=1).scatter(1, prefix_slots, 1)
    return tape, mask


def target_hidden(model, batch, mask_builder=None):
    import torch

    labels = batch['future_ids'].flatten(1)
    shifted_targets = labels[:, :-1]
    codes = torch.cat((batch['input_ids'], shifted_targets), dim=1)
    observed = torch.cat((batch['attention_mask_encoder'], torch.ones_like(shifted_targets)), dim=1)
    tape, mask = embed_prefix(model, codes, observed, batch['user_id'])
    if mask_builder is not None:
        mask = mask_builder(mask, tape.shape[1])
    hidden = model.decoder(sequence_embedding=tape, attention_mask=mask,
                           encoder_output=None, encoder_attention_mask=None, past_key_values=None)
    return hidden[:, -TARGETS_PER_USER * SID_LEVELS:].reshape(-1, SID_LEVELS, hidden.shape[-1])


def full_decoder_loss(model, batch, mask_builder=None):
    import torch.nn.functional as F

    hidden = target_hidden(model, batch, mask_builder=mask_builder)
    labels = batch['future_ids'].reshape(-1, SID_LEVELS)
    return sum(F.cross_entropy(head(hidden[:, level]), labels[:, level])
               for level, head in enumerate(model.decoder.decoder_mlp))


def generate_next(model, attention_mask, input_ids, user_id, mask_builder=None, history_prefill=None,
                  item_history_cache=None, generation_readout=None, *, shared_beam_cache=False, reorder_probe=None,
                  stage_probe=None):
    import torch

    if shared_beam_cache and (model.training or torch.is_grad_enabled() or mask_builder is not None
                              or generation_readout is not None):
        raise ValueError('Shared beam cache requires eval mode, disabled gradients and dense generation readout')

    tape, mask = embed_prefix(model, input_ids, attention_mask, user_id)
    if item_history_cache is not None:
        cache = item_history_cache(model, tape, mask)
        mask = torch.nn.functional.pad(mask, (0, 1), value=1)
        start = model.decoder.bos_token.expand(tape.shape[0], 1, -1)
        hidden, cache = model.decoder(sequence_embedding=start, attention_mask=mask,
                                      encoder_output=None, encoder_attention_mask=None,
                                      use_cache=True, past_key_values=cache)
    elif history_prefill is None:
        route = mask if mask_builder is None else mask_builder(mask, tape.shape[1])
        hidden, cache = model.decoder(sequence_embedding=tape, attention_mask=route,
                                      encoder_output=None, encoder_attention_mask=None,
                                      use_cache=True, past_key_values=None)
    else:
        hidden, cache = history_prefill(model, tape, mask)
    if stage_probe:
        stage_probe('prefill')
    batch_size = len(input_ids)
    beam = model.top_k_for_generation
    ids, scores, _ = model._beam_search_one_step(
        model.decoder.decoder_mlp[0](hidden[:, -1]), None, None, None, 0, batch_size)
    if stage_probe:
        stage_probe('first_selection')
    if shared_beam_cache:
        from rhpr.gr.shared_beam_cache import SharedBeamCache

        cache = SharedBeamCache(cache, mask, beam, model.num_hierarchies - 1)
    if reorder_probe is not None:
        cache.reorder_cache = reorder_probe(cache.reorder_cache)
    if not shared_beam_cache:
        cache.reorder_cache(torch.arange(batch_size, device=input_ids.device).repeat_interleave(beam))
        mask = mask.repeat_interleave(beam, dim=0)
    if stage_probe:
        stage_probe('cache_setup')
    embedding = model.get_embedding_table('decoder')
    for level in range(1, model.num_hierarchies):
        last_code = ids[:, :, -1].reshape(-1, 1) + (level - 1) * model.num_embeddings_per_hierarchy
        if not shared_beam_cache:
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        inputs = embedding(last_code)
        if shared_beam_cache:
            hidden = cache.readout(model.decoder.decoder, inputs)
        elif generation_readout is None:
            route = mask if mask_builder is None else mask_builder(mask, 1)
            hidden, cache = model.decoder(sequence_embedding=inputs, attention_mask=route,
                                          encoder_output=None, encoder_attention_mask=None,
                                          use_cache=True, past_key_values=cache)
        else:
            hidden, cache = generation_readout(model, inputs, mask, cache, level)
        ids, scores, cache = model._beam_search_one_step(
            model.decoder.decoder_mlp[level](hidden[:, -1]), ids, scores, cache, level, batch_size)
    return ids, scores
