"""Local SID queries followed by causal attention isolated by SID level."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from rhpr.gr.ml1m_window_tiger import SID_LEVELS
from rhpr.gr.sid_study import state_digest
from rhpr.gr.yambda_prefill_finetune import grouped_readout, prefill_mask, sid_loss, target_tape

W4_CONTROL = 'item_w4_d4_101'
TRIALS = {W4_CONTROL: None, 'sid_query_lia_d4_101': 'sid', 'learned_query_lia_d4_101': 'learned'}


class LocalSIDQueries(nn.Module):
    def __init__(self, width, learned_queries):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(SID_LEVELS, 2 * SID_LEVELS))
        if learned_queries:
            self.queries = nn.Parameter(torch.empty(SID_LEVELS, width))
            nn.init.normal_(self.queries, std=width ** -0.5)
        else:
            self.register_parameter('queries', None)

    def forward(self, tape, observed):
        batch, positions, width = tape.shape
        item_count, remainder = divmod(positions - 2, SID_LEVELS)
        if remainder:
            raise ValueError('Local queries require complete historical SIDs')
        # USER/BOS move with left padding, so presence alone does not identify a SID.
        first_sid = (~observed.bool()).sum(dim=1, keepdim=True) + 2
        valid = torch.arange(2, positions, device=tape.device)[None] >= first_sid
        valid = valid.reshape(batch, item_count, SID_LEVELS)
        items = self.norm(tape[:, 2:].reshape(batch, item_count, SID_LEVELS, width))
        previous = F.pad(items[:, :-1], (0, 0, 0, 0, 1, 0))
        context = torch.cat((previous, items), dim=2).flatten(0, 1)
        previous_valid = F.pad(valid[:, :-1], (0, 0, 1, 0))
        visible = torch.cat((previous_valid, valid), dim=-1).flatten(0, 1)
        first_key = torch.arange(2 * SID_LEVELS, device=tape.device) == 0
        visible = visible | (~visible.any(dim=-1, keepdim=True) & first_key)
        query = items.flatten(0, 1)
        if self.queries is not None:
            query = self.norm(self.queries).expand_as(query)
        query = self.q(query).unsqueeze(1)
        bias = self.position_bias.to(query.dtype)[None, None].masked_fill(
            ~visible[:, None, None, :], float('-inf'))
        delta = F.scaled_dot_product_attention(
            query, self.k(context).unsqueeze(1), self.v(context).unsqueeze(1), attn_mask=bias)
        delta = self.o(delta.squeeze(1)).reshape(batch, item_count * SID_LEVELS, width)
        delta = F.pad(delta, (0, 0, 2, 0))
        raw_slots = F.pad(valid.flatten(1), (2, 0))
        return torch.where(raw_slots[..., None], tape + delta, tape)


def history_cache(model, tape, observed, *, local_queries):
    if local_queries:
        tape = model.local_sid_queries(tape, observed)
    mask = prefill_mask(observed, tape.shape[1], window_items=0 if local_queries else 4,
                        same_level=local_queries, dense_boundary=False)
    _, cache = model.decoder(sequence_embedding=tape, attention_mask=mask, encoder_output=None,
                             encoder_attention_mask=None, use_cache=True, past_key_values=None)
    return cache


def item_target_states(model, batch, *, cache_history):
    tape, observed = target_tape(model, batch)
    _, length, width = tape.shape
    prefix_codes = SID_LEVELS - 1
    complete_history_length = length - prefix_codes
    cache = cache_history(model, tape[:, :complete_history_length], observed[:, :complete_history_length])
    target_queries = batch['future_ids'].shape[1] * SID_LEVELS
    within = torch.arange(target_queries, device=tape.device)
    offsets = within % SID_LEVELS
    positions = torch.arange(complete_history_length, device=tape.device)
    # Each complete prior item is visible. The start query occupies the next
    # position and the generated SID prefix follows it in the readout cache.
    queries = length - target_queries + 1 + within
    history_end = queries - offsets
    visible = (positions < history_end[:, None]) & observed[:, None, :complete_history_length].bool()
    groups = within // SID_LEVELS
    causal_prefix = (groups[:, None] == groups) & (within[:, None] >= within)
    mask = torch.cat((visible, causal_prefix.expand(tape.shape[0], -1, -1)), dim=-1)[:, None]
    grouped = tape[:, -target_queries:].reshape(tape.shape[0], -1, SID_LEVELS, width)
    start = model.decoder.bos_token.expand_as(grouped[:, :, :1])
    readout = torch.cat((start, grouped[:, :, 1:]), dim=2).flatten(1, 2)
    return grouped_readout(model, readout, mask, cache, positions, queries)


def item_training_loss(model, batch, *, cache_history):
    return sid_loss(model, item_target_states(model, batch, cache_history=cache_history), batch['future_ids'])


def configure(model, trial, seed):
    kind = TRIALS[trial]
    details = {'item_boundary_readout': True, 'local_query_kind': kind or 'window4'}
    if kind is not None:
        torch.manual_seed(seed)
        width = model.decoder.decoder.config.d_model
        model.local_sid_queries = LocalSIDQueries(width, learned_queries=kind == 'learned')
        details['local_shared_initialization_sha256'] = state_digest({
            name: value for name, value in model.local_sid_queries.named_parameters() if name != 'queries'
        })
    torch.manual_seed(seed)
    cache = partial(history_cache, local_queries=kind is not None)
    return details, cache
