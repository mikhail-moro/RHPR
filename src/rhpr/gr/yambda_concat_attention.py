"""Joint readout normalization over W8 and a compact level-aligned LIA bank."""
import torch
from torch.nn import functional as F

from rhpr.gr.ml1m_window_tiger import SID_LEVELS


def concat_layout(mask, cached_length, *, generation_level=None, level_aligned=True):
    """Keep the original T5 coordinates when selecting LIA cache columns."""
    device = mask.device
    queries, keys = mask.shape[-2:]
    rows = torch.arange(queries, device=device)
    if not level_aligned:
        groups = rows.reshape(-1, SID_LEVELS).T if generation_level is None else (rows,)
        return tuple((group, None, mask.index_select(2, group)) for group in groups)
    first_boundary = cached_length if generation_level is None else cached_length - generation_level
    starts = mask[:, 0, 0, :first_boundary].int().argmax(dim=-1)
    positions = torch.arange(first_boundary, device=device)
    special = starts[:, None] + torch.arange(2, device=device)
    prefix = torch.arange(first_boundary, keys, device=device).expand(mask.shape[0], -1)
    layout = []
    levels = range(SID_LEVELS) if generation_level is None else (generation_level,)
    for level in levels:
        selected_rows = rows[level::SID_LEVELS] if generation_level is None else rows
        # Left padding is counted in whole SIDs, so the first raw SID still starts at 2 mod 4.
        aligned = positions[2 + level::SID_LEVELS].expand(mask.shape[0], -1)
        columns = torch.cat((special, aligned, prefix), dim=-1)
        # USER/BOS can sit on two of the aligned slots in a padded row. Keep only the explicit copy.
        distinct = torch.cat((torch.ones_like(special, dtype=torch.bool),
                              aligned > starts[:, None] + 1, torch.ones_like(prefix, dtype=torch.bool)), dim=-1)
        visible = mask.index_select(2, selected_rows).gather(
            -1, columns[:, None, None, :].expand(-1, 1, len(selected_rows), -1))
        layout.append((selected_rows, columns, visible & distinct[:, None, None, :]))
    return tuple(layout)


def project_cached(branch, hidden, cache):
    attn = branch.SelfAttention
    states = branch.layer_norm(hidden)
    shape = (*hidden.shape[:2], attn.n_heads, attn.key_value_proj_dim)
    q, k, v = (projection(states).view(shape).transpose(1, 2) for projection in (attn.q, attn.k, attn.v))
    k, v = cache.update(k, v, attn.layer_idx)
    return q, k, v


def select_memory(tensor, columns):
    return tensor.gather(2, columns[:, None, :, None].expand(-1, tensor.shape[1], -1, tensor.shape[-1]))


def concat_delta(branches, hidden, mask, position_bias, cache, layout):
    w8, lia = branches
    qw, kw, vw = project_cached(w8, hidden, cache)
    ql, kl, vl = project_cached(lia, hidden, cache)
    bw, bl = position_bias.split(w8.SelfAttention.n_heads, dim=1)
    delta = torch.zeros_like(hidden)
    for rows, columns, lia_visible in layout:
        q_w = qw.index_select(2, rows)
        q_l = ql.index_select(2, rows)
        bias_l = bl.index_select(2, rows)
        k_l, v_l = kl, vl
        if columns is not None:
            k_l = select_memory(kl, columns)
            v_l = select_memory(vl, columns)
            bias_l = bias_l.expand(hidden.shape[0], -1, -1, -1).gather(
                -1, columns[:, None, None, :].expand(-1, bl.shape[1], len(rows), -1))
        logits_w = (q_w @ kw.transpose(-1, -2)).float() * w8.SelfAttention.scaling + bw.index_select(2, rows)
        logits_l = (q_l @ k_l.transpose(-1, -2)).float() * lia.SelfAttention.scaling + bias_l
        logits_w = logits_w.masked_fill(~mask.index_select(2, rows), -torch.inf)
        logits_l = logits_l.masked_fill(~lia_visible, -torch.inf)
        # A single normalization over both banks. Keep the two learned output
        # projections and the overall residual scale of the fixed-sum control.
        weights = torch.softmax(torch.cat((logits_w, logits_l), dim=-1), dim=-1)
        weights = F.dropout(weights, p=w8.SelfAttention.dropout, training=w8.training).to(vw.dtype)
        weights_w, weights_l = weights.split((kw.shape[-2], k_l.shape[-2]), dim=-1)
        out_w = (weights_w @ vw).transpose(1, 2).flatten(2)
        out_l = (weights_l @ v_l).transpose(1, 2).flatten(2)
        merged = 2 * (w8.dropout(w8.SelfAttention.o(out_w)) + lia.dropout(lia.SelfAttention.o(out_l)))
        delta = delta.index_copy(1, rows, merged.to(hidden.dtype))
    return delta
