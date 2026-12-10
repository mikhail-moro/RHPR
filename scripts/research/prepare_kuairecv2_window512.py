"""Stream projected fields from the two public KuaiRecV2 source tables."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

def scan(kind, dst, cohort=None):
    columns = ('user', 'item', 'time_ms', 'is_long_view') if kind=='event' else ('item_id','sid_list')
    types = dict(user=pa.int32(),item=pa.int32(),time_ms=pa.int64(),is_long_view=pa.int8()) if kind=='event' else {
        'item_id':pa.float64(),'sid_list':pa.string()}
    reader=csv.open_csv(sys.stdin.buffer,read_options=csv.ReadOptions(block_size=4*1024*1024),
                        parse_options=csv.ParseOptions(delimiter='\t',quote_char=False),
                        convert_options=csv.ConvertOptions(include_columns=columns,column_types=types))
    expected=0
    observed=0
    with open(dst, 'wb') as out:
        for batch in reader:
            expected+=len(batch)
            if kind=='event':
                user,item,timestamp,long= (batch[i].to_numpy() for i in range(4))
                keep=long==1
                if cohort is not None:
                    keep &= cohort[user]
                result=np.empty(int(keep.sum()),dtype=[('u','<i4'),('i','<i4'),('t','<i8')])
                result['u']=user[keep]; result['i']=item[keep]; result['t']=timestamp[keep]
            else:
                ids=batch[0].to_numpy()
                assert np.isfinite(ids).all() and (ids==ids.astype(np.int32)).all()
                result=np.empty(len(batch),dtype=[('i','<i4'),('sid','<i2',(8,))])
                result['i']=ids.astype(np.int32)
                values=batch[1]
                # Parse only the compact SID text. Empty or malformed rows are made explicit.
                lengths=pc.count_substring(values,pattern=',').to_numpy(zero_copy_only=False)
                good=(lengths==7)&~values.is_null().to_numpy(zero_copy_only=False)
                result['sid'].fill(-1)
                if good.any():
                    text=','.join(values.filter(pa.array(good)).to_pylist())
                    arr=np.fromstring(text,sep=',',dtype=np.int16)
                    assert arr.size==8*good.sum()
                    result['sid'][good]=arr.reshape(-1,8)
            observed+=len(result)
            result.tofile(out)
    print(dst,expected,observed)

def eligible_events(events):
    """Match the pre-SID minimum-history filter used by the source audit."""
    ordered = np.lexsort((events['t'], events['u']))
    users = events['u'][ordered]
    times = events['t'][ordered]
    boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)]
    keep = np.zeros(len(events), dtype=bool)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        history = times[start:end]
        val_pos = history.searchsorted(history[-1]) - 1
        if val_pos >= 0 and history.searchsorted(history[val_pos]) >= 256:
            keep[ordered[start:end]] = True
    return events[keep]


def catalogue(parts):
    matrix=np.concatenate(parts)
    matrix.sort(order='i',kind='stable')
    valid=(matrix['sid']>=0).all(axis=1)
    matrix=matrix[valid]
    items=matrix['i']
    sids=matrix['sid'].copy()
    if np.any(items[1:]<=items[:-1]):
        raise ValueError('Duplicate KuaiRecV2 metadata item IDs')
    if sids.max()>=512:
        raise ValueError(f'Unexpected released code greater than 511: {int(sids.max())}')
    unique, first, counts=np.unique(sids,axis=0,return_index=True,return_counts=True)
    overflow=int(len(sids)-len(unique))
    if not overflow:
        return items,sids,0
    # Keep the canonical path on the lowest item ID and repair only duplicate finals.
    restore=np.ones(len(sids),dtype=bool)
    restore[first]=False
    weights=np.uint64(1)<< (np.arange(7,dtype=np.uint64)*9)
    prefix=(sids[:,:7].astype(np.uint64)*weights).sum(axis=1)
    order=np.argsort(prefix,kind='stable')
    sorted_prefix=prefix[order]
    for index in np.flatnonzero(restore):
        lo,hi=np.searchsorted(sorted_prefix,prefix[index],side='left'),np.searchsorted(sorted_prefix,prefix[index],side='right')
        siblings=order[lo:hi]
        used=np.zeros(512,dtype=bool)
        used[sids[siblings[~restore[siblings]],7]]=True
        available=np.flatnonzero(~used)
        if not len(available):
            raise ValueError('KuaiRecV2 duplicate full SIDs exceed one 512-way prefix')
        sids[index,7]=available[0]
        restore[index]=False
    assert len(np.unique(sids,axis=0))==len(sids)
    return items,sids,overflow


def cases(events, items, history_items=64):
    item_row=np.searchsorted(items,events['i'])
    matched=(item_row<len(items))&(items[item_row.clip(max=len(items)-1)]==events['i'])
    missing=int((~matched).sum())
    users=events['u'][matched]
    codes=item_row[matched].astype(np.int32)
    times=events['t'][matched]
    order=np.lexsort((times, users))
    users,codes,times=users[order],codes[order],times[order]
    boundaries=np.r_[0,np.flatnonzero(users[1:]!=users[:-1])+1,len(users)]
    store={name:[[],[],[]] for name in ('train','validation','test')}
    full_train=0
    for start,end in zip(boundaries[:-1],boundaries[1:],strict=True):
        train_time=times[start:end]
        val_pos=train_time.searchsorted(train_time[-1])-1
        if val_pos<0:
            continue
        train_end=train_time.searchsorted(train_time[val_pos])
        if train_end<256:
            continue
        values=codes[start:end]
        uid=users[start]
        train_width = history_items - 7
        prefix = values[max(0, train_end - 8 - train_width):train_end - 8]
        if len(prefix) < train_width:
            prefix = np.pad(prefix, (train_width - len(prefix), 0), constant_values=-1)
        variants=(('train',prefix,values[train_end-8:train_end]),
                  ('validation',values[train_end-history_items:train_end],values[val_pos]),
                  ('test',np.r_[values[train_end-history_items+1:train_end],values[val_pos]],values[-1]))
        for name,ctx,target in variants:
            for column,x in zip(store[name],(ctx,uid,target),strict=True):
                column.append(x)
        full_train+=train_end>=264
    return {f'{name}_{key}':np.array(column,dtype=np.int32)
            for name,split in store.items()
            for key,column in zip(('contexts','users','targets'),split,strict=True)},missing,full_train


def prepare(root,output):
    output.mkdir(exist_ok=True,parents=True)
    catalog=[np.fromfile(root/f'day{day}.sids',dtype=[('i','<i4'),('sid','<i2',(8,))]) for day in range(1,9)]
    items,sids,collisions=catalogue(catalog)
    data=np.concatenate([np.fromfile(root/f'day{day}.events',dtype=[('u','<i4'),('i','<i4'),('t','<i8')])
                         for day in (7,8)])
    data=eligible_events(data)
    arrays,missing,full_train=cases(data,items)
    arrays['sids']=sids
    pack=output/'kuai-window512.npz'
    np.savez_compressed(pack,**arrays)
    manifest=dict(source_revision='3ee6b54390b6356c4f98e0d55c7e09b08edaafd1',
                  source='cxcx2333/KuaiRecV2',interaction_files=['interaction_day7.tsv','interaction_day8.tsv'],
                  event_flag='is_long_view',catalogue_metadata_parts=8,metadata_rows_raw=sum(map(len,catalog)),
                  catalogue_items=len(items),matched_cohort_events=len(data)-missing,missing_sid_events=missing,
                  sid_levels=8,codebook_size=512,colliding_complete_sids_reassigned=collisions,
                  cohort_min_history_before_validation=256,history_tokens=512,
                  train_targets_by_user=8,users=len(arrays['train_users']),train_slots=arrays['train_targets'].size,
                  users_with_full_2048_before_earliest_target=int(full_train),
                  source_data_policy='One last row from each of the two latest distinct timestamps; other rows at held-out times excluded.',
                  input_sha256=hashlib.file_digest(pack.open('rb'),'sha256').hexdigest())
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest='step', required=True)
    stream = steps.add_parser('scan')
    stream.add_argument('kind', choices=('event', 'item'))
    stream.add_argument('destination', type=Path)
    stream.add_argument('--cohort', type=Path)
    package = steps.add_parser('pack')
    package.add_argument('scans', type=Path)
    package.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.step == 'scan':
        scan(args.kind, args.destination, np.load(args.cohort) if args.cohort else None)
    else:
        prepare(args.scans, args.output)
