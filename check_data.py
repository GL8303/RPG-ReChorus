"""Cross-check the compact runner against ReChorus's native Dataset and the input files."""
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import torch
from run import ROOT, OUT, H, SeqReader, load, build


def audit(name):
    parts, seen = load(name)
    reader = SeqReader(SimpleNamespace(dataset=name, path=str(ROOT/'data'), sep='\t'))
    model = build('GRU4Rec', name, seen)
    summary = {}
    for phase, (x, length, y, uid) in parts.items():
        frame = reader.data_df[phase]
        assert not frame.duplicated(['user_id','item_id','time']).any()
        native = model.Dataset(model, reader, phase)
        if phase == 'train':
            native.data['neg_items'] = np.ones((len(x),1),dtype=int)
        assert len(native) == len(x)
        for idx in np.linspace(0,len(x)-1,101,dtype=int):
            ref = native._get_feed_dict(idx)
            assert uid[idx].item() == ref['user_id']
            assert length[idx].item() == ref['lengths']
            np.testing.assert_array_equal(ref['history_items'], x[idx,:length[idx]].numpy())
            np.testing.assert_array_equal(ref['item_id'][:y.size(1)], y[idx].numpy())
        pos = frame.position.to_numpy()
        users = frame.user_id.to_numpy()
        assert all(reader.user_his[u][i][0] == target for u,i,target in zip(users,pos,frame.item_id))
        ties = sum(i>0 and reader.user_his[u][i-1][1] == t for u,i,t in zip(users,pos,frame.time))
        summary[phase] = dict(interactions=len(frame), targets=len(native), ties=int(ties),
                              users=int(frame.user_id.nunique()), checked=101)
        if phase != 'train':
            duplicates = int((np.diff(np.sort(y.numpy(),axis=1),axis=1)==0).any(axis=1).sum())
            overlaps = sum(bool(set(row[1:]) & (reader.train_clicked_set[u] |
                            reader.residual_clicked_set[u])) for u,row in zip(uid.tolist(), y.tolist()))
            summary[phase].update(duplicate_rows=duplicates, negatives_overlap=overlaps)
    # Positions must progress across phases for each user, including tied timestamps.
    all_rows = pd.concat([reader.data_df[p][['user_id','position']] for p in parts])
    assert (all_rows.groupby('user_id').cumcount() == all_rows.position).all()
    print(name, summary, flush=True)
    (OUT/f'{name}_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name in ('grocery','movie'):
        audit(name)
