"""Fetch pinned inputs and implement the ReChorus MovieLens Top-K notebook as a script."""
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / 'data'
REV = 'c164ec4303cc20ddcfbd1b57de366a481811d1e5'
HASHES = {
    'dev': '39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80',
    'item_meta': '35a7d55fb7024b3cf7937cbc424762bc1cb5ef1f41d49f5955011effcebf144c',
    'test': '3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4',
    'train': '75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4',
}


def fetch(url, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = dest.read_bytes() if dest.exists() else urlopen(url, timeout=120).read()
    if dest.suffix == '.csv':
        content = content.replace(b'\r\n', b'\n')
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'Unexpected SHA-256: {dest}')
    dest.write_bytes(content)


def movielens():
    folder = ROOT / 'movie'
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / 'ml-1m.zip') as z:
        # MovieLens IDs are strings in the upstream notebook.
        rows = [s.decode().strip().split('::') for s in z.open('ml-1m/ratings.dat')]
        titles = {i: (t, g) for i, t, g in (
            s.decode('latin1').strip().split('::') for s in z.open('ml-1m/movies.dat'))}
    df = pd.DataFrame(rows, columns=['user_id', 'item_id', 'rating', 'time'])
    df['time'] = df.time.astype('int64')
    positive = df[df.rating >= '4'].drop(columns='rating')
    while True:
        u, i = positive.user_id.value_counts(), positive.item_id.value_counts()
        if min(u.min(), i.min()) >= 5:
            break
        positive = positive[positive.user_id.isin(u[u >= 5].index) &
                            positive.item_id.isin(i[i >= 5].index)]
    retained = df[df.user_id.isin(u.index) & df.item_id.isin(i.index)]
    days = (retained.time + 8 * 3600) // 86400  # fixed UTC+8 on all hosts
    day = days.loc[positive.index] - days.min()
    t1, t2 = int((days.max()-days.min())*.8), int((days.max()-days.min())*.9)
    train = positive[day <= t1].copy()
    rest = positive[(day > t1) & positive.user_id.isin(train.user_id) &
                    positive.item_id.isin(train.item_id)].sort_values('time', kind='stable')
    dev = rest[day.loc[rest.index] <= t2].copy()
    test = rest[day.loc[rest.index] > t2].copy()
    splits = [train, dev, test]
    for key in ['user_id', 'item_id']:
        lookup = {s: k for k, s in enumerate(sorted(train[key].unique()), 1)}
        for part in splits:
            part[key] = part[key].map(lookup)
    meta = [(v, *titles[k]) for k, v in lookup.items()]
    pd.DataFrame(meta, columns=['item_id', 'title', 'genres']).to_csv(
        folder/'item_meta.csv', sep='\t', index=False)
    pool = train.item_id.unique()
    clicked = pd.concat(splits).groupby('user_id').item_id.agg(set).to_dict()
    for seed, (phase, part) in enumerate(zip(['train', 'dev', 'test'], splits)):
        if seed:
            rng = np.random.RandomState(seed)
            neg = rng.choice(pool, size=(len(part), 99))
            for row, uid in zip(neg, part.user_id):
                used = clicked[uid].copy()
                for j in range(99):
                    while row[j] in used:
                        row[j] = rng.choice(pool)
                    used.add(row[j])
            part['neg_items'] = neg.tolist()
        print(phase, len(part), part.user_id.nunique(), part.item_id.nunique())
        part.to_csv(folder/f'{phase}.csv', sep='\t', index=False)


if __name__ == '__main__':
    for name, digest in HASHES.items():
        fetch(f'https://raw.githubusercontent.com/THUwangcy/ReChorus/{REV}/data/'
              f'Grocery_and_Gourmet_Food/{name}.csv', ROOT/'grocery'/f'{name}.csv', digest)
    fetch('https://files.grouplens.org/datasets/movielens/ml-1m.zip', ROOT/'ml-1m.zip',
          'a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20')
    movielens()
