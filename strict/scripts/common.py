"""Paths, the per-category training and retrieval parameters and the pinned upstream source."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'strict'
REPO = ROOT / 'reference/official'
REV = '7dcf95ce9e08601810efdd1c850ed6dada5f97c2'
sys.path[:0] = [str(BASE/'vendor'), str(ROOT/'ReChorus/src'), str(REPO)]
STATS = {r['category'].split('_')[0]:r for r in json.loads((ROOT/'audit/datasets_check.json').read_text())}
# Semantic ID length, learning rate, graph width, neighbors and rounds.
PARAMS = dict(Sports=(16,.003,100,30,5), Beauty=(32,.01,20,200,3),
              Toys=(16,.003,200,20,3), CDs=(64,.001,20,500,5))

def folder(ds):
    d=BASE/'data'/ds
    d.mkdir(parents=True,exist_ok=True)
    return d

def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for block in iter(lambda:fp.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def write(f,data):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(f)

def save(f,x):
    tmp=f.with_suffix('.tmp.npy')
    np.save(tmp,x)
    tmp.replace(f)

def upstream(file, names, **extern):
    """Only use named definitions of the fixed release without importing optional dependencies."""
    name=f'genrec/{file}.py'
    source = subprocess.check_output(['git','-C',str(REPO),'show',f'{REV}:{name}'])
    tree=ast.parse(source)
    nodes=[x for x in ast.walk(tree) if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
    assert len(nodes)==len(names)
    ns=dict(extern)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),name,'exec'),ns)
    return SimpleNamespace(**{n:ns[n] for n in names})
