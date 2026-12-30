"""Read saved rankings, validate reported comparisons and write LaTeX table rows."""
from pathlib import Path
import csv, json, sys
import numpy as np
from strict.scripts.common import PARAMS, sha
from scripts.summarize import paired_bootstrap, ndcg

root=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/"tables"
out.mkdir(parents=True,exist_ok=True)

def data(p):
    return json.loads(p.read_text(encoding="utf8"))

def rows(p):
    with (root/p).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def save(name,lines):
    (out/(name+".tex")).write_text("\n".join(lines)+"\n",encoding="utf8")

def line(*cells):
    return " & ".join(map(str,cells))+r" \\"

def metrics(r):
    return [(r<=5).mean(),ndcg(r,5).mean(),(r<=10).mean(),ndcg(r).mean()]

names=list(PARAMS)
source=rows('audit/paper_table2.csv')
labels=[r['模型'] for r in source]
paper=np.array([[float(r[d+' '+k]) for d in names for k in ('R5','N5','R10','N10')] for r in source])
assert labels[-1]=='RPG' and len(labels)==12
table3={(a['数据集'],a['变体']):float(a['论文 N10']) for a in rows('audit/paper_table3.csv')}
def block(values,models):
    lines=[]
    for i,(name,row) in enumerate(zip(models,values)):
        if i==11:lines.append(r"\midrule")
        cells=[]
        for j,v in enumerate(row):
            fmt=f"{v:.4f}"
            if i<11 and v==np.max(values[:11,j]):fmt=r"\textbf{"+fmt+"}"
            cells.append(fmt)
        lines.append(line(name,*cells))
    return lines

stats=data(root/'audit/datasets_check.json')
datasets,settings,main,visits,comparison,longid,all_scores=[],[],[],[],[],[],[]
changes={'随机码':('random','full'),'残差量化':('rq','full'),'无投影头':('openai','none'),'共享投影头':('openai','shared')}
variants={label:[] for label in ['完整模型',*changes]}
sizes=[4,8,16,32,64]
for i,ds in enumerate(names):
    m,lr,b,k,q=PARAMS[ds]
    st=stats[i]
    split=data(root/f'audit/{ds}.json')
    assert st['category'].startswith(ds) and not split['errors']
    assert (split['users'],split['items'],split['events'])==(st['users'],st['items'],st['interactions'])
    assert st['excluding_test']==st['interactions']-st['users']
    datasets.append(line(ds,*[f"{st[key]:,}" for key in ('users','items','excluding_test')],f"{st['interactions']/st['users']:.2f}"))
    settings.append([m,f"{lr:.3f}",'0.03',b,k,q])
    def result(digits,enc='openai',head='full'):
        p=root/'strict/runs'/ds/f'RPG-{enc}-{digits}-{head}_lr{lr:g}_s2024'
        a=data(p/'result.json')
        assert (a['digits'],a['lr'],a['b'],a['k'],a['q'],a['temperature'],a['seed'])==(digits,lr,b,k,q,.03,2024)
        assert a['split_hash']==split['split_hash'] and a['ranks']==sha(p/'ranks.npz')
        code=root/'strict/data'/ds/f'{enc}_{digits}.npy'
        if code.exists():assert sha(code)==a['code_hash']
        epoch=max(rows(p/'history.csv'),key=lambda r:float(r['val_NDCG10']))
        assert int(epoch['epoch'])==a['best']
        with np.load(p/'ranks.npz') as z:
            test=z['test'].astype(int)
            assert len(test)==st['users'] and 1<=test.min()<=test.max()<=11
            assert abs(ndcg(z['val'].astype(int)).mean()-float(epoch['val_NDCG10']))<1e-9
            vals=metrics(test)
        np.testing.assert_allclose(vals,[a['metrics']['test'][key] for key in ('Recall@5','NDCG@5','Recall@10','NDCG@10')],atol=1e-10)
        return a,vals
    runs={n:result(n) for n in sizes}
    a,score=runs[m]
    all_scores.extend(score)
    main.append(line(ds,a['best'],*[f'{v:.5f}' for v in score]))
    n=a['visited']
    assert abs(n/st['items']-a['visited_fraction'])<1e-10
    visits.append(line(ds,f"{st['items']:,}",f'{b*k*q:,}',f'{n:,.2f}',f"{100*n/st['items']:.2f}"))
    vals=[runs[n][1][-1] for n in sizes]
    longid.append(line(ds,*[r'\textbf{'+f'{v:.5f}'+'}' if v==max(vals) else f'{v:.5f}' for v in vals]))
    col=paper[:-1,4*i+3]
    winner=labels[int(col.argmax())]
    gain=(score[-1]/col.max()-1)*100
    peak_gain=(max(vals)/col.max()-1)*100
    comparison.append(line(ds,winner,f'{col.max():.5f}',f'{score[-1]:.5f}',f'{gain:+.2f}'+r'\%',sizes[np.argmax(vals)],f'{max(vals):.5f}',f'{peak_gain:+.2f}'+r'\%'))
    print(ds, 'NDCG@10',score[-1], 'peak length',sizes[np.argmax(vals)],max(vals),'gain',gain)
    variants['完整模型'].extend([paper[-1,4*i+3],score[-1]])
    for label,(enc,head) in changes.items():
        variants[label].extend([table3[ds,label],result(m,enc,head)[1][-1]])
    if ds=='Sports':
        sports_weight=a['weight']
        with np.load(root/f'strict/runs/Sports/{a["model"]}_lr{lr:g}_s2024/differences.npz') as z:
            assert len(z['digits'])==st['users']*45
            for j in (12,14,16):
                mask=z['digits']==j
                print(j,mask.sum(),z['gap'][mask].mean())
fields=[r'码长 \(m\)','学习率',r'温度 \(\tau\)',r'搜索宽度 \(b\)',r'近邻数 \(k\)',r'传播轮数 \(q\)']
save('settings',[(r'\midrule'+'\n' if j==3 else '')+line(fields[j],*v) for j,v in enumerate(zip(*settings))])
save('variants',[line(key,*[f'{v:.4f}' for v in values])+(('\n'+r'\midrule') if key=='完整模型' else '') for key,values in variants.items()])
for name,tab in [('main',main),('datasets',datasets),('visits',visits),('comparison',comparison),('longid',longid)]:save(name,tab)
for cutoff,offset in [(5,0),(10,2)]:
    cols=[4*i+j for i in range(4) for j in (offset,offset+1)]
    save('published'+str(cutoff),block(np.vstack([paper,all_scores])[:,cols],labels[:-1]+['RPG 原文','RPG 复现']))
v=np.array(all_scores)[3::4]
print('Mean gain over original baselines',np.mean(v/paper[:-1,3::4].max(0)-1),'MAPE',np.mean(abs(v/paper[-1,3::4]-1)))
speed=[]
measurements=[]
for model in ('SASRec','VQ-Rec','TIGER','RPG'):
    timing={}
    for n in [20000,30000,50000,80000,100000,200000,300000,500000]:
        a=data(root/f'issue8/efficiency/{model}_{n:06d}.json')
        assert (a['model'],a['items'],a['batch'],a['users'])==(model,n,32,35598)
        assert a['seconds']>0 and a['MiB']>0
        if model=='RPG':
            assert a['weight']==sports_weight and (a['b'],a['k'],a['q'])==PARAMS['Sports'][2:]
        timing[n]=a
        measurements.append([model,n,a['seconds'],a['MiB']])
    speed.append(line(model,*[f'{timing[n][k]:.2f}' for k in ('seconds','MiB') for n in (20000,100000,500000)]))
save('speed',speed)
save('scales',[line(f'{n//10000}',*[f'{r[j]:.2f}' for j in [2,3] for r in measurements if r[1]==n]) for n in timing])
with (out/'efficiency.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['model','items','seconds','peak_delta_MiB'])
    w.writerows(measurements)

course,graph=[],[]
for i,ds in enumerate(["Grocery_and_Gourmet_Food","MovieLens_1M"]):
    label=["Grocery","MovieLens"][i]
    base=root/"results"/ds
    if i:
        for tab in [course,graph]:tab.append(r"\midrule")
    results={}
    keys=None
    for model in ("GRU4Rec","SASRec","RPG16"):
        full,sample,epochs=[],[],[]
        for seed in (2024,2025,2026):
            d=base/model/str(seed)
            rec=data(d/"metrics.json")
            epoch=max(rows(d/"train.csv"),key=lambda row:float(row['dev_NDCG10']))
            assert int(epoch["epoch"])==rec["best_epoch"]
            epochs.append(str(rec["best_epoch"]))
            with np.load(d/"ranks.npz") as z:
                fields=("group","query") if "group" in z else ("user_id","position","target")
                idx=np.stack([z[k] for k in fields])
                if keys is None:keys=idx
                np.testing.assert_array_equal(keys,idx)
                for mode,values in [("full",full),("sampled",sample)]:
                    r=z[mode].astype(int)
                    assert abs(ndcg(r).mean()-rec["test"][mode]["NDCG@10"])<1e-10
                    values.append(r)
        a,b=np.stack(full),np.stack(sample)
        results[model]=(a,b)
        sd=ndcg(a).mean(1).std(ddof=1)
        course.append(line(label if model=="GRU4Rec" else "",model.replace("RPG16","RPG"),
                           *[f"{x:.5f}" for x in metrics(a)],f"{sd:.5f}"))
    (a,s),(b,t)=results["RPG16"],results["SASRec"]
    delta=ndcg(a)-ndcg(b)
    print(label,paired_bootstrap(keys[0],delta.mean(0)),"rank 1",(a==1).sum(),(b==1).sum())
    z=[np.load(base/"RPG16"/str(seed)/"graph_ranks.npz") for seed in (2024,2025,2026)]
    for q in range(1,4):
        (r,v,o),(m,w,h)=[np.stack([x[f"{k}{q}"] for x in z],axis=1) for k in ("random","mixed")]
        print(label,q,"saved",1-w.mean()/v.mean(),"paired NDCG by seed",(ndcg(m)-ndcg(r)).mean(1))
        graph.append(line(label if q==1 else "",q,*[f"{x.mean():,.0f}" for x in (v,w)],
                          *[f"{x.mean()*10:.1f}" for x in (o,h)],*[f"{ndcg(x).mean():.5f}" for x in (r,m)]))
        if q==3:
            print("lost and new hits",((a<=10)&(m>10)).sum(),((a>10)&(m<=10)).sum(),(a<=10).sum(),(m<=10).sum())
    for x in z:x.close()
save('transfer',course)
save('search',graph)
