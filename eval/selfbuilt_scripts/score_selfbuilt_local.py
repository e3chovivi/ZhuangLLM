# -*- coding: utf-8 -*-
import argparse, json, os, sacrebleu
ap=argparse.ArgumentParser()
ap.add_argument('--data-dir',required=True)
ap.add_argument('--pred-file',required=True)
ap.add_argument('--tag',required=True,choices=['v10','70k'])
a=ap.parse_args()
def load(p): return {json.loads(l)['id']: json.loads(l) for l in open(p,encoding='utf-8')}
def score(pred, refkey, tok, datafile):
    rows={json.loads(l)['id']:json.loads(l) for l in open(pred,encoding='utf-8')}
    items=[json.loads(l) for l in open(os.path.join(a.data_dir,datafile),encoding='utf-8')]
    hs,rs=[],[]
    for it in items:
        rid=it.get('test_id') or it.get('id')
        if rid in rows and rows[rid].get('output'):
            hs.append(rows[rid]['output']); rs.append(it[refkey])
    return len(hs),round(sacrebleu.corpus_bleu(hs,[rs],tokenize=tok,use_effective_order=True).score,2),round(sacrebleu.corpus_chrf(hs,[rs]).score,2)
with __import__('tarfile').open(a.pred_file,'r:gz') as tf:
    names={n:n for n in tf.getnames()}
    for direction,ref,tok,datafile in [('za2zh','chinese','zh','test_zw2zy_clean_v2.jsonl'),('zh2za','ref_zy','13a','eval_zy2zw_100.jsonl')]:
        key=f'{a.tag}_{direction}.jsonl'
        if key not in names: continue
        open('/tmp/_pred.jsonl','wb').write(tf.extractfile(key).read())
        print(a.tag,direction,score('/tmp/_pred.jsonl',ref,tok,datafile))
