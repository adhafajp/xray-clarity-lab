"""Evaluate held-out binary classification predictions. Requires real per-sample labels.

Class PNEUMONIA is treated as positive. Nothing is claimed about clinical utility.
"""
from __future__ import annotations
import numpy as np

VALID = ("NORMAL","PNEUMONIA")

def evaluate_predictions(true_labels, pred_labels, scores=None)->dict[str,float|int|None]:
    yt=list(true_labels);yp=list(pred_labels)
    if not yt or len(yt)!=len(yp):raise ValueError("Label harus tersedia dan jumlahnya sama")
    if any(str(x).upper() not in VALID for x in yt+yp):
        raise ValueError("Gunakan label NORMAL atau PNEUMONIA")
    y=np.asarray([str(x).upper()=="PNEUMONIA" for x in yt],dtype=bool)
    z=np.asarray([str(x).upper()=="PNEUMONIA" for x in yp],dtype=bool)
    tp=int(np.sum(y&z));tn=int(np.sum(~y&~z));fp=int(np.sum(~y&z));fn=int(np.sum(y&~z))
    div=lambda a,b:float(a/b) if b else float('nan')
    tpr=div(tp,tp+fn);tnr=div(tn,tn+fp)
    out={"N":len(y),"TP":tp,"TN":tn,"FP":fp,"FN":fn,
         "accuracy":float((tp+tn)/len(y)),"precision":div(tp,tp+fp),
         "recall":tpr,"specificity":tnr,"false_positive_rate":div(fp,tn+fp),
         "balanced_accuracy":float(np.nanmean([tpr,tnr])),"f1":div(2*tp,2*tp+fp+fn),
         "roc_auc":None,"brier_score":None,"ece_10_bins":None}
    if scores is not None:
        x=np.asarray(list(scores),dtype=np.float64)
        if x.shape!=(len(y),) or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
            raise ValueError("score_pneumonia harus probabilitas 0..1 dengan jumlah sama")
        out["brier_score"]=float(np.mean((x-y.astype(np.float64))**2))
        bins=np.minimum((x*10).astype(int),9)
        ece=0.0
        for i in range(10):
            mask=bins==i
            if np.any(mask):
                ece+=np.mean(mask)*abs(float(np.mean(x[mask]))-float(np.mean(y[mask])))
        out["ece_10_bins"]=float(ece)
        if np.any(y) and np.any(~y):
            try:
                from sklearn.metrics import roc_auc_score
                out["roc_auc"]=float(roc_auc_score(y,x))
            except ImportError:
                # Exact ROC-AUC via pairwise ranks with tie correction.
                pos=x[y];neg=x[~y]
                out["roc_auc"]=float(np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:])))
    return out
