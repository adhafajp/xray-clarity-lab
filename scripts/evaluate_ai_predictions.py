"""Score external held-out predictions from a CSV (not produced by the model automatically).

Input CSV required: true_label,pred_label; optional score_pneumonia in [0,1].
Use patient-disjoint test data and document provenance; labels must not be inferred.
"""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.ai_evaluation import evaluate_predictions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv",type=Path)
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args()
    df=pd.read_csv(args.input_csv)
    req={"true_label","pred_label"}
    if not req<=set(df):parser.error(f"CSV harus memiliki kolom: {', '.join(sorted(req))}")
    result=evaluate_predictions(df["true_label"],df["pred_label"],df["score_pneumonia"] if "score_pneumonia" in df else None)
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=True)
    print(payload)
    if args.output:args.output.write_text(payload,encoding="utf-8")
if __name__=="__main__":main()
