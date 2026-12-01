"""Calibration report for heuristic classifier on *synthetic* noise only.

Samples are generated from the three synthetic phantom files; conclusions do
not generalize to scanner-specific physical noise or compressed clinical data.
"""
import sys
import json
import argparse
from pathlib import Path
import pandas as pd
import cv2
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.detector import analyze_image_quality
from src.noise import add_gaussian_noise, add_salt_and_pepper_noise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-thresholds',action='store_true',help='Write in-sample calibrated thresholds to src/heuristic_thresholds.json')
    args=parser.parse_args()
    records=[]
    for p in sorted((ROOT/'data'/'sample_xray').glob('sample_xray_*.png')):
        img=cv2.imread(str(p),0)
        for kind,level in [('clean',0),('gaussian',5),('gaussian',10),('gaussian',20),('gaussian',30),('salt_pepper',.01),('salt_pepper',.03),('salt_pepper',.05),('salt_pepper',.10)]:
            test=img if kind=='clean' else (add_gaussian_noise(img,level) if kind=='gaussian' else add_salt_and_pepper_noise(img,level))
            info=analyze_image_quality(test)
            records.append({'Citra':p.name,'Jenis':kind,'Tingkat':level,
              'Rekomendasi':info['recommended_filter'],'Sigma proxy':info['sigma_est'],
              'Impuls proxy':info['impulse_ratio'],'Spread':info['contrast_spread']})
    out=ROOT/'results'/'heuristic_calibration.csv'
    df=pd.DataFrame(records)
    df.to_csv(out,index=False)
    # Derive midpoints between negative and positive synthetic observations.
    impulse_pos=df[df['Jenis']=='salt_pepper']['Impuls proxy']
    impulse_neg=df[df['Jenis'].isin(['clean','gaussian'])]['Impuls proxy']
    gaussian_pos=df[df['Jenis']=='gaussian']['Sigma proxy']
    gaussian_neg=df[df['Jenis'].isin(['clean','salt_pepper'])]['Sigma proxy']
    spread_low=df[(df['Jenis']=='clean') & df['Citra'].str.contains('low_contrast')]['Spread']
    spread_regular=df[(df['Jenis']=='clean') & ~df['Citra'].str.contains('low_contrast')]['Spread']
    thresholds={
      'impulse_ratio':float((impulse_pos.min()+impulse_neg.max())/2),
      'sigma_proxy':float((gaussian_pos.min()+gaussian_neg.max())/2),
      'contrast_spread':float((spread_low.max()+spread_regular.min())/2),
    }
    report={'description':'Fit only to 3 synthetic phantoms; not cross-validated or clinical',
            'thresholds':thresholds,'scope':'synthetic_phantoms_only',
            'validation':'in-sample calibration; external generalization not established'}
    (ROOT/'results'/'heuristic_thresholds_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if args.write_thresholds:
        (ROOT/'src'/'heuristic_thresholds.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Saved {len(records)} synthetic calibration rows: {out}; thresholds: {thresholds}')
if __name__=='__main__':main()
