"""Prepare legally obtained image data for PRIVATE non-clinical evaluation.

Never auto-download patient data. Metadata/burned-in PHI must be reviewed by user.
Outputs go to gitignored data/private/. No patient labels are inferred.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src',type=Path,required=True,help='Directory of already licensed files')
    parser.add_argument('--dataset',required=True,help='Source dataset name')
    parser.add_argument('--source-url',required=True,help='Official source URL')
    parser.add_argument('--license',required=True,help='License or access agreement')
    parser.add_argument('--ack-privacy-review',action='store_true',help='Confirm all pixels are reviewed for patient identifiers')
    parser.add_argument('--limit',type=int,default=30)
    args=parser.parse_args()
    if not args.ack_privacy_review:parser.error('Tinjau PHI terlebih dahulu, lalu tambahkan --ack-privacy-review')
    if not args.src.is_dir():parser.error('--src harus direktori yang tersedia')
    dst=ROOT/'data'/'private'/'processed';dst.mkdir(parents=True,exist_ok=True)
    records=[]
    files=[p for p in sorted(args.src.iterdir()) if p.suffix.lower() in ('.png','.jpg','.jpeg','.dcm')]
    for path in files[:args.limit]:
        try:
            if path.suffix.lower()=='.dcm':
                from src.dicom_io import read_dicom_grayscale
                array=read_dicom_grayscale(path.read_bytes())
            else:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    array=np.asarray(im.convert('L'),dtype=np.uint8)
            if min(array.shape)<16 or array.size>32_000_000:raise ValueError('Invalid size')
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            out=dst/f'{digest[:24]}.png'
            cv2.imwrite(str(out),array)
            records.append({'stored_file':out.name,'original_sha256':digest,
                            'source_dataset':args.dataset,'source_url':args.source_url,
                            'license_terms':args.license,'width':array.shape[1], 'height':array.shape[0],
                            'preprocessing':'grayscale8; display windowing for DICOM if present'})
        except (OSError,ValueError,UnidentifiedImageError) as e:
            print(f'SKIP {path.name}: {type(e).__name__}: {e}')
    with (dst.parent/'provenance.csv').open('w',newline='',encoding='utf-8') as f:
        fieldnames=['stored_file','original_sha256','source_dataset','source_url','license_terms','width','height','preprocessing']
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(records)
    print(f'{len(records)} images imported to {dst} (ignored by Git)')
    print('Inspect PNGs for burned-in PHI again; do NOT publish without documented redistribution rights.')
if __name__=='__main__':main()
