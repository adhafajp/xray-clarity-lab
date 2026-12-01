import json
from pathlib import Path
import pandas as pd
from scripts.run_benchmark import main

def test_benchmark_independent_image_quality_vs_timing(tmp_path):
    main(['--output-dir',str(tmp_path),'--repeats','1'])
    quality=pd.read_csv(tmp_path/'benchmark_detail.csv')
    timing=pd.read_csv(tmp_path/'benchmark_timing.csv')
    summary=pd.read_csv(tmp_path/'benchmark_summary.csv')
    manifest=json.loads((tmp_path/'experiment_manifest.json').read_text())
    assert len(quality)==3*2*4
    assert len(timing)==3*2*3
    assert len(summary)==2*4
    assert manifest['image_count']==3 and not manifest['include_extra']
    assert 'Waktu (ms)' not in quality.columns
