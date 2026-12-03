# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys,json
from pathlib import Path
OUT=Path(__file__).resolve().parent;PRIOR=OUT.parent/'experiment_pipeline_confirm_v1'
sys.path.insert(0,str(PRIOR))
from common_pipeline import np,torch,TCN_Baseline,DATA,sha,robust_loss,sensitivity,base,ROB,P,OLD
def save(n,o):(OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
