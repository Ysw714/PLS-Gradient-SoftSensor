# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
PREV=OUT.parent/'experiment_directional_confirm_v1'
sys.path.insert(0,str(PREV))
from common_confirm import np,torch,TCN_Baseline,DATA,sha,robust_loss,sensitivity,base,ROB,P,OLD
def save(n,o):
    (OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
