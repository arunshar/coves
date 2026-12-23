import json,sys,numpy as np
from pathlib import Path
from coves.data.datapipes.ais_curation import dedupe_sort_track,drop_position_jumps,segment_on_gaps
from coves.data.datapipes.maritime import _parse_ais_csv
from coves.physbench import windows as W
d='2023_10_01'; raw=_parse_ais_csv(Path(f'data/raw/AIS_{d}/AIS_{d}.csv')); real=W.passes_filter; n={'rejected':0,'slow':0,'repeat':0,'either':0,'kept':0}
def spy(w):
    ok=real(w); r=w[~ok]
    if len(r):
        slow=(r[...,W.SOG]<=W.MOVING_KNOTS).any(1); rep=((np.diff(r[...,W.LAT],axis=1)==0)&(np.diff(r[...,W.LON],axis=1)==0)).any(1)
        n['rejected']+=len(r); n['slow']+=int(slow.sum()); n['repeat']+=int(rep.sum()); n['either']+=int((slow|rep).sum())
    n['kept']+=int(ok.sum()); return ok
W.passes_filter=spy; _,_,s=W.curate_windows(raw,64); assert s['rejected']==n['rejected'],(s,n); print(json.dumps(n))
