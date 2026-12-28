"""Independent Kinetix observation fixtures for every named level at reset."""
from pathlib import Path
import sys

import jax
import numpy as np
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.env import make_kinetix_env
from kinetix.util.saving import load_from_json_file
from playgrad.files import read

def render(state, fixed, params):
    def get(mode):
        return make_kinetix_env(ActionType.CONTINUOUS,mode,None,params,fixed,auto_reset=False).get_obs(state)
    return {"symbolic_flat":get(ObservationType.SYMBOLIC_FLAT),
            "symbolic_flat_padded":get(ObservationType.SYMBOLIC_FLAT_PADDED),
            **vars(get(ObservationType.SYMBOLIC_ENTITY))}

if __name__=="__main__":
    out=Path(sys.argv[1])
    values={}
    for name in read("locks/inventory.json")["kinetix"]:
        state,fixed,params=load_from_json_file(name)
        fields=jax.device_get(render(state,fixed,params))
        values.update({name+"/"+k:v for k,v in fields.items()})
        print(name,len(fields),flush=True)
    np.savez_compressed(out,**values)
