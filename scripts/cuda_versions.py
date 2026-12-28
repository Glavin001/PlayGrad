"""Check the same user-space libraries JAX loads, without querying a GPU."""
import json
from jax_cuda12_plugin import _versions as cuda_versions


def check():
    versions = {}
    for name in ("cuda_runtime","cudnn","cufft","cupti","cublas","cusparse"):
        versions[name] = getattr(cuda_versions, name+"_get_version")()
    return versions


if __name__ == "__main__":
    print(json.dumps(check()),flush=True)
