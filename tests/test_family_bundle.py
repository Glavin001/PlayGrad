import pytest
from playgrad import handoff
from playgrad.files import sha,write
from scripts.modal_run import compiled_inputs, verified_inputs


def test_family_package_and_compilation_identity(tmp_path):
    name = "s/h2_one_wheel_car"
    root = tmp_path/"bundle"
    level = root/"runs/families"/name
    write(level/"manifest.json",dict(name=name,info=dict(library_signature='model-id')))
    src = tmp_path/"compiled"
    job = dict(levels=[name])
    key = 'a' * 20
    lib = f"libdk_g1_sm_89_{key}.so"
    meta = dict(level=name,model=dict(library_signature='model-id'),completed=True,actual_backend="nvcc",manifest_sha256=sha(level/"manifest.json"),
                library=dict(library=lib,key=key))
    write(src/name/"family.json",meta)
    rays = src/f"libdk_rays_jax_sm_89_{key}.so"
    header = b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00"
    rays.write_bytes(header)
    (src/lib).touch()
    with pytest.raises(ValueError,match="x86-64"):
        verified_inputs(root,src,job)
    (src/lib).write_bytes(header)
    assert verified_inputs(root,src,job)==[rays,src/lib]
    for mismatch in (dict(level="l/gears"),dict(model=dict(library_signature="wrong")),
                     dict(library=dict(library=lib,key="b"*20))):
        write(src/name/"family.json",dict(meta,**mismatch))
        with pytest.raises(ValueError,match="Unverified"):
            verified_inputs(root,src,job)
    write(src/name/"family.json",meta)
    write(level/"manifest.json",{})
    with pytest.raises(ValueError,match="Unverified"):
        compiled_inputs(root,src,job)
    with pytest.raises(ValueError):
        handoff.manifest([name,name])
