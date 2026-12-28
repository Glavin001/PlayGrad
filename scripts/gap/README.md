CPU analyses behind "Why the collapse is permanent" in docs/stability-journal.md. Set `GAP_DATA` to a private folder that holds
`used_all.npz`: the `live/` tensors of selected `dense/<update>.npz` saves, keyed `<run>|<update>|<tensor>`.

1. `split.py SCENE CHANNELS` rolls the policies out in original Kinetix (`.venv-kinetix`, `PYTHONPATH=.:upstream/Kinetix`), saves
   the states, and splits the action gap into constant and varying inputs.
2. `hidden.py` (`.venv`, `PYTHONPATH=.`) compares how often the real and the rounded action leave the box.
3. `heal.py SCENE_NAME CHANNELS` (same) runs the regression with nothing to learn from healthy policies.
