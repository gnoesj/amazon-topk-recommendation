"""저장 도중 끊겨도 반쯤 쓴 파일이 남지 않게 하는 안전장치 (GPU 대여 노드용) — gnoesj

V13 코드는 "파일이 있으면 그 단계는 끝난 것"으로 보고 건너뛴다. 수업 시간에 컨테이너가 멈추는 순간이 하필
저장 중이면 잘린 파일이 남고, 다시 시작했을 때 그 파일을 끝난 것으로 착각해 나중 단계에서 깨진다.
그래서 pandas·numpy·torch·xgboost 저장 함수를 "임시 이름(.__part__)으로 끝까지 쓴 뒤 원래 이름으로 바꾸기"로 감싼다.
이름 바꾸기(os.replace)는 한 번에 일어나므로, 원래 이름의 파일은 항상 완전한 파일이다.
V13 코드는 수정하지 않는다. start_v13.sh가 PYTHONPATH로 이 폴더를 지정하면 파이썬이 시작할 때 자동으로 적용된다.
"""
import functools
import os
from pathlib import Path


def _wrap(fn, idx, ext=None):
    @functools.wraps(fn)
    def w(*a, **k):
        if len(a) <= idx or not isinstance(a[idx], (str, os.PathLike)):
            return fn(*a, **k)
        p = Path(a[idx])
        if ext and p.suffix != ext:           # np.save/np.savez는 확장자가 없으면 붙인다
            p = p.with_name(p.name + ext)
        tmp = p.with_name(p.stem + ".__part__" + p.suffix)
        a = list(a)
        a[idx] = tmp if isinstance(a[idx], Path) else str(tmp)   # Path.write_text는 self가 Path여야 함
        r = fn(*a, **k)
        os.replace(tmp, p)
        return r
    return w


try:
    import pandas as _pd
    import pandas.io.pickle as _pp
    _pp.to_pickle = _wrap(_pp.to_pickle, 1)   # DataFrame.to_pickle도 호출 때 이 함수를 가져다 쓴다
    _pd.to_pickle = _pp.to_pickle
except Exception:
    pass
try:
    import numpy as _np
    _np.save = _wrap(_np.save, 0, ".npy")
    _np.savez = _wrap(_np.savez, 0, ".npz")
    _np.savez_compressed = _wrap(_np.savez_compressed, 0, ".npz")
except Exception:
    pass
try:
    import torch as _torch
    _torch.save = _wrap(_torch.save, 1)
except Exception:
    pass
try:
    import xgboost as _xgb
    _xgb.Booster.save_model = _wrap(_xgb.Booster.save_model, 1)
except Exception:
    pass
_orig_write_text = Path.write_text
Path.write_text = _wrap(_orig_write_text, 0)
