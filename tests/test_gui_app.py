"""Regression tests for the Gradio handlers in app.py (gradio is imported, nothing is launched).

Covers the two GUI bugs reported on 2026-11-25:
  * clicking the preview raised "on_click() missing 1 required keyword-only argument: 'evt'"
    (the red Error badge on the preview and the box table), because the SelectData parameter
    came after *vals and Gradio injects it by position;
  * the stage panels must be filled (never None) after Analyze with stages on, also on photos
    where lanes fail, and when the checkbox is switched on after Analyze.
"""
import inspect
import os
import warnings

import numpy as np
import pytest

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
import app  # noqa: E402
from gradio.helpers import special_args  # noqa: E402

VALS = [app.DEFAULT_PARAMS[k] for k in app.gh.PARAM_KEYS]
SETTINGS = ['configs/demo.yaml', 'runs/__missing__/lane.pt', 'runs/__missing__/obj.pt',
            'annotations/ref_signs/demo', 'cpu']  # missing weights -> dummy seams, fast and deterministic


def _photo(w, h, seed=0):
    """Synthetic non-16:9 'road' photo: sky, gray road, two bright lane lines toward a VP."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, np.uint8)
    img[: h // 2] = (200, 170, 140)
    img += rng.integers(0, 10, img.shape, dtype=np.uint8)
    import cv2
    cv2.line(img, (int(0.2 * w), h - 1), (w // 2, h // 2), (255, 255, 255), max(2, w // 150))
    cv2.line(img, (int(0.8 * w), h - 1), (w // 2, h // 2), (255, 255, 255), max(2, w // 150))
    return img


def test_every_wired_handler_can_receive_its_inputs():
    """No handler may have a required keyword-only parameter: Gradio passes inputs (and injected
    event data) positionally, so such a parameter is never filled and the event always errors."""
    demo = app.build_ui()
    for bf in demo.fns.values():
        fn = bf.fn
        if fn is None:
            continue
        sig = inspect.signature(fn)
        bad = [p.name for p in sig.parameters.values()
               if p.kind == p.KEYWORD_ONLY and p.default is p.empty]
        assert not bad, f'{getattr(fn, "__name__", fn)} has required keyword-only params {bad}'


def test_on_click_through_gradio_event_injection():
    img = app.gh.normalize_image(_photo(1600, 1200))
    evt = gr.SelectData(None, {'index': [100, 50], 'value': None, 'selected': True})
    inputs, *_ = special_args(app.on_click, inputs=[img, [], app.boxes_frame([]), *VALS], event_data=evt)
    clicks, df, prev, mode = app.on_click(*inputs)
    assert len(clicks) == 1 and len(df) == 0 and prev.shape == (540, 960, 3)
    evt2 = gr.SelectData(None, {'index': [300, 200], 'value': None, 'selected': True})
    inputs, *_ = special_args(app.on_click, inputs=[img, clicks, df, *VALS], event_data=evt2)
    clicks, df, prev, mode = app.on_click(*inputs)
    assert clicks == [] and len(df) == 1 and mode == 'manual'
    assert list(df.columns) == app.BOX_HEADERS and all(df.dtypes == float)


@pytest.mark.parametrize('wh', [(1600, 1200), (720, 1280), (4000, 3000)])
@pytest.mark.parametrize('mode', ['manual', 'sliding'])
def test_analyze_non_16_9_photos_fills_every_output(wh, mode, tmp_path):
    import cv2
    p = str(tmp_path / 'photo.jpg')
    cv2.imwrite(p, _photo(*wh))
    img, msg, _ = app.load_image_wh(p, 'crop')
    assert img.shape == (720, 1280, 3)
    out = app.analyze(img, app.boxes_frame([(100, 400, 80, 60)]), True, True, True, True, True, *SETTINGS,
                      mode, True, 0.4, 0.9, 16, *VALS)
    assert len(out) == 14
    overlay, top, status, bt, st, tt = out[:6]
    assert overlay.shape == (720, 1280, 3) and top is not None
    assert 'class="rsa-badge"' in status and 'searched' in status
    assert list(bt.columns) == app.TABLE_COLS
    assert all(x is not None and x.ndim == 3 for x in out[7:11]), 'stage panels must never be empty'
    assert {'stage', 'ms'} <= set(tt.columns)
    if mode == 'manual':
        assert len(bt) == 1 and bt['proposal_label'].iloc[0] == 'manual'


def test_on_stages_after_analyze():
    img = app.gh.normalize_image(_photo(1000, 1500))
    out = app.on_stages(img, True, None, *SETTINGS[:3], 'cpu', *VALS)
    assert len(out) == 4 and all(o is not None for o in out)
    assert app.on_stages(img, False, None, *SETTINGS[:3], 'cpu', *VALS) == (None, None, None, None)


def test_rotate_bgr_quarter_turns():
    img = np.zeros((2, 3, 3), np.uint8)
    img[0, 0] = 255                                   # top-left marker
    r = app.rotate_bgr(img, 90)                       # clockwise: top-left goes to top-right
    assert r.shape == (3, 2, 3) and r[0, 1, 0] == 255
    assert np.array_equal(app.rotate_bgr(img, -90), app.rotate_bgr(img, 270))
    assert np.array_equal(app.rotate_bgr(img, 360), img)


def test_on_upload_rotation_changes_image(tmp_path):
    import cv2
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:100, :200] = 255                             # bright block top-left
    p = str(tmp_path / 'r.png')
    cv2.imwrite(p, img)
    a = app.on_upload(p, 'crop', 0, *VALS)[0]
    b = app.on_upload(p, 'crop', 180, *VALS)[0]
    assert a.shape == b.shape == (720, 1280, 3)
    assert a[:50, :50].mean() > 200 and b[-50:, -50:].mean() > 200
