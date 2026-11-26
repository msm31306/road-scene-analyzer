"""Tests for rsa/gui_helpers.py (pure functions behind app.py; gradio is not needed here)."""
import io
import os

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from rsa import gui_helpers as gh
from rsa import lanes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM_TUSIMPLE = lanes.load_camera(os.path.join(ROOT, 'configs', 'camera_tusimple.yaml'))


def test_params_camera_round_trip_reproduces_tusimple():
    p = gh.params_from_camera(CAM_TUSIMPLE)
    # The VP must be where the yaml's own trapezoid sides meet (computed here independently, so the
    # test follows a re-picked camera_tusimple.yaml instead of hard-coding one version of it).
    tl, tr, br, bl = np.asarray(CAM_TUSIMPLE['src'], float)
    A = np.array([tl - bl, -(tr - br)]).T
    t = np.linalg.solve(A, br - bl)[0]
    vp = bl + t * (tl - bl)
    assert abs(p['vp_x'] - vp[0]) < 1 and abs(p['vp_y'] - vp[1]) < 1
    assert p['vp_y'] < p['top_y']
    cam = gh.camera_from_params(p, (1280, 720), CAM_TUSIMPLE['topview_wh'])
    np.testing.assert_allclose(cam['src'], CAM_TUSIMPLE['src'], atol=1.0)
    np.testing.assert_allclose(cam['dst'], CAM_TUSIMPLE['dst'])
    assert cam['topview_wh'] == CAM_TUSIMPLE['topview_wh']
    # and the homography the pipeline builds from it is the same
    H1, _ = lanes.road_homography(cam)
    H0, _ = lanes.road_homography(CAM_TUSIMPLE)
    pt = np.array([[[640.0, 600.0]]])
    np.testing.assert_allclose(cv2.perspectiveTransform(pt, H1), cv2.perspectiveTransform(pt, H0), atol=0.5)


def test_sanitize_keeps_rows_ordered():
    p = gh.params_from_camera(CAM_TUSIMPLE)
    p['top_y'] = p['vp_y'] - 50  # slider dragged above the horizon
    s = gh.trapezoid_src(p)
    assert s[0, 1] > p['vp_y'] and s[0, 1] < s[3, 1]
    assert s[0, 0] < s[1, 0]  # not crossed


def test_camera_yaml_text_loads_back(tmp_path):
    cam = gh.camera_from_params(gh.params_from_camera(CAM_TUSIMPLE))
    path = tmp_path / 'cam.yaml'
    path.write_text(gh.camera_yaml_text(cam, note='test'))
    back = lanes.load_camera(str(path))
    np.testing.assert_allclose(back['src'], CAM_TUSIMPLE['src'], atol=0.11)
    assert back['image_wh'] == [1280, 720]


def synthetic_road(vp=(700.0, 300.0), w=1280, h=720, seed=0):
    """Gray road with two painted boundaries converging to vp, plus noise and a horizontal distractor."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 90, np.uint8)
    img[: int(vp[1])] = (200, 170, 140)  # sky
    for xb in (250.0, 1150.0):
        y0 = vp[1] + 60
        x0 = vp[0] + (xb - vp[0]) * (y0 - vp[1]) / (h - 1 - vp[1])
        cv2.line(img, (int(x0), int(y0)), (int(xb), h - 1), (240, 240, 240), 8, cv2.LINE_AA)
    cv2.line(img, (100, 650), (1200, 655), (200, 200, 200), 6)  # stop-line like distractor
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize('vp', [(700.0, 300.0), (560.0, 260.0)])
def test_vanishing_point_on_synthetic_road(vp):
    est = gh.estimate_vanishing_point(synthetic_road(vp))
    assert est is not None
    assert np.hypot(est[0] - vp[0], est[1] - vp[1]) < 15


def test_vanishing_point_none_without_lines():
    flat = np.full((720, 1280, 3), 100, np.uint8)
    assert gh.estimate_vanishing_point(flat) is None


def test_params_for_new_vp_passes_through_vp():
    d = gh.params_from_camera(CAM_TUSIMPLE)
    p = gh.params_for_new_vp(d, (600.0, 300.0))
    assert p['vp_x'] == 600.0 and p['vp_y'] == 300.0
    q = gh.params_from_camera(gh.camera_from_params(p))
    assert abs(q['vp_x'] - 600) < 1 and abs(q['vp_y'] - 300) < 1


@pytest.mark.parametrize('mode', ['crop', 'pad'])
@pytest.mark.parametrize('hw', [(480, 640), (1000, 750), (720, 1280), (300, 1200)])
def test_normalize_keeps_target_size(mode, hw):
    img = np.random.default_rng(0).integers(0, 255, hw + (3,), dtype=np.uint8)
    out, info = gh.normalize_image(img, (1280, 720), mode=mode, return_info=True)
    assert out.shape == (720, 1280, 3) and out.dtype == np.uint8
    assert out.shape[1] * 9 == out.shape[0] * 16


def test_normalize_crop_maps_center_and_preserves_aspect():
    # 4:3 image with a dot at its center: it must land at the center of the 16:9 output.
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(img, (320, 240), 6, (255, 255, 255), -1)
    out, info = gh.normalize_image(img, (1280, 720), return_info=True)
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - 640) < 2 and abs(ys.mean() - 360) < 2
    assert info['scale'] == pytest.approx(2.0)  # cover: width 640 -> 1280, height 960 cropped to 720
    pad = gh.normalize_image(img, (1280, 720), mode='pad')
    assert pad[:, :160].max() == 0 and pad[:, -160:].max() == 0  # pillarbox bars


def test_load_image_bgr_applies_exif_orientation():
    # A 40x20 landscape image stored with EXIF orientation 6 (rotate 90 CW on display).
    rgb = np.zeros((20, 40, 3), np.uint8)
    rgb[:, :20] = (255, 0, 0)  # left half red
    im = Image.fromarray(rgb)
    exif = im.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    im.save(buf, format='JPEG', exif=exif.tobytes(), quality=95)
    bgr = gh.load_image_bgr(buf.getvalue())
    assert bgr.shape[:2] == (40, 20)  # portrait after transpose
    assert bgr[5, 10, 2] > 200 and bgr[35, 10, 2] < 60  # red (BGR channel 2) ends up on top


def test_display_to_image_coords():
    # 960x540 preview of the 1280x720 frame: scale 4/3.
    assert gh.display_to_image_coords((0, 0), (960, 540)) == pytest.approx((0.0, 0.0), abs=0.2)
    x, y = gh.display_to_image_coords((959, 539), (960, 540))
    assert x == pytest.approx(1279, abs=0.5) and y == pytest.approx(719, abs=0.5)
    x, y = gh.display_to_image_coords((480, 270), (960, 540))
    assert x == pytest.approx(640.17, abs=0.5) and y == pytest.approx(360.17, abs=0.5)
    assert gh.display_to_image_coords((5000, -3), (960, 540)) == (1279.0, 0.0)  # clipped
    assert gh.display_to_image_coords((100, 50), (1280, 720)) == pytest.approx((100, 50))  # identity


def test_boxes_from_clicks_any_corner_order():
    boxes, pending = gh.boxes_from_clicks([(300, 200), (100, 50), (10, 10)])
    assert boxes == [(100.0, 50.0, 200.0, 150.0)]
    assert pending == (10, 10)
    boxes, pending = gh.boxes_from_clicks([(5, 5), (6, 6)])  # accidental double click
    assert boxes == [] and pending is None


def test_draw_trapezoid_does_not_modify_input():
    img = np.zeros((720, 1280, 3), np.uint8)
    out = gh.draw_trapezoid(img, CAM_TUSIMPLE, vp=(664, 227), boxes=[(10, 10, 50, 50)], pending=(400, 400))
    assert img.max() == 0 and out.max() > 0 and out.shape == img.shape
