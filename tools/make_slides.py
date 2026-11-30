"""Build the presentation deck docs/Road_Scene_Analyzer.pptx from the measured results.

Numbers are copied from docs/results_summary.md (which copies runs/*/metrics.md). Needs python-pptx:
    python -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx==1.0.2
    /tmp/pptxenv/bin/python tools/make_slides.py
"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'docs', 'report_figs')
OUT = os.path.join(ROOT, 'docs', 'Road_Scene_Analyzer.pptx')

ASPHALT = RGBColor(0x26, 0x32, 0x38)    # dominant dark
ASPHALT2 = RGBColor(0x37, 0x47, 0x4F)
LANE = RGBColor(0xF2, 0xC2, 0x30)       # lane-marking yellow accent
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1F, 0x29, 0x2E)
MUTED = RGBColor(0x60, 0x6B, 0x70)
TINT = RGBColor(0xEE, 0xF1, 0xF2)
GREY = RGBColor(0x9A, 0xA5, 0xAA)
HEAD, BODY = 'Cambria', 'Calibri'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, dict) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(6)
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get('size', size))
            r.font.bold = o.get('bold', bold)
            r.font.italic = o.get('italic', False)
            r.font.name = o.get('font', font)
            r.font.color.rgb = o.get('color', color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        head, rest = it if isinstance(it, tuple) else (None, it)
        r0 = p.add_run()
        r0.text = '■  '
        r0.font.size = Pt(size - 4)
        r0.font.color.rgb = LANE
        if head:
            r = p.add_run()
            r.text = head + ' '
            r.font.bold = True
            r.font.size = Pt(size)
            r.font.name = BODY
            r.font.color.rgb = color
        r = p.add_run()
        r.text = rest
        r.font.size = Pt(size)
        r.font.name = BODY
        r.font.color.rgb = color
    return tb


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.35, W - 1.2, 0.8, t, size=30, bold=True, font=HEAD, color=WHITE if dark else INK,
         name='Title')
    if sub:
        text(slide, 0.6, 1.1, W - 1.2, 0.5, sub, size=16, color=GREY if dark else MUTED, name='Subtitle')


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, big, label, color=INK, accent=ASPHALT):
    card(slide, x, y, w, 1.7)
    text(slide, x + 0.25, y + 0.15, w - 0.5, 0.9, big, size=40 if len(big) <= 8 else 30, bold=True, font=HEAD, color=accent)
    text(slide, x + 0.25, y + 1.0, w - 0.5, 0.6, label, size=14, color=MUTED)


def image(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw['width'] = Inches(w)
    if h:
        kw['height'] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def bar_chart(slide, x, y, w, h, cats, series, colors, title_txt, number_format='0.00', vmax=None,
              legend=True, horizontal=False):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title_txt
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(14)
    tp.runs[0].font.bold = True
    tp.runs[0].font.name = BODY
    tp.runs[0].font.color.rgb = INK
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.name = BODY
        ch.legend.font.color.rgb = MUTED
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE2, 0xE4)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = number_format
    va.tick_labels.number_format_is_linked = False
    if vmax is not None:
        va.maximum_scale = vmax
        va.minimum_scale = 0
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = GREY
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11)
    dl.font.color.rgb = INK
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    return ch


def footer(slide, t, dark=False):
    text(slide, 0.6, 6.95, W - 1.2, 0.35, t, size=11, color=GREY if dark else MUTED, name='Source')


# 1 Title -------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, ASPHALT)
for i in range(6):  # dashed lane marking motif
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6 + i * 1.0), Inches(4.55), Inches(0.6), Inches(0.08))
    r.fill.solid()
    r.fill.fore_color.rgb = LANE
    r.line.fill.background()
text(s, 0.6, 1.9, 11, 1.2, 'Road Scene Analyzer', size=54, bold=True, font=HEAD, color=WHITE)
text(s, 0.6, 3.1, 11, 1.2, 'Lanes, vehicles and signs from road images and video, with classical vision and our own CNNs',
     size=20, color=GREY)
text(s, 0.6, 5.0, 11, 1.0, [[('Mohamed Sameh', {'bold': True, 'color': WHITE}), ('  23-101051', {'color': GREY})],
                            [('Hana Medhat', {'bold': True, 'color': WHITE}), ('  23-101222', {'color': GREY})]],
     size=18)
text(s, 0.6, 6.6, 11, 0.4, 'CSE 353 Computer Vision, final project', size=14, color=GREY)
s.notes_slide.notes_text_frame.text = 'Introduce the team and the one-sentence goal.'

# 2 Problem, inputs and outputs ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'One frame in, four records out', 'The CNNs are ours; a pretrained detector may only propose boxes')
card(s, 0.6, 1.8, 3.9, 4.9)
text(s, 0.85, 1.95, 3.5, 0.5, 'Inputs', size=20, bold=True, font=HEAD)
bullets(s, 0.85, 2.5, 3.5, 4.0, [('Image or video,', 'normalized to 1280x720'),
                                 ('Boxes:', 'CSV, or proposed automatically'),
                                 ('Road geometry:', '4 road points in a camera YAML'),
                                 ('References:', '5 public-domain US signs')], size=15)
card(s, 4.75, 1.8, 3.9, 4.9)
text(s, 5.0, 1.95, 3.5, 0.5, 'Outputs', size=20, bold=True, font=HEAD)
bullets(s, 5.0, 2.5, 3.5, 4.0, [('Overlay', 'with lanes, class + score, sign outlines'),
                                ("Bird's-eye view", 'with fitted lanes'),
                                ('Prediction CSV', 'with every box and a status'),
                                ('Geometry JSON;', 'video: annotated mp4 + tracks')], size=15)
image(s, os.path.join(ROOT, 'docs', 'gui_phase3_video.png'), 8.9, 1.8, w=3.85)
text(s, 8.9, 4.65, 3.85, 1.2, 'The GUI runs everything on upload: photo tab and video tab.', size=13, color=MUTED)
s.notes_slide.notes_text_frame.text = ('Explain that failure is a status, never hidden: insufficient_evidence counts '
                                       'as invalid.')

# 3 Dataset challenges ------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Two public datasets, split before any cropping', 'Frames of one drive stay in one split; test is used once')
stat(s, 0.6, 1.8, 2.9, '2,782', 'TuSimple test images; 3,066 train, 560 val')
stat(s, 3.7, 1.8, 2.9, '7,731', 'BDD100K test crops (objects), 4 classes')
stat(s, 0.6, 3.75, 2.9, '175', 'test motorcycles: the rare class')
stat(s, 3.7, 3.75, 2.9, '25', 'real sign photos with annotated corners')
bar_chart(s, 7.0, 1.7, 5.8, 3.9, ['easy', 'shadow', 'night', 'faded'],
          [('test images', (1814, 849, 106, 13))], [ASPHALT2], 'TuSimple test images by challenge type',
          number_format='#,##0', legend=False)
text(s, 0.6, 5.75, 12, 1.0, [[('Disclosed substitutes: ', {'bold': True}),
                              ('pseudo-label boxes on 60 TuSimple images (6 corrected by hand); public sign artwork '
                               'as references. Levels easy / moderate / difficult fixed by rule before scoring.', {})]],
     size=14, color=INK)
footer(s, 'Lane levels: 1,387 / 1,217 / 178 images. Object levels: 1,217 / 2,972 / 3,542 crops.')

# 4 Classical pipeline ------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Three branches, one frame, one output record')
image(s, os.path.join(FIG, 'fig_pipeline.png'), 0.6, 1.35, w=7.6)
bullets(s, 8.55, 1.5, 4.2, 5.2, [('Candidates:', 'HSV color mask + white top-hat + dilated Sobel'),
                                 ('Rectify:', 'homography to a 640x720 top view (arbitrary scale)'),
                                 ('Fit:', 'peak nearest the training prior, then RANSAC x = a y + b, 8 px threshold'),
                                 ('Signs:', 'SIFT, ratio 0.75, RANSAC homography, convex-outline check'),
                                 ('Tuned on validation only', '')], size=15)
footer(s, 'All thresholds from main.py tune on the TuSimple validation split.')

# 5 CNNs --------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Two small CNNs, written and trained by us', 'Conv 3x3 + BatchNorm + ReLU + MaxPool blocks, AdamW, 30 epochs, 3 seeds')
for i, (nm, big, lines) in enumerate([
        ('LaneCNN', '93.6k', ['32x32 top-view patch', '3 blocks, global average pool', 'P(lane): keep pixel if > 0.95']),
        ('ObjectCNN', '390k', ['64x64 letterboxed crop', '4 blocks, dropout 0.3', 'car / bus / motorcycle / background']),
        ('DenseMLP baseline', '6.36M', ['same crop, flattened', '12,288 \u2192 512 \u2192 128 \u2192 4', 'for E2 only'])]):
    x = 0.6 + i * 4.1
    card(s, x, 1.85, 3.8, 3.4, fill=TINT if i < 2 else RGBColor(0xF6, 0xF7, 0xF8))
    text(s, x + 0.25, 2.0, 3.3, 0.5, nm, size=20, bold=True, font=HEAD)
    text(s, x + 0.25, 2.5, 3.3, 0.8, big + ' parameters', size=26, bold=True, font=HEAD,
         color=ASPHALT if i < 2 else MUTED)
    bullets(s, x + 0.25, 3.35, 3.4, 1.9, lines, size=14)
bullets(s, 0.6, 5.5, 12.1, 1.4, [('Deployed object model:', 'validation-tuned per-class logit bias (E5) + one temperature '
                                  '(E6); labels unchanged by temperature'),
                                 ('Grad-CAM:', 'our own hooks on block 3 (16x16 map), chosen on validation')], size=15)

# 6 E1 ----------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'The lane CNN helps only with a weak picker', 'E1: same RANSAC, 2,782 test images, paired 95% CIs')
bar_chart(s, 0.6, 1.7, 5.6, 4.3, ['Nearest-centre picker', 'Prior picker (final)'],
          [('classical', (86.2, 14.1)), ('CNN-filtered', (77.0, 13.4))], [GREY, ASPHALT], 'Lane MAE (px), lower is better',
          number_format='0.0')
image(s, os.path.join(FIG, 'fig_cnn_fixed.jpg'), 6.6, 1.75, w=6.1)
bullets(s, 6.6, 3.85, 6.1, 2.6, [('Weak picker:', '-9.2 px [-11.2, -7.3], significant'),
                                 ('Prior picker:', '-0.33 px [-0.83, +0.19], not significant'),
                                 ('Why:', 'the filter drops 11.4% of false candidates and 0.8% of true ones; with a '
                                  'good prior few wrong picks are left to fix'),
                                 ('Patch quality:', 'precision 0.989, recall 0.905, AP 0.992')], size=14)
footer(s, 'Image: shadow frame, classical (left) locks onto a seam, CNN-filtered (right) finds the boundary.')

# 7 E1b ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Smoothing over the clip is the biggest lane gain', 'E1b: Kalman filter per side over 20 frames, scored on the labeled frame')
stat(s, 0.6, 1.9, 3.8, '13.4 \u2192 12.5 px', 'lane MAE, -1.55 px [-2.40, -0.66]', accent=ASPHALT)
stat(s, 4.75, 1.9, 3.8, '95.4 \u2192 98.5%', 'frames with a valid fit', accent=ASPHALT)
stat(s, 8.9, 1.9, 3.8, '21 of 57', 'wrong-boundary frames fixed', accent=ASPHALT)
bullets(s, 0.6, 4.0, 12.1, 2.6, [('Negative result:', 'a quadratic lane model is worse, +0.57 px [+0.36, +0.79]; '
                                  'TuSimple lanes are almost straight'),
                                 ('Under smoothing', 'the CNN adds nothing measurable: -0.17 px [-0.78, +0.70]'),
                                 ('Weak spot:', 'on 29 lane-change frames the gate holds the old lane (153 vs 91 px)'),
                                 ('E1c fix, negative result:', 'val-tuned tracker is worse on lane changes '
                                  '(227 vs 153 px); val had only 2 lane-change frames')],
        size=15)

# 8 E2 E3 E5 ----------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'A 390k-parameter CNN beats a 6.4M dense model', 'E2, E3, E5 on 7,731 BDD100K test crops, mean of 3 seeds')
bar_chart(s, 0.6, 1.65, 7.4, 4.6, ['Dense MLP', 'CNN + aug', 'CNN no aug', 'Deployed'],
          [('macro-F1', (0.506, 0.765, 0.779, 0.830))], [ASPHALT2], 'Macro-F1 (higher is better)', vmax=1.0,
          legend=False)
bullets(s, 8.3, 1.8, 4.5, 4.8, [('E2:', 'CNN wins on every seed, McNemar p < 0.001'),
                                ('E3:', 'affine augmentation did not help; it helped bus, hurt motorcycle'),
                                ('E5:', 'motorcycle was a precision problem (0.43); a val-tuned logit bias lifts '
                                 'its F1 0.56 \u2192 0.68'),
                                ('Tried and worse:', 'focal loss, balanced sampler')], size=15)
footer(s, 'Deployed = no-aug CNN + logit bias; temperature (E6) changes scores, not labels.')

# 9 E4 ----------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Homography beats affine under perspective', 'E4: affine vs homography after SIFT matching')
bar_chart(s, 0.6, 1.65, 7.4, 4.6, ['Mild (synthetic)', 'Strong (synthetic)', 'Real photos (23)'],
          [('affine', (0.32, 0.06, 0.44)), ('homography', (0.98, 0.50, 0.52))], [GREY, ASPHALT],
          'Success rate (corner error < 3% of diagonal)', vmax=1.1)
bullets(s, 8.3, 1.8, 4.5, 4.8, [('Real photos:', '0.52 vs 0.44, McNemar p = 0.63, not significant'),
                                ('Median corner error:', '14.2 vs 18.4 px'),
                                ('Lesson:', 'affine still reports many inliers with a large corner error, so inlier '
                                 'count alone cannot validate an alignment')], size=15)

# 10 Difficulty -------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Difficulty, not the method, dominates the error', 'Levels fixed by rule before scoring')
bar_chart(s, 0.6, 1.6, 6.1, 4.7, ['Easy', 'Moderate', 'Difficult'],
          [('classical', (9.88, 17.25, 28.95)), ('CNN', (9.72, 16.15, 27.15)), ('CNN + temporal', (7.77, 14.88, 35.88))],
          [GREY, ASPHALT2, LANE], 'Lane MAE (px) by level', number_format='0.0')
bar_chart(s, 6.9, 1.6, 5.9, 4.7, ['Easy', 'Moderate', 'Difficult'],
          [('Dense', (0.522, 0.541, 0.472)), ('Deployed CNN', (0.859, 0.843, 0.811))], [GREY, ASPHALT],
          'Object macro-F1 by level', vmax=1.0)
footer(s, 'CNN loses valid lane frames at night (-0.028); temporal helps easy and moderate, not difficult. '
          'Night objects: macro-F1 0.764 vs 0.851 by day.')

# 11 Video ------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'In video, motion tells camera from cars', 'Tracking, lane departure (E7) and optical flow (E10)')
image(s, os.path.join(FIG, 'fig_flow.jpg'), 0.6, 1.6, w=6.6)
bullets(s, 7.5, 1.6, 5.3, 5.2, [('Optical flow:', 'Lucas-Kanade + forward-backward check; 92% of road arrows point '
                                 'away from the vanishing point'),
                                ('Camera vs objects:', 'road-plane homography; residual 0.74 px on road, +2.1 px in '
                                 'vehicle boxes'),
                                ('Tracking:', 'our SORT-style tracker; label flips 6.1% \u2192 1.0%'),
                                ('Lane departure:', 'offset error 0.057 m, warning F1 0.88'),
                                ('Vs 80 clicked points:', 'LK fails on 19% after 19 frames (median 2 px), one road homography on 81%')], size=14)
footer(s, 'Synthetic check: LK keeps 95 to 98% of points within 10 px over 20 frames; standing still fails 94 to 98%.')

# 12 Grad-CAM and calibration -----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'The object CNN looks at the right parts, mostly', 'Grad-CAM (E9) and calibration (E6)')
image(s, os.path.join(FIG, 'fig_gradcam.jpg'), 0.6, 1.7, w=12.1)
stat(s, 0.6, 4.3, 3.8, '+0.051', 'insertion AUC vs centre map [+0.040, +0.062]')
stat(s, 4.75, 4.3, 3.8, '-0.02', 'map correlation with random weights: sanity check passes')
stat(s, 8.9, 4.3, 3.8, '0.026 \u2192 0.013', 'calibration error after bias + temperature')
footer(s, 'Left: correct car, evidence on roof, lights and lower edge. Right: night car called bus, evidence on light blobs.')

# 13 Limitations ------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Where it breaks')
image(s, os.path.join(FIG, 'fig_failure.jpg'), 0.6, 1.35, w=7.0)
text(s, 0.6, 3.55, 7.0, 0.6, 'Off-centre car: the prior picks the neighboring boundaries (MAE > 600 px).',
     size=13, color=MUTED)
bullets(s, 7.9, 1.4, 4.9, 5.4, [('One camera:', 'geometry, prior and metres are TuSimple-calibrated'),
                                ('Lane changes:', 'prior and gate keep the old lane; our E1c fix did not help'),
                                ('Straight highways:', 'only 8 curved test images'),
                                ('Heuristic tags:', 'faded n = 13, occluded none'),
                                ('Substitute labels:', 'pseudo-label boxes, public sign art'),
                                ('Night:', 'one temperature over-softens night crops')], size=15)

# 14 Team -------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'Team contributions', 'Each member owns, checks and presents a part')
for i, (nm, own, extra) in enumerate([
        ('Mohamed Sameh', 'Lanes: classical pipeline, lane CNN, temporal smoothing, lane departure, video tracking, '
                          'optical flow (E1, E1b, E7, E10)', 'Hand-labeled flow points; live video demo'),
        ('Hana Medhat', 'Objects and signs: object CNN, dense baseline, augmentation, bias and calibration, Grad-CAM, '
                        'SIFT signs, distances, GUI (E2 to E6, E8, E9)', 'Checked pseudo-labels and sign photos')]):
    x = 0.6 + i * 6.2
    card(s, x, 1.85, 5.9, 4.6)
    text(s, x + 0.3, 2.05, 5.3, 0.6, nm, size=24, bold=True, font=HEAD)
    text(s, x + 0.3, 2.8, 5.3, 2.2, own, size=16)
    text(s, x + 0.3, 5.15, 5.3, 1.0, extra, size=15, color=MUTED)
footer(s, 'Team: edit these cards to state exactly what each of you did.')

# 15 AI usage ---------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, 'AI usage: what Claude Code did, and what we checked', 'Logged per file in AI_USAGE.md')
card(s, 0.6, 1.8, 5.9, 4.8)
text(s, 0.9, 1.95, 5.4, 0.5, 'Claude Code (Anthropic) did', size=20, bold=True, font=HEAD)
bullets(s, 0.9, 2.55, 5.4, 4.0, ['Wrote most code and tests from our design',
                                 'Downloaded data, ran and re-ran experiments',
                                 'Found public sign images, made pseudo-labels',
                                 'Drafted the report and these slides'], size=15)
card(s, 6.8, 1.8, 5.9, 4.8)
text(s, 7.1, 1.95, 5.4, 0.5, 'We checked', size=20, bold=True, font=HEAD)
bullets(s, 7.1, 2.55, 5.4, 4.0, ['[team: what you reviewed in each file]',
                                 'Numbers come from run files, not AI text',
                                 '246 tests; reruns reproduce every reported number',
                                 '[team: what you changed]'], size=15)

# 16 Demo / close -----------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, ASPHALT)
for i in range(6):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6 + i * 1.0), Inches(3.6), Inches(0.6), Inches(0.08))
    r.fill.solid()
    r.fill.fore_color.rgb = LANE
    r.line.fill.background()
text(s, 0.6, 2.0, 12, 1.2, 'Live demo', size=48, bold=True, font=HEAD, color=WHITE)
bullets(s, 0.6, 4.0, 12, 2.4, ['Upload a road photo: lanes, vehicles, signs, Grad-CAM',
                               'Upload a clip: tracked vehicles and lane-departure banner',
                               'Code and weights: github.com/msm31306/road-scene-analyzer'], size=20, color=WHITE)

prs.save(OUT)
print(OUT, len(prs.slides), 'slides')
