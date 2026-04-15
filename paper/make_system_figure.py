from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.path import Path as MPath

figdir = Path('/home/yangdekun/test/paper/figures')
figdir.mkdir(parents=True, exist_ok=True)
pdf_out = figdir / 'fig0_system_overview.pdf'
png_out = figdir / 'fig0_system_overview.png'

# Ultimate Journal Typography
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.8
})

fig, ax = plt.subplots(figsize=(13.8, 5.4))
ax.set_xlim(0, 13.8)
ax.set_ylim(0, 5.4)
ax.axis('off')

# Ultra-clean Palette
C = {
    'text_main': '#0f172a',
    'text_sub': '#475569',
    'bg_white': '#ffffff',
    'line_dark': '#1e293b',
    'line_light': '#94a3b8',
    'group_bg': '#f8fafc',
    'group_edge': '#64748b',
    'tool_bg': '#fdfbf7',
    'tool_edge': '#b45309',
    'abstain_bg': '#fef2f2',
    'abstain_edge': '#b91c1c',
}

def plain_box(x, y, w, h, fc, ec, lw=1.2, ls='solid', z=2):
    patch = Rectangle((x, y), w, h, linewidth=lw, linestyle=ls, edgecolor=ec, facecolor=fc, zorder=z)
    ax.add_patch(patch)
    return patch

def text(x, y, s, size=10.5, weight='normal', color=None, ha='center', va='center', z=5, style='normal'):
    ax.text(x, y, s, fontsize=size, fontweight=weight, fontstyle=style, color=color or C['text_main'], ha=ha, va=va, zorder=z)

def ortho_arrow(pts, color=C['line_dark'], lw=1.2, ms=12, z=4, ls='solid'):
    """Draws a strict orthogonal path arrow (Manhattan routing)."""
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
    path = MPath(pts, codes)
    patch = FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=ms, linewidth=lw, color=color, linestyle=ls, zorder=z)
    ax.add_patch(patch)
    return patch

# ==========================================
# 1. Title and Header
# ==========================================
text(0.2, 5.1, 'A', size=16, weight='bold', ha='left')
text(0.6, 5.1, 'Calibrated Selective Fact-Checking Pipeline (ECE)', size=13, weight='bold', ha='left')
ax.plot([0.2, 13.6], [4.8, 4.8], color=C['line_dark'], linewidth=1.5, zorder=1)

# ==========================================
# 2. Main Layout Groups (Zero Overlap)
# ==========================================
# Verifier Container
plain_box(2.8, 0.4, 7.0, 2.4, C['group_bg'], C['group_edge'], lw=1.2, ls='dashed', z=1)
text(2.9, 2.6, 'ECE Verifier Agent', size=11, weight='bold', color=C['group_edge'], ha='left')

# Tools Container
plain_box(3.8, 3.4, 5.0, 1.2, C['tool_bg'], C['tool_edge'], lw=1.2, ls='dotted', z=1)
text(3.9, 4.4, 'External Evidence Channels', size=10, weight='bold', color=C['tool_edge'], ha='left')

# ==========================================
# 3. Component Boxes
# ==========================================
box_w, box_h = 1.6, 1.0

# Input Claim
plain_box(0.5, 1.1, box_w, box_h, C['bg_white'], C['line_dark'], lw=1.2, z=3)
text(1.3, 1.75, 'Claim', size=11, weight='bold')
text(1.3, 1.4, 'Natural Language\nStatement', size=9, color=C['text_sub'])

# Verifier Step 1: Routing
rt_x, rt_y = 3.2, 1.1
plain_box(rt_x, rt_y, box_w, box_h, C['bg_white'], C['line_dark'], lw=1.2, z=3)
text(rt_x+0.8, rt_y+0.65, 'Routing\nModule', size=10, weight='bold')
text(rt_x+0.8, rt_y+0.25, 'Plan multi-hop\nqueries', size=8, color=C['text_sub'])

# Verifier Step 2: Synthesis
sy_x, sy_y = 5.5, 1.1
plain_box(sy_x, sy_y, box_w, box_h, C['bg_white'], C['line_dark'], lw=1.2, z=3)
text(sy_x+0.8, sy_y+0.65, 'Evidence\nSynthesis', size=10, weight='bold')
text(sy_x+0.8, sy_y+0.25, 'Evaluate source\nreliability cues', size=8, color=C['text_sub'])

# Verifier Step 3: Calibration
ca_x, ca_y = 7.8, 1.1
plain_box(ca_x, ca_y, box_w, box_h, C['bg_white'], C['line_dark'], lw=1.2, z=3)
text(ca_x+0.8, ca_y+0.65, 'Decision\nCalibration', size=10, weight='bold')
text(ca_x+0.8, ca_y+0.25, 'Confidence score\nassessment', size=8, color=C['text_sub'])

# Tool Boxes (Side-by-side)
tool_w, tool_h = 1.3, 0.7
plain_box(4.0, 3.6, tool_w, tool_h, C['bg_white'], C['tool_edge'], lw=1.0, z=3)
text(4.65, 3.95, 'Web Search', size=9, weight='bold', color=C['tool_edge'])

plain_box(5.65, 3.6, tool_w, tool_h, C['bg_white'], C['tool_edge'], lw=1.0, z=3)
text(6.3, 3.95, 'Sci-Databases', size=9, weight='bold', color=C['tool_edge'])

plain_box(7.3, 3.6, tool_w, tool_h, C['bg_white'], C['tool_edge'], lw=1.0, z=3)
text(7.95, 3.95, 'Code Engine', size=9, weight='bold', color=C['tool_edge'])

# Outputs
out_w, out_h = 1.8, 0.9
plain_box(11.4, 1.9, out_w, out_h, C['bg_white'], C['line_dark'], lw=1.2, z=3)
text(12.3, 2.5, 'Confirmed /\nRefuted', size=10, weight='bold')
text(12.3, 2.15, 'High confidence', size=8, style='italic', color=C['text_sub'])

plain_box(11.4, 0.4, out_w, out_h, C['abstain_bg'], C['abstain_edge'], lw=1.5, z=3)
text(12.3, 1.0, 'Uncertain', size=11, weight='bold', color=C['abstain_edge'])
text(12.3, 0.65, 'Abstain (low conf.)', size=8, style='italic', color=C['abstain_edge'])

# ==========================================
# 4. Strict Orthogonal Routing (No Crossings)
# ==========================================

# Claim -> Routing
ortho_arrow([(2.1, 1.6), (3.2, 1.6)])
text(2.65, 1.75, 'Input', size=8, color=C['text_sub'])

# Routing -> Synthesis
ortho_arrow([(rt_x+box_w, 1.6), (sy_x, 1.6)])

# Synthesis -> Calibration
ortho_arrow([(sy_x+box_w, 1.6), (ca_x, 1.6)])

# Synthesis <-> Tools (Vertical strict lines)
ortho_arrow([(6.1, 2.1), (6.1, 3.4)])
text(5.9, 2.75, 'Query', size=8, color=C['tool_edge'], ha='right')

ortho_arrow([(6.5, 3.4), (6.5, 2.1)])
text(6.7, 2.75, 'Evidence', size=8, color=C['tool_edge'], ha='left')

# Verifier Feedback Loop (Synthesis back to Routing)
ortho_arrow([(6.3, 1.1), (6.3, 0.7), (4.0, 0.7), (4.0, 1.1)])
text(5.15, 0.55, 'Iterative Gathering (≤8 Rounds)', size=8, color=C['text_sub'])

# Calibration -> Standard Output
ortho_arrow([(ca_x+box_w, 1.8), (10.4, 1.8), (10.4, 2.35), (11.4, 2.35)])
text(10.4, 2.5, 'Threshold\nMet', size=8, color=C['text_sub'])

# Calibration -> Abstain Output
ortho_arrow([(ca_x+box_w, 1.4), (10.4, 1.4), (10.4, 0.85), (11.4, 0.85)], color=C['abstain_edge'], lw=1.5)
text(10.4, 0.6, 'Conflict /\nWeak Evidence', size=8, color=C['abstain_edge'])

# ==========================================
# 5. Footer Line
# ==========================================
ax.plot([0.2, 13.6], [0.1, 0.1], color=C['line_light'], linewidth=1.0, zorder=1)

plt.tight_layout(pad=0)
fig.savefig(pdf_out, dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(png_out, dpi=300, bbox_inches='tight', facecolor='white')
print(pdf_out)
print(png_out)
