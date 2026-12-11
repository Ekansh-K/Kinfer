"""Kaggle-blue ASCII/Unicode logo and diagonal metallic shine intro for Kinfer CLI."""
import math
import os
import shutil
import sys
import time

from . import __version__

RESET = '\x1b[0m'
HIDE_CURSOR = '\x1b[?25l'
SHOW_CURSOR = '\x1b[?25h'

# Blocky pixel-grid KINFER wordmark (5 rows x 42 cols).
WORDMARK_LINES = (
    '██  ██  ██  ██  ██  ██████  ██████  █████ ',
    '██ ██   ██  ███ ██  ██      ██      ██  ██',
    '████    ██  ██████  █████   █████   █████ ',
    '██ ██   ██  ██ ███  ██      ██      ██ ██ ',
    '██  ██  ██  ██  ██  ██      ██████  ██  ██',
)


def _build_emblem_lines(rows=15, cols=35):
    """Build the circular ASCII-textured K emblem with diagonal slash."""
    cx = (cols - 1) / 2.0
    cy = (rows - 1) / 2.0
    rx = cols * 0.47
    ry = rows * 0.48
    tex_chars = '#@X#=+:.-'

    lines = []
    for r in range(rows):
        ny = (r - cy) / ry
        row_chars = []
        for c in range(cols):
            nx = (c - cx) / rx
            dist = math.hypot(nx, ny)
            if dist > 1.0:
                row_chars.append(' ')
                continue

            # Stylized K geometry inside the emblem (normalized coords [-1, 1]).
            in_stem = (-0.54 <= nx <= -0.22) and (-0.70 <= ny <= 0.70)
            in_top_serif = (-0.64 <= nx <= -0.18) and (-0.70 <= ny <= -0.56)
            in_bot_serif = (-0.64 <= nx <= -0.18) and (0.56 <= ny <= 0.70)

            # Upper diagonal arm of K: runs from (-0.24, 0.04) to (0.52, -0.70).
            upper_center = -0.24 + (-ny + 0.04) * 0.96
            in_upper = (-0.70 <= ny <= 0.06) and (abs(nx - upper_center) <= 0.17) and (nx >= -0.26)
            in_upper_serif = (0.34 <= nx <= 0.66) and (-0.70 <= ny <= -0.56)

            # Lower diagonal leg of K: runs from (-0.16, -0.02) to (0.54, 0.70).
            lower_center = -0.14 + (ny + 0.02) * 0.96
            in_lower = (-0.04 <= ny <= 0.70) and (abs(nx - lower_center) <= 0.17) and (nx >= -0.20)
            in_lower_serif = (0.34 <= nx <= 0.66) and (0.56 <= ny <= 0.70)

            # Diagonal slash cutting bottom-left to top-right across the K.
            slash_dist = abs((ny + 0.03) + (nx - 0.02) * 0.94)
            in_slash = (slash_dist < 0.092) and (-0.66 <= nx <= 0.66) and (-0.66 <= ny <= 0.66)

            is_k = (in_stem or in_top_serif or in_bot_serif or in_upper or in_upper_serif or in_lower or in_lower_serif)

            if in_slash and is_k:
                row_chars.append(' ')
            elif dist > 0.915 and not is_k:
                # Crisp single-char circular rim matching the ASCII medallion frame.
                if abs(ny) > 0.78:
                    row_chars.append('=' if (c + r) % 2 == 0 else '-')
                elif abs(nx) > 0.84 and abs(ny) < 0.34:
                    row_chars.append('|')
                else:
                    row_chars.append('/' if nx * ny < 0 else '\\')
            elif is_k:
                # Bright solid core with subtle shaded edges.
                edge = (
                    (in_stem and (nx < -0.50 or nx > -0.26))
                    or (in_upper and abs(nx - upper_center) > 0.125)
                    or (in_lower and abs(nx - lower_center) > 0.125)
                )
                row_chars.append('▓' if edge else '█')
            else:
                # Interior ASCII texture around the K.
                if in_slash:
                    row_chars.append('/' if (r + c) % 3 == 0 else ' ')
                else:
                    h = (r * 17 + c * 31 + (r ^ c) * 7) % 19
                    if dist > 0.74 and h < 6:
                        row_chars.append('░')
                    elif h < 4:
                        row_chars.append('▒')
                    elif h < 13:
                        row_chars.append(tex_chars[(r * 5 + c * 3) % len(tex_chars)])
                    else:
                        row_chars.append(' ')
        lines.append(''.join(row_chars))
    return tuple(lines)


EMBLEM_LINES = _build_emblem_lines(rows=15, cols=35)
COMPACT_EMBLEM_LINES = _build_emblem_lines(rows=11, cols=27)

_FG_BLOCKS = set('█▓▀▄')


def _supports_color(stream):
    if os.environ.get('NO_COLOR') is not None:
        return False
    if os.environ.get('TERM') == 'dumb':
        return False
    return bool(getattr(stream, 'isatty', lambda: False)())


def _compose_lines(compact=False):
    emblem = COMPACT_EMBLEM_LINES if compact else EMBLEM_LINES
    width = max(max(len(x) for x in emblem), max(len(x) for x in WORDMARK_LINES))
    combined = []
    for line in emblem:
        pad = (width - len(line)) // 2
        combined.append((' ' * pad) + line + (' ' * (width - len(line) - pad)))
    combined.append(' ' * width)
    for line in WORDMARK_LINES:
        pad = (width - len(line)) // 2
        combined.append((' ' * pad) + line + (' ' * (width - len(line) - pad)))
    return combined, width


def _lerp(a, b, t):
    return int(round(a + (b - a) * t))


def _rgb(r, g, b):
    return f'\x1b[38;2;{r};{g};{b}m'


def _base_color(ch, row, total_rows):
    """Kaggle-blue metallic resting gradient: bright electric blue on K/wordmark, deeper steel-blue on texture."""
    t = row / max(1, total_rows - 1)
    if ch in _FG_BLOCKS:
        # Kaggle primary blue (#1AA3F0 -> #20BEFF -> #52D4FF).
        r = _lerp(24, 86, t)
        g = _lerp(168, 218, t)
        b = _lerp(245, 255, t)
        return (r, g, b)
    # Textured circular surround: deep ocean/steel Kaggle blue.
    r = _lerp(12, 30, t)
    g = _lerp(92, 140, t)
    b = _lerp(148, 205, t)
    return (r, g, b)


def _render_frame(lines, ray_pos=None, use_color=True, indent=2):
    total_rows = len(lines)
    prefix = ' ' * indent
    out_lines = []
    for r, line in enumerate(lines):
        if not use_color:
            out_lines.append(prefix + line.rstrip())
            continue
        buf = [prefix]
        for c, ch in enumerate(line):
            if ch == ' ':
                buf.append(' ')
                continue
            br, bg, bb = _base_color(ch, r, total_rows)
            bold = ''
            if ray_pos is not None:
                # Diagonal coordinate sweeping top-left -> bottom-right.
                diag = c * 0.45 + r * 1.45
                delta = abs(diag - ray_pos)
                if delta < 7.5:
                    # Smooth bell-curve metallic glint: sky-cyan halo + bright ice-white specular core.
                    halo = math.exp(-((delta / 4.2) ** 2))
                    core = math.exp(-((delta / 1.75) ** 2))
                    # Mix base -> cyan halo -> pure metallic white-ice core.
                    tr = _lerp(br, 145, halo * 0.75)
                    tg = _lerp(bg, 238, halo * 0.80)
                    tb = _lerp(bb, 255, halo * 0.90)
                    br = _lerp(tr, 248, core * 0.95)
                    bg = _lerp(tg, 254, core * 0.95)
                    bb = _lerp(tb, 255, core * 0.95)
                    if core > 0.35:
                        bold = '\x1b[1m'
            buf.append(f'{bold}{_rgb(br, bg, bb)}{ch}{RESET}' if bold else f'{_rgb(br, bg, bb)}{ch}')
        buf.append(RESET)
        out_lines.append(''.join(buf))
    return out_lines


def render_intro_banner(stream=None, animate=True, compact=None):
    """Display the circular K emblem + KINFER wordmark with a diagonal metallic shine."""
    stream = stream or sys.stdout
    use_color = _supports_color(stream)
    is_tty = bool(getattr(stream, 'isatty', lambda: False)())

    if compact is None:
        term_rows = shutil.get_terminal_size((80, 30)).lines
        compact = term_rows < 30

    lines, width = _compose_lines(compact=compact)
    subtitle = f'v{__version__}  •  Qwen4-35B-A3B Dual-T4 on Kaggle'
    sub_pad = 2 + max(0, (width - len(subtitle)) // 2)
    sub_line = (
        f"{' ' * sub_pad}{_rgb(95, 195, 240)}{subtitle}{RESET}"
        if use_color
        else f"{' ' * sub_pad}{subtitle}"
    )

    do_anim = (
        animate
        and is_tty
        and use_color
        and os.environ.get('KINFER_NO_ANIM', '').lower() not in ('1', 'true', 'yes')
    )

    if not do_anim:
        frame = _render_frame(lines, ray_pos=None, use_color=use_color)
        stream.write('\n' + '\n'.join(frame) + '\n' + sub_line + '\n')
        stream.flush()
        return

    max_diag = (width - 1) * 0.45 + (len(lines) - 1) * 1.45
    start_pos = -6.0
    end_pos = max_diag + 7.5
    steps = 26
    frame_delay = 0.028  # ~0.75s smooth diagonal metallic sweep

    stream.write('\n')
    try:
        stream.write(HIDE_CURSOR)
        first_frame = _render_frame(lines, ray_pos=start_pos, use_color=True)
        stream.write('\n'.join(first_frame) + '\n' + sub_line + '\n')
        stream.flush()

        move_up = len(lines) + 1
        for i in range(1, steps + 1):
            time.sleep(frame_delay)
            pos = start_pos + (end_pos - start_pos) * (i / steps)
            frame = _render_frame(lines, ray_pos=pos, use_color=True)
            stream.write(f'\x1b[{move_up}A' + '\n'.join(frame) + '\n' + sub_line + '\n')
            stream.flush()

        # Settle onto the clean resting Kaggle-blue gradient.
        final_frame = _render_frame(lines, ray_pos=None, use_color=True)
        stream.write(f'\x1b[{move_up}A' + '\n'.join(final_frame) + '\n' + sub_line + '\n')
        stream.flush()
    finally:
        stream.write(SHOW_CURSOR + RESET)
        stream.flush()
