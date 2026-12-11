"""Kaggle-blue terminal UI: arrow-key menus, prompts, panels, and tables."""
import getpass
import os
import shutil
import sys

from .banner import HIDE_CURSOR, RESET, SHOW_CURSOR, _rgb, _supports_color

BOLD = '\x1b[1m'
ACCENT = (32, 190, 255)
ICE = (225, 245, 255)
STEEL = (120, 165, 205)
DIM = (70, 105, 140)
OK = (90, 220, 170)
WARN = (255, 195, 95)
ERR = (255, 115, 115)
SEL_BG = (14, 52, 86)

def _enable_windows_vt():
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return
    except Exception:
        pass
    os.system('')


if os.name == 'nt':
    _enable_windows_vt()
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, 'reconfigure'):
            try:
                _stream.reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass


def color_on():
    return _supports_color(sys.stdout)


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get('TERM') != 'dumb'


def paint(text, rgb, bold=False):
    if not color_on():
        return text
    return f"{BOLD if bold else ''}{_rgb(*rgb)}{text}{RESET}"


def _cols():
    return shutil.get_terminal_size((80, 24)).columns


def _fit(text, width):
    return text if len(text) <= width else text[:max(0, width - 1)] + '…'


def step(msg):
    print(f"  {paint('›', ACCENT, True)} {paint(msg, STEEL)}", flush=True)


def success(msg):
    print(f"  {paint('✔', OK, True)} {paint(msg, ICE)}")


def warn(msg):
    print(f"  {paint('!', WARN, True)} {paint(msg, WARN)}")


def error(msg):
    print(f"  {paint('✖', ERR, True)} {paint(msg, ERR)}")


def _question(text):
    return f"{paint('?', ACCENT, True)} {paint(text, ICE, True)}"


class Cancelled(Exception):
    """Raised when the user presses esc in a prompt."""


def _win_copy_clipboard(text):
    import ctypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_int
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = ctypes.c_int
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_int
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_int
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    raw = (text + '\0').encode('utf-16-le')
    hmem = kernel32.GlobalAlloc(0x0002, len(raw))  # GMEM_MOVEABLE
    if not hmem:
        return False
    ptr = kernel32.GlobalLock(hmem)
    if not ptr:
        kernel32.GlobalFree(hmem)
        return False
    ctypes.memmove(ptr, raw, len(raw))
    kernel32.GlobalUnlock(hmem)

    if not user32.OpenClipboard(None):
        kernel32.GlobalFree(hmem)
        return False
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(13, hmem):  # CF_UNICODETEXT
            kernel32.GlobalFree(hmem)
            return False
        return True
    finally:
        user32.CloseClipboard()


def _win_read_clipboard():
    import ctypes
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_int
    user32.GetClipboardData.argtypes = [ctypes.c_uint]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_int
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_int

    if not user32.OpenClipboard(None):
        return ''
    try:
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        if not handle:
            return ''
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ''
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _emit_osc52(text):
    if not getattr(sys.stdout, 'isatty', lambda: False)():
        return False
    import base64
    b64 = base64.b64encode(text.encode('utf-8')).decode('ascii')
    sys.stdout.write(f'\x1b]52;c;{b64}\x07')
    sys.stdout.flush()
    return True


def copy_clipboard(text):
    """Copy text to the OS clipboard across Windows, macOS, and Linux. Returns (ok, method)."""
    import subprocess
    if os.name == 'nt':
        try:
            if _win_copy_clipboard(text):
                return True, 'win32'
        except Exception:
            pass
        if shutil.which('clip'):
            try:
                res = subprocess.run(['clip'], input=text.encode('utf-16-le'),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
                if res.returncode == 0:
                    return True, 'clip'
            except Exception:
                pass
        return False, 'unavailable'

    if sys.platform == 'darwin':
        if shutil.which('pbcopy'):
            try:
                res = subprocess.run(['pbcopy'], input=text.encode('utf-8'),
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
                if res.returncode == 0:
                    return True, 'pbcopy'
            except Exception:
                pass
        return (_emit_osc52(text), 'osc52') if getattr(sys.stdout, 'isatty', lambda: False)() else (False, 'unavailable')

    # Linux: prefer native clipboard daemons (DEVNULL avoids xclip/wl-copy background pipe hang).
    cmds = []
    if os.environ.get('WAYLAND_DISPLAY') and shutil.which('wl-copy'):
        cmds.append(('wl-copy', ['wl-copy']))
    if os.environ.get('DISPLAY'):
        if shutil.which('xclip'):
            cmds.append(('xclip', ['xclip', '-selection', 'clipboard']))
        if shutil.which('xsel'):
            cmds.append(('xsel', ['xsel', '--clipboard', '--input']))
    if os.environ.get('KITTY_WINDOW_ID') and shutil.which('kitty'):
        cmds.append(('kitty', ['kitty', '+kitten', 'clipboard']))

    for name, cmd in cmds:
        try:
            res = subprocess.run(cmd, input=text.encode('utf-8'),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            if res.returncode == 0:
                return True, name
        except Exception:
            pass

    # Fallback: OSC 52 (persists in kitty/WezTerm/Alacritty/VS Code/SSH) and tkinter (X11).
    osc_ok = _emit_osc52(text)
    if os.environ.get('DISPLAY'):
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
            root.destroy()
            return True, ('osc52+tkinter' if osc_ok else 'tkinter')
        except Exception:
            pass
    if osc_ok:
        return True, 'osc52'
    return False, 'unavailable'


def _read_clipboard():
    """Best-effort clipboard read across Windows, macOS, and Linux."""
    import subprocess
    if os.name == 'nt':
        try:
            val = _win_read_clipboard()
            if val:
                return val
        except Exception:
            pass
        if shutil.which('powershell'):
            try:
                res = subprocess.run(['powershell', '-NoProfile', '-Command', 'Get-Clipboard'],
                                     capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3)
                if res.returncode == 0 and res.stdout:
                    return res.stdout.rstrip('\r\n')
            except Exception:
                pass
        return ''

    if sys.platform == 'darwin':
        cmds = [['pbpaste']]
    else:
        cmds = []
        if os.environ.get('WAYLAND_DISPLAY'):
            cmds.append(['wl-paste', '-n'])
        if os.environ.get('DISPLAY'):
            cmds.append(['xclip', '-o', '-selection', 'clipboard'])
            cmds.append(['xsel', '-ob'])
        if os.environ.get('KITTY_WINDOW_ID'):
            cmds.append(['kitty', '+kitten', 'clipboard', '--get-clipboard'])

    for cmd in cmds:
        if shutil.which(cmd[0]):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True,
                                     encoding='utf-8', errors='replace', timeout=2)
                if res.returncode == 0 and res.stdout:
                    return res.stdout
            except Exception:
                pass

    if os.name != 'nt' and sys.platform != 'darwin' and os.environ.get('DISPLAY'):
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            val = root.clipboard_get()
            root.destroy()
            return val or ''
        except Exception:
            pass
    return ''


def _append_chars(buf, text, secret):
    added = [ch for ch in text if ch.isprintable() and ch not in ('\r', '\n')]
    if added:
        buf.extend(added)
        sys.stdout.write(('•' * len(added)) if secret else ''.join(added))


def prompt(text, default=None, secret=False):
    """Line input supporting Ctrl+Shift+V (bracketed paste), Ctrl+V, Backspace, and Esc."""
    hint = paint(f' ({default})', DIM) if default not in (None, '') else ''
    q = f"{_question(text)}{hint}{paint(' › ', STEEL)}"
    if not interactive():
        raw = (getpass.getpass(q) if secret else input(q)).strip()
        return raw or ('' if default is None else str(default))

    sys.stdout.write(q)
    sys.stdout.flush()
    buf = []

    if os.name == 'nt':
        import msvcrt
        while True:
            ch = msvcrt.getwch()
            if ch in ('\x00', '\xe0'):
                msvcrt.getwch()
                continue
            if ch == '\x03':
                sys.stdout.write('\n')
                raise KeyboardInterrupt
            if ch == '\x1b':
                sys.stdout.write('\n')
                raise Cancelled
            if ch in ('\r', '\n'):
                # Drain any trailing LF from a CRLF paste so it does not submit the next prompt.
                while msvcrt.kbhit():
                    nxt = msvcrt.getwch()
                    if nxt not in ('\r', '\n'):
                        break
                break
            if ch == '\x16':  # Ctrl+V
                _append_chars(buf, _read_clipboard(), secret)
            elif ch in ('\x08', '\x7f'):
                if buf:
                    buf.pop()
                    sys.stdout.write('\b \b')
            elif ch == '\x15':  # Ctrl+U
                sys.stdout.write('\b \b' * len(buf))
                buf.clear()
            else:
                _append_chars(buf, ch, secret)
            sys.stdout.flush()
        sys.stdout.write('\n')
        raw = ''.join(buf).strip()
        return raw or ('' if default is None else str(default))

    import select as _select
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    in_paste = False
    try:
        tty.setraw(fd)
        sys.stdout.write('\x1b[?2004h')  # enable bracketed paste
        sys.stdout.flush()
        pending = b''
        while True:
            if not pending:
                pending = os.read(fd, 4096)
                if not pending:
                    break
            if pending.startswith(b'\x1b[200~'):
                in_paste = True
                pending = pending[6:]
                continue
            if pending.startswith(b'\x1b[201~'):
                in_paste = False
                pending = pending[6:]
                continue
            b0 = pending[0:1]
            pending = pending[1:]
            if b0 == b'\x03':
                sys.stdout.write('\r\n')
                raise KeyboardInterrupt
            if b0 == b'\x1b':
                # Distinguish standalone Esc from an escape/CSI sequence (arrows, bracketed paste).
                if not pending and _select.select([fd], [], [], 0.03)[0]:
                    pending = os.read(fd, 4096)
                if not pending:
                    sys.stdout.write('\r\n')
                    raise Cancelled
                if pending.startswith(b'[200~'):
                    in_paste = True
                    pending = pending[5:]
                elif pending.startswith(b'[201~'):
                    in_paste = False
                    pending = pending[5:]
                elif pending.startswith(b'['):
                    # Consume CSI sequence up to final byte (0x40..0x7E).
                    i = 1
                    while i < len(pending) and not (0x40 <= pending[i] <= 0x7E):
                        i += 1
                    pending = pending[i + 1:]
                elif pending.startswith(b'O'):
                    pending = pending[2:]
                continue
            if not in_paste and b0 in (b'\r', b'\n'):
                break
            if in_paste and b0 in (b'\r', b'\n'):
                continue
            if not in_paste and b0 == b'\x16':  # Ctrl+V
                _append_chars(buf, _read_clipboard(), secret)
            elif not in_paste and b0 in (b'\x7f', b'\x08'):
                if buf:
                    buf.pop()
                    sys.stdout.write('\b \b')
            elif not in_paste and b0 == b'\x15':  # Ctrl+U
                sys.stdout.write('\b \b' * len(buf))
                buf.clear()
            else:
                # Decode printable UTF-8 chunk (fast path for pasted ASCII/UTF-8 text).
                chunk = b0
                while pending and pending[0] >= 0x20 and pending[0] != 0x7F:
                    chunk += pending[0:1]
                    pending = pending[1:]
                _append_chars(buf, chunk.decode('utf-8', errors='ignore'), secret)
            sys.stdout.flush()
    finally:
        sys.stdout.write('\x1b[?2004l')
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    sys.stdout.write('\n')
    raw = ''.join(buf).strip()
    return raw or ('' if default is None else str(default))


def pause():
    if interactive():
        sys.stdout.write(paint('\npress any key to return', DIM))
        sys.stdout.flush()
        _read_key(raw=True)


def clear():
    if interactive():
        sys.stdout.write('\x1b[H\x1b[2J')
        sys.stdout.flush()


def alt_screen(on):
    if interactive():
        sys.stdout.write('\x1b[?1049h' if on else '\x1b[?1049l')
        sys.stdout.flush()


def confirm(text, default_yes=True):
    if not sys.stdin.isatty():
        return default_yes
    idx = select(text, [('Yes', ''), ('No', '')], default=0 if default_yes else 1)
    return idx == 0


def _read_key(raw=False):
    """Read one key. raw=True keeps j/k/q as plain characters (for text input)."""
    nav = {} if raw else {'k': 'up', 'j': 'down', 'q': 'esc'}
    if os.name == 'nt':
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ('\x00', '\xe0'):
            return {'H': 'up', 'P': 'down'}.get(msvcrt.getwch(), '')
        if ch == '\x03':
            raise KeyboardInterrupt
        return {'\r': 'enter', '\n': 'enter', '\x1b': 'esc', '\x08': 'backspace', **nav}.get(ch, ch)

    import select as _select
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1)
        if ch == b'\x1b':
            seq = b''
            while len(seq) < 2 and _select.select([fd], [], [], 0.03)[0]:
                seq += os.read(fd, 1)
            return {b'[A': 'up', b'[B': 'down', b'OA': 'up', b'OB': 'down'}.get(seq, 'esc' if not seq else '')
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if ch == b'\x03':
        raise KeyboardInterrupt
    name = {b'\r': 'enter', b'\n': 'enter', b'\x7f': 'backspace', b'\x08': 'backspace'}.get(ch)
    if name:
        return name
    text = ch.decode('utf-8', errors='ignore')
    return nav.get(text, text)


def _menu_lines(title, labels, descs, idx, hint):
    width = _cols() - 2
    lw = max(len(x) for x in labels)
    lines = [_question(title)]
    for n, (label, desc) in enumerate(zip(labels, descs)):
        plain = f'  {label.ljust(lw)}   {desc}'.rstrip()
        plain = _fit(plain, width - 2)
        label_part, desc_part = plain[:2 + lw], plain[2 + lw:]
        if not color_on():
            lines.append(('❯' if n == idx else ' ') + plain[1:])
        elif n == idx:
            bg = f'\x1b[48;2;{SEL_BG[0]};{SEL_BG[1]};{SEL_BG[2]}m'
            pad = ' ' * max(0, width - 2 - len(plain))
            lines.append(
                f'{bg}{BOLD}{_rgb(*ACCENT)}❯ {_rgb(*ICE)}{label_part[2:]}{RESET}'
                f'{bg}{_rgb(*STEEL)}{desc_part}{pad} {RESET}'
            )
        else:
            lines.append(f'  {_rgb(*STEEL)}{label_part[2:]}{RESET}{_rgb(*DIM)}{desc_part}{RESET}')
    lines.append(paint(hint, DIM))
    return lines


def select(title, items, default=0, hint='↑/↓ move · enter select · esc back'):
    """Arrow-key single choice. Items are labels or (label, description). Returns index or None."""
    labels = [i[0] if isinstance(i, tuple) else i for i in items]
    descs = [i[1] if isinstance(i, tuple) else '' for i in items]

    if not interactive():
        print(_question(title))
        for n, (label, desc) in enumerate(zip(labels, descs), 1):
            print(f'  {n}. {label}' + (f'  {desc}' if desc else ''))
        raw = input(f'Select [1-{len(items)}] ({default + 1}): ').strip().lower()
        if raw in ('q', 'esc', 'back'):
            return None
        try:
            choice = int(raw) - 1 if raw else default
        except ValueError:
            return None
        return choice if 0 <= choice < len(items) else None

    out = sys.stdout
    idx = default
    drawn = 0
    out.write(HIDE_CURSOR)
    try:
        while True:
            lines = _menu_lines(title, labels, descs, idx, hint)
            if drawn:
                out.write(f'\x1b[{drawn}A')
            out.write(''.join(f'\r\x1b[2K{line}\n' for line in lines))
            out.flush()
            drawn = len(lines)
            key = _read_key()
            if key == 'up':
                idx = (idx - 1) % len(items)
            elif key == 'down':
                idx = (idx + 1) % len(items)
            elif key == 'enter':
                break
            elif key == 'esc':
                idx = None
                break
            elif key.isdigit() and 1 <= int(key) <= len(items):
                idx = int(key) - 1
                break
    finally:
        if drawn:
            out.write(f'\x1b[{drawn}A\r\x1b[J')
        out.write(SHOW_CURSOR)
        out.flush()
    chosen = paint(labels[idx], ACCENT, True) if idx is not None else paint('cancelled', DIM)
    print(f"{paint('✔', OK, True) if idx is not None else paint('·', DIM)} {paint(title, ICE)} {paint('·', DIM)} {chosen}")
    return idx


def panel(title, rows):
    """Rounded box. Rows are (key, value) or (key, value, rgb)."""
    kw = max(len(r[0]) for r in rows)
    max_inner = max(20, _cols() - 6)
    body = [(r[0], _fit(str(r[1]), max_inner - kw - 3), r[2] if len(r) > 2 else ICE) for r in rows]
    inner = min(max_inner, max([kw + 3 + len(v) for _, v, _ in body] + [len(title) + 2]))
    border = DIM
    out = [paint('╭─ ', border) + paint(title, ACCENT, True) + paint(' ' + '─' * (inner - len(title) - 1) + '╮', border)]
    for key, value, rgb in body:
        pad = ' ' * (inner - kw - 3 - len(value))
        out.append(f"{paint('│', border)} {paint(key.ljust(kw), STEEL)}   {paint(value, rgb)}{pad} {paint('│', border)}")
    out.append(paint('╰' + '─' * (inner + 2) + '╯', border))
    return '\n'.join(out)


def table(headers, rows, align=None, emphasize_last=False):
    """Plain-width aligned table. Cells are strings or (text, rgb)."""
    align = align or ['<'] + ['>'] * (len(headers) - 1)
    cells = [[c if isinstance(c, tuple) else (str(c), ICE) for c in row] for row in rows]
    widths = [max([len(h)] + [len(r[i][0]) for r in cells]) for i, h in enumerate(headers)]

    def fmt(text, i):
        return f'{text:{align[i]}{widths[i]}}'

    rule = paint('─' * (sum(widths) + 3 * (len(widths) - 1)), DIM)
    out = ['   '.join(paint(fmt(h, i), ACCENT, True) for i, h in enumerate(headers)), rule]
    for n, row in enumerate(cells):
        last = emphasize_last and n == len(cells) - 1
        if last:
            out.append(rule)
        out.append('   '.join(paint(fmt(t, i), ACCENT if last else rgb, last) for i, (t, rgb) in enumerate(row)))
    return '\n'.join(out)
