"""Dual-GPU + host RAM/page-fault telemetry and Nsight Systems trace helpers."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import threading
import time

from .common import append_json, command, event, sha256_file, write_json


GPU_FIELDS = [
    'memory.used', 'memory.total', 'utilization.gpu',
    'clocks.sm', 'clocks.mem', 'power.draw', 'power.limit',
    'temperature.gpu', 'clocks_throttle_reasons.sw_power_cap',
    'clocks_throttle_reasons.sw_thermal_slowdown',
]


def read_host_memory():
    """Read Linux MemTotal, MemAvailable, SwapTotal, SwapFree in MiB."""
    info = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(':'):
                info[parts[0][:-1]] = int(parts[1]) / 1024.0
    except OSError:
        return {}
    total = info.get('MemTotal', 0.0)
    avail = info.get('MemAvailable', 0.0)
    swap_total = info.get('SwapTotal', 0.0)
    swap_free = info.get('SwapFree', 0.0)
    return {
        'ram_total_mib': round(total, 1),
        'ram_used_mib': round(max(0.0, total - avail), 1),
        'ram_avail_mib': round(avail, 1),
        'swap_used_mib': round(max(0.0, swap_total - swap_free), 1),
    }


def read_process_io(pid):
    """Read major page faults and storage read bytes for the target process."""
    result = {}
    if pid is None:
        return result
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        result['majflt'] = int(fields[9])
        result['minflt'] = int(fields[7])
    except (OSError, IndexError, ValueError):
        pass
    try:
        for line in Path(f'/proc/{pid}/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                result['disk_read_bytes'] = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return result


class TelemetrySampler:
    """Sample both T4 GPUs plus host RAM/swap and server major page faults every 2s."""

    def __init__(self, path=None, interval=2.0):
        self.path = Path(path) if path else None
        self.interval = interval
        self.pid = None
        self.peak_vram_mib = [0, 0]
        self.peak_ram_mib = 0.0
        self.peak_swap_mib = 0.0
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def attach(self, pid):
        self.pid = pid

    def _run(self):
        while not self.stop_event.is_set():
            ts = time.time()
            host = read_host_memory()
            proc = read_process_io(self.pid)
            self.peak_ram_mib = max(self.peak_ram_mib, host.get('ram_used_mib', 0.0))
            self.peak_swap_mib = max(self.peak_swap_mib, host.get('swap_used_mib', 0.0))
            try:
                r = subprocess.run(
                    ['nvidia-smi', '--query-gpu=' + ','.join(GPU_FIELDS),
                     '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=10,
                )
                for idx, line in enumerate(r.stdout.strip().splitlines()):
                    vals = [v.strip() for v in line.split(',')]
                    if len(vals) != len(GPU_FIELDS):
                        continue
                    row = {'time': ts, 'gpu': idx, **dict(zip(GPU_FIELDS, vals)),
                           **host, **proc}
                    try:
                        used = int(float(row['memory.used']))
                        if idx < len(self.peak_vram_mib):
                            self.peak_vram_mib[idx] = max(self.peak_vram_mib[idx], used)
                    except ValueError:
                        pass
                    self.samples.append(row)
                    if self.path:
                        append_json(self.path, row)
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=12)

    def summary(self):
        by_gpu = {}
        for idx in (0, 1):
            rows = [s for s in self.samples if s.get('gpu') == idx]
            if not rows:
                continue
            def nums(key):
                out = []
                for r in rows:
                    try:
                        out.append(float(r[key]))
                    except (KeyError, ValueError):
                        pass
                return out
            sm = nums('clocks.sm')
            pwr = nums('power.draw')
            temp = nums('temperature.gpu')
            vram = nums('memory.used')
            sw_pwr = sum(1 for r in rows if str(r.get('clocks_throttle_reasons.sw_power_cap', '')).lower() == 'active')
            sw_thm = sum(1 for r in rows if str(r.get('clocks_throttle_reasons.sw_thermal_slowdown', '')).lower() == 'active')
            by_gpu[f'gpu{idx}'] = {
                'samples': len(rows),
                'peak_vram_mib': max(vram) if vram else None,
                'median_sm_mhz': statistics.median(sm) if sm else None,
                'median_power_w': round(statistics.median(pwr), 2) if pwr else None,
                'max_temp_c': max(temp) if temp else None,
                'sw_power_cap_samples': sw_pwr,
                'sw_thermal_samples': sw_thm,
            }
        majflts = [s['majflt'] for s in self.samples if 'majflt' in s]
        disk_reads = [s['disk_read_bytes'] for s in self.samples if 'disk_read_bytes' in s]
        return {
            'gpus': by_gpu,
            'peak_vram_mib': list(self.peak_vram_mib),
            'peak_ram_mib': round(self.peak_ram_mib, 1),
            'peak_swap_mib': round(self.peak_swap_mib, 1),
            'majflt_delta': (majflts[-1] - majflts[0]) if len(majflts) >= 2 else None,
            'disk_read_mib_delta': round((disk_reads[-1] - disk_reads[0]) / (1024 * 1024), 2)
            if len(disk_reads) >= 2 else None,
        }


class Trace:
    """Bounded Nsight Systems wrapper; disabled during uninstrumented timing runs."""

    def __init__(self, directory, enabled=False, window='decode', seconds=5, graph='node', labels=None):
        self.directory = Path(directory)
        self.tool = (os.environ.get('KINF_NSYS') or shutil.which('nsys')) if enabled else None
        self.session = f'kinfer-{os.getpid()}-{time.time_ns()}'
        self.log = self.directory / 'nsys.log'
        self.window = window
        self.seconds = seconds
        self.graph = graph
        self.labels = None if labels is None else frozenset(labels)
        self.collections = []
        self.pending = self.active = self.timer = None
        self.window_error = None
        self.lock = threading.Lock()

    def launch(self, args):
        if not self.tool:
            return args
        return [self.tool, 'launch', '--session-new=' + self.session,
                '--trace=cuda,nvtx', '--cuda-graph-trace=' + self.graph,
                '--show-output=true', *args]

    @contextmanager
    def collect(self, label):
        if not self.tool or (self.labels is not None and label not in self.labels):
            yield
            return
        if self.window == 'decode':
            self.pending = label
            try:
                yield
            finally:
                self.pending = None
                self._stop_active()
                if self.timer:
                    self.timer.cancel()
                    self.timer.join(timeout=120)
                    self.timer = None
                if self.window_error:
                    raise self.window_error
            return
        started = time.time()
        output = self.directory / label
        command([self.tool, 'start', '--session=' + self.session, '--force-overwrite=true',
                 '--output=' + str(output)], self.log, timeout=120)
        try:
            yield
        finally:
            command([self.tool, 'stop', '--session=' + self.session], self.log, timeout=180)
            self.collections.append({'label': label, 'started': started, 'finished': time.time(),
                                     'graph_mode': self.graph, 'report': str(output) + '.nsys-rep'})

    def first_token(self):
        with self.lock:
            if not self.tool or not self.pending or self.active:
                return
            label = self.pending
            self.pending = None
            output = self.directory / label
            started = time.time()
            try:
                command([self.tool, 'start', '--session=' + self.session,
                         '--force-overwrite=true', '--output=' + str(output)], self.log, timeout=120)
                self.active = {'label': label, 'started': started, 'output': output}
                self.timer = threading.Timer(self.seconds, self._stop_active)
                self.timer.daemon = True
                self.timer.start()
            except Exception as exc:
                self.window_error = exc

    def _stop_active(self):
        with self.lock:
            if not self.active:
                return
            item = self.active
            self.active = None
            try:
                command([self.tool, 'stop', '--session=' + self.session], self.log, timeout=180)
                self.collections.append({
                    'label': item['label'], 'started': item['started'], 'finished': time.time(),
                    'graph_mode': self.graph, 'report': str(item['output']) + '.nsys-rep',
                })
            except Exception as exc:
                self.window_error = exc

    def close(self):
        if not self.tool:
            return
        self._stop_active()
        try:
            command([self.tool, 'shutdown', '--session=' + self.session], self.log, timeout=120)
        except Exception:
            pass
        write_json(self.directory / 'trace-collections.json', self.collections)


def merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def duration_ns(ranges):
    return sum(b - a for a, b in merge_ranges(ranges))


def _classify_kernel(name):
    low = name.lower()
    if any(k in low for k in ('peer', 'p2p', 'exchange', 'allreduce', 'scatter', 'gather_rank', 'tp_')):
        return 'tp_exchange'
    if any(k in low for k in ('dflash', 'mtp', 'draft', 'proposal', 'selector')):
        return 'spec_draft'
    if any(k in low for k in ('moe', 'expert', 'router', 'topk')):
        return 'moe_experts'
    if any(k in low for k in ('gdn', 'delta', 'conv1d', 'recurrence', 'ssm')):
        return 'gdn_recurrent'
    if any(k in low for k in ('attn', 'attention', 'flash', 'sparse', 'indexer', 'rope', 'kv_')):
        return 'sparse_attention'
    if any(k in low for k in ('gguf', 'gemm', 'gemv', 'cublas', 'cutlass', 'q8_', 'q4_', 'iq4', 'iq3', 'matvec', 'linear')):
        return 'linear_gguf'
    if any(k in low for k in ('norm', 'rms', 'silu', 'swiglu', 'softmax', 'embed', 'ngram', 'ple', 'hyper', 'hc_')):
        return 'norm_ple_hc'
    return 'other'


def summarize_nsys_sqlite(database, left_ns=None, right_ns=None):
    """Read-only Nsight 2025.3+ SQLite summary with per-GPU activity, categories, and top kernels."""
    database = Path(database)
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute(
            'SELECT k.start, k.end, k.deviceId, s.value '
            'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName'
        ).fetchall()
        mem_rows = []
        try:
            mem_rows = db.execute(
                'SELECT start, end, deviceId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY'
            ).fetchall()
        except sqlite3.OperationalError:
            pass
    if not rows:
        return {'sqlite_sha256': sha256_file(database), 'kernels': 0}
    left = left_ns if left_ns is not None else min(r[0] for r in rows)
    right = right_ns if right_ns is not None else max(r[1] for r in rows)
    by_gpu = {0: [], 1: []}
    by_name = {}
    by_cat = {}
    for start, end, gpu, name in rows:
        a, b = max(left, start), min(right, end)
        if b <= a:
            continue
        dur = b - a
        by_gpu.setdefault(gpu, []).append((a, b))
        entry = by_name.setdefault(name, {'count': 0, 'sum_ns': 0, 'gpus': set()})
        entry['count'] += 1
        entry['sum_ns'] += dur
        entry['gpus'].add(gpu)
        cat = _classify_kernel(name)
        c_entry = by_cat.setdefault(cat, {'count': 0, 'sum_ns': 0})
        c_entry['count'] += 1
        c_entry['sum_ns'] += dur
    window = max(1, right - left)
    total_kernel_ns = max(1, sum(v['sum_ns'] for v in by_cat.values()))
    categories = sorted(
        [{'category': k, 'count': v['count'], 'sum_ms': round(v['sum_ns'] / 1e6, 2),
          'share_pct': round(100.0 * v['sum_ns'] / total_kernel_ns, 2)}
         for k, v in by_cat.items()],
        key=lambda x: -x['sum_ms'],
    )
    top = sorted(
        [{'name': k, 'category': _classify_kernel(k), 'count': v['count'],
          'sum_ms': round(v['sum_ns'] / 1e6, 2),
          'share_pct': round(100.0 * v['sum_ns'] / total_kernel_ns, 2),
          'gpus': sorted(v['gpus'])} for k, v in by_name.items()],
        key=lambda x: -x['sum_ms'],
    )[:25]
    memcpy_ns = 0
    memcpy_bytes = 0
    memcpy_count = 0
    for start, end, _gpu, _kind, nbytes in mem_rows:
        a, b = max(left, start), min(right, end)
        if b > a:
            memcpy_ns += (b - a)
            memcpy_bytes += int(nbytes or 0)
            memcpy_count += 1
    return {
        'sqlite_sha256': sha256_file(database),
        'window_ms': round(window / 1e6, 2),
        'total_kernels': len(rows),
        'total_kernel_ms': round(total_kernel_ns / 1e6, 2),
        'gpu_active_fraction': {str(g): round(duration_ns(r) / window, 4) for g, r in by_gpu.items()},
        'memcpy': {
            'count': memcpy_count,
            'sum_ms': round(memcpy_ns / 1e6, 2),
            'total_mib': round(memcpy_bytes / (1024 * 1024), 2),
        },
        'categories': categories,
        'top_kernels': top,
    }


def export_and_summarize_traces(collections, output_dir, keep_raw=False):
    """Export captured .nsys-rep files to SQLite, summarize SM75 bottlenecks, and prune raw blobs."""
    nsys = os.environ.get('KINF_NSYS') or shutil.which('nsys')
    output_dir = Path(output_dir)
    summaries = []
    for item in collections or []:
        rep = Path(item['report'])
        if not rep.exists() or not nsys:
            summaries.append({**item, 'status': 'missing_report'})
            continue
        sqlite_path = rep.with_suffix('.sqlite')
        try:
            command([nsys, 'export', '--type=sqlite', '--force-overwrite=true',
                     '--output=' + str(sqlite_path), str(rep)],
                    output_dir / 'nsys-export.log', timeout=300)
            summary = summarize_nsys_sqlite(sqlite_path)
            summaries.append({'label': item['label'], 'graph_mode': item['graph_mode'],
                              'status': 'ok', **summary})
            event('nsys_trace_summarized', label=item['label'],
                  kernels=summary.get('total_kernels'),
                  gpu_active=summary.get('gpu_active_fraction'))
        except Exception as exc:
            summaries.append({'label': item['label'], 'status': 'export_failed',
                              'error': str(exc)[-1200:]})
        finally:
            if not keep_raw:
                rep.unlink(missing_ok=True)
                sqlite_path.unlink(missing_ok=True)
    write_json(output_dir / 'nsys-summary.json', summaries)
    return summaries
