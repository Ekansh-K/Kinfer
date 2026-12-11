"""Kinfer v2 experiment runner for Qwen4-35B-A3B dual-T4 benchmarks, quality, and SM75 profiling."""
import argparse
import os
from pathlib import Path
import time
import traceback

from .common import config_path, event, read_json, write_json
from .conversation import chat_conversation_suite, conversation_suite
from .data import prepare as prepare_quality_tasks
from .engines import (
    attach_dflash2_q8_0, build_engine, create_server,
    download_model_bundle, environment,
)
from .measure import copy_lookup_bench, retrieval_suite, speed_suite, thinking_math_bench, vision_smoke
from .quality import run_suite as run_quality_suite, score as score_quality_suite
from .telemetry import export_and_summarize_traces


def _run_arm(engine, binary, bundle, profile, protocol, arm_dir, prompt_lengths=None, output_length=None,
             greedy=True, quality_tasks=None, scratch=None, deadline=None):
    arm_dir.mkdir(parents=True, exist_ok=True)
    record = {'profile': profile, 'status': 'running'}
    event('arm_start', engine=engine, arm=profile['id'],
          context=profile.get('context_tokens', protocol['context_tokens']))
    quality_responses = None
    trace_collections = None
    try:
        with create_server(engine, binary, bundle, profile, protocol, arm_dir) as server:
            if not profile.get('skip_speed'):
                record['speed'] = speed_suite(
                    server, protocol, arm_dir,
                    prompt_lengths=prompt_lengths, output_length=output_length, greedy=greedy,
                )
            if profile.get('run_vision_smoke') and profile.get('vision', True):
                record['vision'] = vision_smoke(server, protocol, arm_dir)
            if profile.get('run_retrieval'):
                record['retrieval'] = retrieval_suite(server, protocol, arm_dir)
            if profile.get('run_copy_lookup'):
                record['copy_lookup'] = copy_lookup_bench(server, protocol, arm_dir)
            if profile.get('run_thinking_math'):
                record['thinking_math'] = thinking_math_bench(server, protocol, arm_dir)
            if profile.get('run_conversation'):
                record['conversation'] = conversation_suite(server, protocol, arm_dir)
            if profile.get('run_chat_conversation'):
                record['chat_conversation'] = chat_conversation_suite(server, protocol, arm_dir)
            if profile.get('run_quality') and quality_tasks:
                qdir = arm_dir / 'quality'
                qdir.mkdir(parents=True, exist_ok=True)
                quality_responses = run_quality_suite(server, quality_tasks, protocol, qdir, deadline=deadline)
            record['telemetry'] = server.telemetry.summary()
            trace_collections = list(server.trace.collections)
        if trace_collections:
            record['nsys'] = export_and_summarize_traces(trace_collections, arm_dir, keep_raw=False)
        if quality_responses is not None and quality_tasks and scratch is not None:
            record['quality'] = score_quality_suite(
                quality_tasks, quality_responses, protocol, scratch, arm_dir / 'quality',
            )
        record['status'] = 'ok'
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = str(exc)[-4000:]
        record['traceback'] = traceback.format_exc()[-4000:]
        event('arm_failed', engine=engine, arm=profile['id'], error=str(exc)[:600])
    write_json(arm_dir / 'arm-result.json', record)
    event('arm_complete', engine=engine, arm=profile['id'], status=record['status'],
          near_full_tps=(record.get('speed') or {}).get('near_full_median_tps'))
    return record


def _arm_summary(rec, protocol):
    p = rec['profile']
    speed = rec.get('speed') or {}
    return {
        'id': p['id'],
        'status': rec['status'],
        'context': p.get('context_tokens', protocol['context_tokens']),
        'split': p.get('split'),
        'tensor_split': p.get('tensor_split', 'auto'),
        'kv': p.get('kv'),
        'spec_type': p.get('spec_type', 'mtp' if p.get('draft', 0) > 0 else 'none'),
        'draft': p.get('draft', 0),
        'draft_min_p': p.get('draft_min_p'),
        'lookup_ngram': p.get('lookup_ngram'),
        'tp_prompt_partials': p.get('tp_prompt_partials'),
        'tp_transport': p.get('tp_transport'),
        'tensor_attention': p.get('tensor_attention'),
        'expert_placement': p.get('expert_placement'),
        'gpu_clock_floor': p.get('gpu_clock_floor'),
        'ubatch': p.get('ubatch'),
        'trace': bool(p.get('trace', False)),
        'near_full_code_tps': speed.get('near_full_code_tps'),
        'near_full_prose_tps': speed.get('near_full_prose_tps'),
        'near_full_median_tps': speed.get('near_full_median_tps'),
        'near_full_ttft_s': speed.get('near_full_ttft_s'),
        'vision_passed': (rec.get('vision') or {}).get('passed_check'),
        'vision_ttft_s': (rec.get('vision') or {}).get('first_token_seconds'),
        'retrieval_passed': (
            sum(1 for x in rec['retrieval'] if x['correct'])
            if isinstance(rec.get('retrieval'), list) else None
        ),
        'conversation_status': (rec.get('conversation') or {}).get('status'),
        'chat_conversation_status': (rec.get('chat_conversation') or {}).get('status'),
        'copy_lookup_tps': (rec.get('copy_lookup') or {}).get('tps'),
        'thinking_math_tps': (rec.get('thinking_math') or {}).get('tps'),
        'quality': rec.get('quality'),
        'nsys': rec.get('nsys'),
        'peak_vram_mib': (rec.get('telemetry') or {}).get('peak_vram_mib'),
        'peak_ram_mib': (rec.get('telemetry') or {}).get('peak_ram_mib'),
        'peak_swap_mib': (rec.get('telemetry') or {}).get('peak_swap_mib'),
        'majflt_delta': (rec.get('telemetry') or {}).get('majflt_delta'),
        'error': rec.get('error'),
    }


def _phase2_profiles(mode, vision=True):
    """Return ordered (profile, prompt_lengths, output_length) tuples for Phase 2 tracks."""
    if mode == 'phase2_ninfer_iq4xs':
        base = {'split': 'tensor', 'tensor_split': 'auto', 'vision': vision, 'vision_residency': 'overlay'}
        return [
            ({**base, 'id': 'iq4xs-tp-int8-d2-auto', 'kv': 'int8', 'draft': 2, 'draft_min_p': 0.5,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_copy_lookup': True, 'run_thinking_math': True,
              'run_conversation': True, 'run_chat_conversation': True, 'run_quality': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'iq4xs-tp-k8v4-d2-auto', 'kv': 'k8v4', 'draft': 2, 'draft_min_p': 0.5,
              'run_vision_smoke': vision, 'run_retrieval': True},
             [512, 64512], 512),
            ({**base, 'id': 'iq4xs-tp-rk8v4-d2-auto', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'run_vision_smoke': vision, 'run_retrieval': True},
             [512, 64512], 512),
            ({**base, 'id': 'iq4xs-tp-int8-d2-lookup8', 'kv': 'int8', 'draft': 2, 'draft_min_p': 0.5,
              'lookup_ngram': 8, 'lookup_draft_tokens': 7, 'run_copy_lookup': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'iq4xs-tp-int8-d2-host-bf16', 'kv': 'int8', 'draft': 2, 'draft_min_p': 0.5,
              'tp_transport': 'host', 'tp_prompt_partials': 'bf16'},
             [512, 64512], 512),
            ({**base, 'id': 'iq4xs-tp-rk8v4-d2-128k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'context_tokens': 131072, 'run_vision_smoke': vision},
             [130048], 256),
            ({**base, 'id': 'iq4xs-tp-rk8v4-d2-256k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'context_tokens': 262144, 'run_vision_smoke': vision},
             [261120], 256),
        ]
    if mode == 'phase2_ninfer_q4km':
        base = {'split': 'tensor', 'tensor_split': '45,55', 'ubatch': 1024,
                'vision': vision, 'vision_residency': 'overlay'}
        return [
            ({**base, 'id': 'q4km-tp-int8-d2-64k', 'kv': 'int8', 'draft': 2, 'draft_min_p': 0.5,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_thinking_math': True, 'run_chat_conversation': True, 'run_quality': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'q4km-tp-rk8v4-d2-64k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'run_vision_smoke': vision, 'run_retrieval': True},
             [512, 64512], 512),
            ({**base, 'id': 'q4km-tp-rk8v4-d2-128k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'context_tokens': 131072, 'run_vision_smoke': vision},
             [130048], 256),
            ({**base, 'id': 'q4km-tp-rk4v4-d2-256k', 'kv': 'rk4v4', 'draft': 2, 'draft_min_p': 0.5,
              'ubatch': 512, 'context_tokens': 262144, 'run_vision_smoke': vision},
             [261120], 256),
        ]
    if mode == 'phase2_ninfer_iq3s_dflash2':
        base = {'split': 'tensor', 'tensor_split': 'auto', 'vision': vision, 'vision_residency': 'overlay'}
        return [
            ({**base, 'id': 'iq3s-tp-int8-plain-64k', 'kv': 'int8', 'draft': 0,
              'run_thinking_math': True},
             [512, 64512], 512),
            ({**base, 'id': 'iq3s-tp-int8-mtp2-64k', 'kv': 'int8', 'draft': 2, 'draft_min_p': 0.5,
              'run_vision_smoke': vision, 'run_retrieval': True,
              'run_thinking_math': True, 'run_quality': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'iq3s-tp-int8-dflash2-d4-64k', 'kv': 'int8', 'spec_type': 'dflash2',
              'draft': 4, 'draft_min_p': 0.7, 'run_vision_smoke': vision, 'run_thinking_math': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'iq3s-tp-int8-dflash2-d6-64k', 'kv': 'int8', 'spec_type': 'dflash2',
              'draft': 6, 'draft_min_p': 0.6, 'run_thinking_math': True},
             [512, 8192, 64512], 512),
            ({**base, 'id': 'iq3s-tp-rk8v4-mtp2-128k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'context_tokens': 131072, 'run_vision_smoke': vision},
             [130048], 256),
            ({**base, 'id': 'iq3s-tp-rk8v4-mtp2-256k', 'kv': 'rk8v4', 'draft': 2, 'draft_min_p': 0.5,
              'context_tokens': 262144, 'run_vision_smoke': vision},
             [261120], 256),
        ]
    raise ValueError(f'Unknown Phase 2 mode: {mode}')


def _phase3_profiles(mode, vision=True):
    """Return ordered (profile, prompt_lengths, output_length) tuples for Phase 3 combined presets."""
    if mode == 'phase3_quality_preset':
        common = {
            'split': 'tensor', 'ubatch': 1024, 'vision': vision, 'vision_residency': 'overlay',
            'tp_prompt_partials': 'bf16',
        }
        return [
            # Arm 1: Combined MTP2 + lookup8 + bf16 partials + 45,55 split
            ({**common, 'id': 'q4km-combined-mtp2-64k', 'tensor_split': '45,55', 'kv': 'int8',
              'spec_type': 'mtp', 'draft': 2, 'draft_min_p': 0.5,
              'lookup_ngram': 8, 'lookup_draft_tokens': 7, 'prefix_reuse': True,
              'run_vision_smoke': vision, 'run_retrieval': True, 'run_copy_lookup': True,
              'run_thinking_math': True, 'run_chat_conversation': True},
             [512, 8192, 64512], 512),
            # Arm 2: UD-Q4_K_M + attached RadixArk DFlash2 (q8_0, 4 drafts floor 0.7, 44,56 split, no lookup contention)
            ({**common, 'id': 'q4km-dflash2-d4-64k', 'tensor_split': '44,56', 'kv': 'int8',
              'spec_type': 'dflash2', 'draft': 4, 'draft_min_p': 0.7, 'prefix_reuse': True,
              'run_vision_smoke': vision, 'run_retrieval': True, 'run_copy_lookup': True,
              'run_thinking_math': True, 'run_chat_conversation': True},
             [512, 8192, 64512], 512),
            # Arm 3: UD-Q4_K_M + attached RadixArk DFlash2 (q8_0, 6 drafts floor 0.6, 44,56 split)
            ({**common, 'id': 'q4km-dflash2-d6-64k', 'tensor_split': '44,56', 'kv': 'int8',
              'spec_type': 'dflash2', 'draft': 6, 'draft_min_p': 0.6,
              'run_vision_smoke': vision, 'run_copy_lookup': True, 'run_thinking_math': True},
             [512, 8192, 64512], 512),
            # Arm 4 & 5: 128K (rk8v4) and 256K (rk4v4, ubatch 512) with UD-Q4_K_M + DFlash2
            ({**common, 'id': 'q4km-dflash2-d6-128k', 'tensor_split': '44,56', 'kv': 'rk8v4',
              'spec_type': 'dflash2', 'draft': 6, 'draft_min_p': 0.6,
              'context_tokens': 131072, 'run_vision_smoke': vision},
             [130048], 256),
            ({**common, 'id': 'q4km-dflash2-d6-256k', 'tensor_split': '44,56', 'kv': 'rk4v4',
              'spec_type': 'dflash2', 'draft': 6, 'draft_min_p': 0.6,
              'ubatch': 512, 'context_tokens': 262144, 'run_vision_smoke': vision},
             [261120], 256),
        ]
    if mode == 'phase3_fast_preset':
        common = {
            'split': 'tensor', 'tensor_split': 'auto', 'vision': vision, 'vision_residency': 'overlay',
            'spec_type': 'dflash2', 'draft': 6, 'draft_min_p': 0.6,
            'lookup_ngram': 8, 'lookup_draft_tokens': 7, 'tp_prompt_partials': 'bf16',
        }
        return [
            # Arm 1: Combined fast preset (int8 KV, DFlash2 d6 + lookup8 + bf16 partials + chat state)
            ({**common, 'id': 'fast-dflash2-d6-int8-64k', 'kv': 'int8', 'prefix_reuse': True,
              'run_vision_smoke': vision, 'run_retrieval': True, 'run_copy_lookup': True,
              'run_thinking_math': True, 'run_chat_conversation': True},
             [512, 8192, 64512], 512),
            # Arm 2: Combined fast preset with rk8v4 KV at 64K
            ({**common, 'id': 'fast-dflash2-d6-rk8v4-64k', 'kv': 'rk8v4',
              'run_vision_smoke': vision, 'run_retrieval': True},
             [512, 64512], 512),
            # Arm 3 & 4: Combined fast preset with DFlash2 d6 at 128K and 256K
            ({**common, 'id': 'fast-dflash2-d6-rk8v4-128k', 'kv': 'rk8v4',
              'context_tokens': 131072, 'run_vision_smoke': vision},
             [130048], 256),
            ({**common, 'id': 'fast-dflash2-d6-rk8v4-256k', 'kv': 'rk8v4',
              'context_tokens': 262144, 'run_vision_smoke': vision},
             [261120], 256),
        ]
    raise ValueError(f'Unknown Phase 3 mode: {mode}')


def _phase4_profiles(mode, vision=True):
    """Return ordered (profile, prompt_lengths, output_length) tuples for Phase 4 optimization exploration."""
    if mode == 'phase4_quality_sweep':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 1024,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        return [
            ({**common, 'id': 'q4km-v08-d6-p06', 'draft': 6, 'draft_min_p': 0.6,
              'run_vision_smoke': vision}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d10-p045', 'draft': 10, 'draft_min_p': 0.45}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d12-p035', 'draft': 12, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d15-p025', 'draft': 15, 'draft_min_p': 0.25}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d15-p00', 'draft': 15, 'draft_min_p': 0.0}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d12-tuned', 'draft': 12, 'draft_min_p': 0.35,
              'tensor_split': '40,60', 'tensor_attention': 'positions',
              'expert_placement': 'hot', 'gpu_clock_floor': 1590, 'ubatch': 2048}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d12-peer-write', 'draft': 12, 'draft_min_p': 0.35,
              'tp_transport': 'peer-write', 'gpu_clock_floor': 1590}, [512, 64512], 512),
            ({**common, 'id': 'q4km-v08-d12-host', 'draft': 12, 'draft_min_p': 0.35,
              'tp_transport': 'host', 'gpu_clock_floor': 1590}, [512, 64512], 512),
        ]
    if mode == 'phase4_quality_q4km_drafter':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 1024,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        return [
            ({**common, 'id': 'q4km-d4k-d6-p06', 'draft': 6, 'draft_min_p': 0.6,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'q4km-d4k-d10-p045', 'draft': 10, 'draft_min_p': 0.45}, [512, 64512], 512),
            ({**common, 'id': 'q4km-d4k-d12-p035', 'draft': 12, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'q4km-d4k-d15-p025', 'draft': 15, 'draft_min_p': 0.25}, [512, 64512], 512),
            ({**common, 'id': 'q4km-d4k-d15-p00-4060', 'draft': 15, 'draft_min_p': 0.0,
              'tensor_split': '40,60', 'gpu_clock_floor': 1590}, [512, 64512], 512),
            ({**common, 'id': 'q4km-d4k-d12-128k', 'draft': 12, 'draft_min_p': 0.35,
              'kv': 'rk8v4', 'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'q4km-d4k-d12-256k', 'draft': 12, 'draft_min_p': 0.35,
              'kv': 'rk4v4', 'ubatch': 512, 'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_fast_sweep':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        return [
            ({**common, 'id': 'fast-v08-d6-p06', 'draft': 6, 'draft_min_p': 0.6,
              'run_vision_smoke': vision}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d10-p045', 'draft': 10, 'draft_min_p': 0.45}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d12-p035', 'draft': 12, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d15-p025', 'draft': 15, 'draft_min_p': 0.25}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d15-p00', 'draft': 15, 'draft_min_p': 0.0}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d12-tuned', 'draft': 12, 'draft_min_p': 0.35,
              'tensor_split': '40,60', 'tensor_attention': 'positions',
              'expert_placement': 'hot', 'gpu_clock_floor': 1590, 'ubatch': 2048}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d12-rk4v4', 'draft': 12, 'draft_min_p': 0.35,
              'kv': 'rk4v4', 'gpu_clock_floor': 1590}, [512, 64512], 512),
            ({**common, 'id': 'fast-v08-d12-128k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'fast-v08-d12-256k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_iq2s_explore':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'gpu_clock_floor': 1590,
        }
        return [
            ({**common, 'id': 'iq2s-d6-p06-64k', 'draft': 6, 'draft_min_p': 0.6,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-d12-p035-64k', 'draft': 12, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-d15-p025-64k', 'draft': 15, 'draft_min_p': 0.25}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-d12-128k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'iq2s-d12-256k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_fast_v2':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        return [
            ({**common, 'id': 'fast-v2-d7-p05', 'draft': 7, 'draft_min_p': 0.5,
              'run_vision_smoke': vision}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-p035', 'draft': 7, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-p00', 'draft': 7, 'draft_min_p': 0.0}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-pos-hot', 'draft': 7, 'draft_min_p': 0.35,
              'tensor_split': '40,60', 'tensor_attention': 'positions',
              'expert_placement': 'hot'}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-peer-write', 'draft': 7, 'draft_min_p': 0.35,
              'tp_transport': 'peer-write'}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-host', 'draft': 7, 'draft_min_p': 0.35,
              'tp_transport': 'host'}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-rk4v4-env', 'draft': 7, 'draft_min_p': 0.35,
              'kv': 'rk4v4', 'ubatch': 2048, 'env': fast_env}, [512, 64512], 512),
            ({**common, 'id': 'fast-v2-d7-128k', 'draft': 7, 'draft_min_p': 0.35,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'fast-v2-d7-256k', 'draft': 7, 'draft_min_p': 0.35,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_quality_v2':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 1024,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        return [
            ({**common, 'id': 'qual-v2-d7-p05', 'draft': 7, 'draft_min_p': 0.5,
              'run_vision_smoke': vision}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-p03', 'draft': 7, 'draft_min_p': 0.3}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-p00', 'draft': 7, 'draft_min_p': 0.0}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-pos-hot', 'draft': 7, 'draft_min_p': 0.3,
              'tensor_split': '40,60', 'tensor_attention': 'positions',
              'expert_placement': 'hot', 'ubatch': 2048}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-peer-write', 'draft': 7, 'draft_min_p': 0.3,
              'tp_transport': 'peer-write'}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-rk8v4-env', 'draft': 7, 'draft_min_p': 0.3,
              'kv': 'rk8v4', 'ubatch': 2048, 'env': fast_env}, [512, 64512], 512),
            ({**common, 'id': 'qual-v2-d7-128k', 'draft': 7, 'draft_min_p': 0.3,
              'kv': 'rk8v4', 'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'qual-v2-d7-256k', 'draft': 7, 'draft_min_p': 0.3,
              'kv': 'rk4v4', 'ubatch': 512, 'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_sm75_iq2s_final':
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk4v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'sm75-iq2s-d7-p065-b512', 'draft_min_p': 0.65,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-iq2s-d7-p075-b512', 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'sm75-iq2s-d7-p065-b256', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-iq2s-d7-p065-b128', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '128'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-iq2s-d7-p065-128k', 'draft_min_p': 0.65,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'sm75-iq2s-d7-p065-128k-b256', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 131072}, [130048], 256),
            ({**common, 'id': 'sm75-iq2s-d7-p065-256k', 'draft_min_p': 0.65,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
            ({**common, 'id': 'sm75-iq2s-d7-p065-256k-b256', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144}, [261120], 256),
        ]
    if mode == 'phase4_sm75_quality_final':
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'draft_min_p': 0.65,
        }
        return [
            ({**common, 'id': 'sm75-qual-d7-p065-b512', 'prefix_reuse': True,
              'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-qual-d7-p065-b512-env', 'env': fast_env}, [512, 64512], 512),
            ({**common, 'id': 'sm75-qual-d7-p065-b256',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-qual-d7-p065-b128',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '128'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-qual-d7-p065-128k', 'kv': 'rk8v4',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '512'},
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'sm75-qual-d7-p065-128k-b256', 'kv': 'rk8v4',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 131072}, [130048], 256),
            ({**common, 'id': 'sm75-qual-d7-p065-256k', 'kv': 'rk4v4', 'ubatch': 512,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '512'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
            ({**common, 'id': 'sm75-qual-d7-p065-256k-b256', 'kv': 'rk4v4', 'ubatch': 512,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144}, [261120], 256),
        ]
    if mode == 'phase4_iq2s_highp':
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk4v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'env': fast_env,
        }
        return [
            ({**common, 'id': 'iq2s-hp-d6-p065', 'draft': 6, 'draft_min_p': 0.65,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d6-p075', 'draft': 6, 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d6-p085', 'draft': 6, 'draft_min_p': 0.85}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d7-p070', 'draft': 7, 'draft_min_p': 0.70}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d7-p080', 'draft': 7, 'draft_min_p': 0.80}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d7-p075-hot-4060', 'draft': 7, 'draft_min_p': 0.75,
              'tensor_split': '40,60', 'expert_placement': 'hot'}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-hp-d7-p075-128k', 'draft': 7, 'draft_min_p': 0.75,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'iq2s-hp-d7-p075-256k', 'draft': 7, 'draft_min_p': 0.75,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_quality_highp':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        return [
            ({**common, 'id': 'qual-hp-d6-p065', 'draft': 6, 'draft_min_p': 0.65}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d6-p075', 'draft': 6, 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d6-p085', 'draft': 6, 'draft_min_p': 0.85}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d7-p065', 'draft': 7, 'draft_min_p': 0.65}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d7-p075', 'draft': 7, 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d7-p085', 'draft': 7, 'draft_min_p': 0.85}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d7-p075-hot-4060', 'draft': 7, 'draft_min_p': 0.75,
              'tensor_split': '40,60', 'expert_placement': 'hot'}, [512, 64512], 512),
            ({**common, 'id': 'qual-hp-d7-p075-ub4096', 'draft': 7, 'draft_min_p': 0.75,
              'ubatch': 4096}, [512, 64512], 512),
        ]
    if mode == 'phase4_fast_highp':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        return [
            ({**common, 'id': 'fast-hp-d6-p065', 'draft': 6, 'draft_min_p': 0.65}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d6-p075', 'draft': 6, 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d6-p085', 'draft': 6, 'draft_min_p': 0.85}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d7-p065', 'draft': 7, 'draft_min_p': 0.65}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d7-p075', 'draft': 7, 'draft_min_p': 0.75}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d7-p085', 'draft': 7, 'draft_min_p': 0.85}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d7-p075-hot-4060', 'draft': 7, 'draft_min_p': 0.75,
              'tensor_split': '40,60', 'expert_placement': 'hot'}, [512, 64512], 512),
            ({**common, 'id': 'fast-hp-d7-p075-rk4v4', 'draft': 7, 'draft_min_p': 0.75,
              'kv': 'rk4v4', 'ubatch': 4096}, [512, 64512], 512),
        ]
    if mode == 'phase4_sm75_fork_v2':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'draft_min_p': 0.35,
        }
        return [
            ({**common, 'id': 'v2-iq2s-d7-k8-b512', 'prefix_reuse': True,
              'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'v2-iq2s-d7-k6-b512',
              'env': {'NINFER_MOE_TOP_K': '6'},
              'run_retrieval': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'v2-iq2s-d7-k6-b256',
              'env': {'NINFER_MOE_TOP_K': '6', 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'v2-iq2s-d7-k4-b256',
              'env': {'NINFER_MOE_TOP_K': '4', 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'v2-iq2s-d7-k6-b256-128k',
              'env': {'NINFER_MOE_TOP_K': '6', 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'v2-iq2s-d7-k6-b256-256k',
              'env': {'NINFER_MOE_TOP_K': '6', 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_iq2s_v2':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16',
        }
        fast_env = {
            'NINFER_GDN_TWO_STAGE': '1',
            'NINFER_PROMPT_FAST': '1',
            'NINFER_PROMPT_PV_F16': '1',
            'NINFER_SMALLT_PV_F16': '1',
        }
        return [
            ({**common, 'id': 'iq2s-v2-d7-p05', 'draft': 7, 'draft_min_p': 0.5,
              'run_vision_smoke': vision}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-v2-d7-p035', 'draft': 7, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-v2-d7-p00', 'draft': 7, 'draft_min_p': 0.0}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-v2-d7-pos-hot', 'draft': 7, 'draft_min_p': 0.35,
              'tensor_split': '40,60', 'tensor_attention': 'positions',
              'expert_placement': 'hot'}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-v2-d7-rk4v4-env', 'draft': 7, 'draft_min_p': 0.35,
              'kv': 'rk4v4', 'ubatch': 2048, 'env': fast_env}, [512, 64512], 512),
            ({**common, 'id': 'iq2s-v2-d7-128k', 'draft': 7, 'draft_min_p': 0.35,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'iq2s-v2-d7-256k', 'draft': 7, 'draft_min_p': 0.35,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase4_sm75_fork':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'gpu_clock_floor': 1590,
        }
        return [
            ({**common, 'id': 'sm75-fork-d6-p06-64k', 'draft': 6, 'draft_min_p': 0.6,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-fork-d12-p035-64k', 'draft': 12, 'draft_min_p': 0.35}, [512, 64512], 512),
            ({**common, 'id': 'sm75-fork-d15-p025-64k', 'draft': 15, 'draft_min_p': 0.25}, [512, 64512], 512),
            ({**common, 'id': 'sm75-fork-d12-top256-64k', 'draft': 12, 'draft_min_p': 0.35,
              'env': {'NINFER_QSA_TOP_BLOCKS': '256'}, 'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-fork-d12-top128-64k', 'draft': 12, 'draft_min_p': 0.35,
              'env': {'NINFER_QSA_TOP_BLOCKS': '128'}, 'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'sm75-fork-d12-128k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'sm75-fork-d12-256k', 'draft': 12, 'draft_min_p': 0.35,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
            ({**common, 'id': 'sm75-fork-d12-256k-top256', 'draft': 12, 'draft_min_p': 0.35,
              'env': {'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144}, [261120], 256),
        ]
    raise ValueError(f'Unknown Phase 4 mode: {mode}')


def run_suite_job(root, job, protocol, models, scratch, output):
    engine = job['engine']
    spec = models[job['model']]
    if spec['engine'] != engine:
        raise ValueError(f"Model {job['model']} expects engine {spec['engine']}, not {engine}")
    vision = job.get('vision', True)
    started = float(os.environ.get('KINF_EXPERIMENT_STARTED', time.time()))
    deadline = started + protocol.get('max_job_seconds', 36000)

    patch_file = config_path(job['ninfer_patch'], root) if job.get('ninfer_patch') else None
    binary = build_engine(
        engine, protocol, scratch, output,
        export=bool(job.get('export_runtime', False)),
        patch_file=patch_file,
        source_revision=job.get('ninfer_source_revision'),
    )
    bundle = download_model_bundle(spec, scratch, output)

    if job.get('attach_dflash2') and spec.get('dflash2_source'):
        attached = attach_dflash2_q8_0(
            bundle['model'], spec['dflash2_source'],
            protocol['runtime_pins']['ninfer'], scratch, output,
        )
        bundle = {**bundle, 'model': attached}

    tasks = prepare_quality_tasks(protocol, scratch, output) if job.get('quality', False) else None
    mode = job['mode']
    if mode.startswith('phase4_'):
        arms = _phase4_profiles(mode, vision=vision)
        summary_name = 'phase4-summary.json'
    elif mode.startswith('phase3_'):
        arms = _phase3_profiles(mode, vision=vision)
        summary_name = 'phase3-summary.json'
    else:
        arms = _phase2_profiles(mode, vision=vision)
        summary_name = 'phase2-summary.json'

    results = []
    for profile, prompt_lengths, output_length in arms:
        if time.time() > deadline - 1800:
            event('deadline_guard_skip', arm=profile['id'])
            break
        rec = _run_arm(
            engine, binary, bundle, profile, protocol, output / profile['id'],
            prompt_lengths=prompt_lengths, output_length=output_length, greedy=True,
            quality_tasks=tasks if profile.get('run_quality') else None,
            scratch=scratch, deadline=deadline,
        )
        results.append(rec)
        write_json(output / summary_name, {
            'job': job['slug'], 'mode': mode, 'engine': engine, 'model': job['model'],
            'arms': [_arm_summary(r, protocol) for r in results],
        })

    # Phase 3 dedicated Nsight Systems SM75 decode profiling on the fastest passing 64K arm.
    if mode.startswith('phase3_') and time.time() < deadline - 1800:
        passing_64k = [
            r for r in results
            if r['status'] == 'ok'
            and r['profile'].get('context_tokens', 65536) == 65536
            and (r.get('speed') or {}).get('near_full_median_tps')
        ]
        if passing_64k:
            winner = max(passing_64k, key=lambda r: r['speed']['near_full_median_tps'])['profile']
            nsys_profile = {
                k: v for k, v in winner.items()
                if not k.startswith('run_') and k != 'prefix_reuse'
            }
            nsys_profile.update({
                'id': f"{winner['id']}-nsys",
                'trace': True,
                'trace_window': 'decode',
                'trace_seconds': 3,
                'trace_graph': 'node',
                'trace_labels': ['512-code-0', '64512-code-0'],
            })
            rec = _run_arm(
                engine, binary, bundle, nsys_profile, protocol, output / nsys_profile['id'],
                prompt_lengths=[512, 64512], output_length=512, greedy=True,
                scratch=scratch, deadline=deadline,
            )
            results.append(rec)
            write_json(output / summary_name, {
                'job': job['slug'], 'mode': mode, 'engine': engine, 'model': job['model'],
                'arms': [_arm_summary(r, protocol) for r in results],
            })

    event('suite_complete', job=job['slug'], mode=mode, count=len(results))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--job', required=True)
    parser.add_argument('--scratch', type=Path, default=Path('/tmp/kinfer-scratch'))
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/kinfer-results'))
    args = parser.parse_args()

    protocol = read_json(config_path('protocol.json', args.root))
    models = read_json(config_path('models.json', args.root))
    job = read_json(config_path('jobs.json', args.root))[args.job]
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    environment(args.output, require_dual_t4=True)

    mode = job.get('mode', '')
    if mode.startswith(('phase2_', 'phase3_', 'phase4_')):
        run_suite_job(args.root, job, protocol, models, args.scratch, args.output)
    else:
        raise ValueError(f'Unsupported job mode: {mode}')


if __name__ == '__main__':
    main()
