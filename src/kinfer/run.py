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
from .measure import (
    copy_lookup_bench, retrieval_suite, speed_suite, thinking_math_bench,
    validated_speed_suite, vision_smoke,
)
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
            if profile.get('validated_speed'):
                record['validated_speed'] = validated_speed_suite(
                    server, protocol, arm_dir,
                    long_context_tokens=profile.get('long_context_tokens', 64000),
                    regimes=tuple(profile.get('regimes', ('sampled', 'greedy'))),
                )
            elif not profile.get('skip_speed'):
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
    spd = record.get('validated_speed') or record.get('speed') or {}
    event('arm_complete', engine=engine, arm=profile['id'], status=record['status'],
          near_full_tps=spd.get('near_full_median_tps'))
    return record


def _arm_summary(rec, protocol):
    p = rec['profile']
    speed = rec.get('validated_speed') or rec.get('speed') or {}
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
        'validated_speed': rec.get('validated_speed'),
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


def _phase5_profiles(mode, vision=True):
    """Phase 5 quantization shootout arms with SM75 optimizations, 64K/128K/256K speed, Vision, and 80-task quality."""
    fast_env = {
        'NINFER_GDN_TWO_STAGE': '1',
        'NINFER_PROMPT_FAST': '1',
        'NINFER_PROMPT_PV_F16': '1',
        'NINFER_SMALLT_PV_F16': '1',
    }
    if mode == 'phase5_quasar_iq2s':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk4v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'quasar-iq2s-d7-p075-b512', 'draft_min_p': 0.75,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'quasar-iq2s-d7-p065-b256', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'quasar-iq2s-mtp-d3-p05', 'spec_type': 'mtp', 'draft': 3,
              'draft_min_p': 0.5}, [512, 64512], 512),
            ({**common, 'id': 'quasar-iq2s-d7-p075-128k', 'draft_min_p': 0.75,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'quasar-iq2s-d7-p075-256k-b256', 'draft_min_p': 0.75,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase5_gsq_q4ks':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'draft_min_p': 0.65, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'gsq-q4ks-d7-p065-b512',
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q4ks-d7-p065-b256',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q4ks-mtp-d3-p05', 'spec_type': 'mtp', 'draft': 3,
              'draft_min_p': 0.5}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q4ks-d7-p065-128k-b256', 'kv': 'rk8v4',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'gsq-q4ks-d7-p065-256k-b256', 'kv': 'rk4v4', 'ubatch': 512,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase5_gsq_q3k':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'draft_min_p': 0.65, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'gsq-q3k-d7-p065-b512',
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q3k-d7-p075-b256', 'kv': 'rk4v4', 'draft_min_p': 0.75,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q3k-mtp-d3-p05', 'spec_type': 'mtp', 'draft': 3,
              'draft_min_p': 0.5}, [512, 64512], 512),
            ({**common, 'id': 'gsq-q3k-d7-p065-128k-b256', 'kv': 'rk8v4',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'gsq-q3k-d7-p065-256k-b256', 'kv': 'rk4v4',
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase5_macaq_3bit':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk4v4', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'macaq-3bit-d7-p075-b512', 'draft_min_p': 0.75,
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'macaq-3bit-d7-p065-b256', 'draft_min_p': 0.65,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'run_retrieval': True}, [512, 64512], 512),
            ({**common, 'id': 'macaq-3bit-mtp-d2-p05', 'spec_type': 'mtp', 'draft': 2,
              'draft_min_p': 0.5}, [512, 64512], 512),
            ({**common, 'id': 'macaq-3bit-d7-p075-128k', 'draft_min_p': 0.75,
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'macaq-3bit-d7-p075-256k-b256', 'draft_min_p': 0.75,
              'env': {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'},
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    if mode == 'phase5_nvfp4_hc8':
        common = {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': 'int8', 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'draft_min_p': 0.65, 'env': fast_env,
        }
        return [
            ({**common, 'id': 'nvfp4-hc8-d7-p065-b512',
              'prefix_reuse': True, 'run_vision_smoke': vision, 'run_retrieval': True,
              'run_chat_conversation': True, 'run_quality': True}, [512, 64512], 512),
            ({**common, 'id': 'nvfp4-hc8-mtp-d3-p05', 'spec_type': 'mtp', 'draft': 3,
              'draft_min_p': 0.5}, [512, 64512], 512),
            ({**common, 'id': 'nvfp4-hc8-d7-p065-128k', 'kv': 'rk8v4',
              'context_tokens': 131072, 'run_vision_smoke': vision}, [130048], 256),
            ({**common, 'id': 'nvfp4-hc8-d7-p065-256k', 'kv': 'rk4v4', 'ubatch': 512,
              'context_tokens': 262144, 'run_vision_smoke': vision}, [261120], 256),
        ]
    raise ValueError(f'Unknown Phase 5 mode: {mode}')


def _phase6_profiles(mode, vision=True, t4_profile=None):
    """Phase 6 controlled non-repeating chat benchmarks (sampled + greedy) and RadixArk vs OceanZ DFlash2 A/B."""
    fast_env = {
        'NINFER_GDN_TWO_STAGE': '1',
        'NINFER_PROMPT_FAST': '1',
        'NINFER_PROMPT_PV_F16': '1',
        'NINFER_SMALLT_PV_F16': '1',
    }
    if t4_profile and Path(t4_profile).is_file():
        fast_env['NINFER_DEVICE_PROFILES'] = str(t4_profile)

    def _base(kv):
        return {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': kv, 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': fast_env,
            'validated_speed': True, 'long_context_tokens': 64000,
            'regimes': ['sampled', 'greedy'],
        }

    if mode == 'phase6_fast_iq2s':
        common = _base('rk4v4')
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        return [
            ({**common, 'id': 'iq2s-d7-p055-b256', 'draft_min_p': 0.55, 'env': env256}, None, None),
            ({**common, 'id': 'iq2s-d7-p065-b256', 'draft_min_p': 0.65, 'env': env256,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'iq2s-d7-p075-b256', 'draft_min_p': 0.75, 'env': env256}, None, None),
            ({**common, 'id': 'iq2s-d7-p065-b512', 'draft_min_p': 0.65}, None, None),
            ({**common, 'id': 'iq2s-d7-p075-b512', 'draft_min_p': 0.75}, None, None),
        ]
    if mode in ('phase6_qual_q4km_radix', 'phase6_qual_q4km_oceanz'):
        tag = 'q4km-radix' if mode.endswith('radix') else 'q4km-oceanz'
        common = _base('int8')
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        return [
            ({**common, 'id': f'{tag}-d7-p055-b512', 'draft_min_p': 0.55}, None, None),
            ({**common, 'id': f'{tag}-d7-p065-b512', 'draft_min_p': 0.65,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': f'{tag}-d7-p075-b512', 'draft_min_p': 0.75}, None, None),
            ({**common, 'id': f'{tag}-d7-p065-b256', 'draft_min_p': 0.65, 'env': env256,
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase6_gsq_q4ks':
        common = _base('int8')
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        return [
            ({**common, 'id': 'q4ks-oceanz-d7-p055-b512', 'draft_min_p': 0.55}, None, None),
            ({**common, 'id': 'q4ks-oceanz-d7-p065-b512', 'draft_min_p': 0.65,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'q4ks-oceanz-d7-p075-b512', 'draft_min_p': 0.75}, None, None),
            ({**common, 'id': 'q4ks-oceanz-d7-p065-b256', 'draft_min_p': 0.65, 'env': env256,
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase6_nvfp4_hc8':
        common = _base('int8')
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        return [
            ({**common, 'id': 'nvfp4-oceanz-d7-p055-b512', 'draft_min_p': 0.55}, None, None),
            ({**common, 'id': 'nvfp4-oceanz-d7-p065-b512', 'draft_min_p': 0.65,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'nvfp4-oceanz-d7-p075-b512', 'draft_min_p': 0.75}, None, None),
            ({**common, 'id': 'nvfp4-oceanz-d7-p065-b256', 'draft_min_p': 0.65, 'env': env256,
              'run_retrieval': True}, None, None),
        ]
    raise ValueError(f'Unknown Phase 6 mode: {mode}')


def _phase7_profiles(mode, vision=True, t4_profile=None):
    """Phase 7: upstream 2026-12-19.6 + SM75 Fork v2 (dynamic MoE pruning, FP16 QSA, GDN FP16, INT8 QSA, W4A8 NVFP4)."""
    fast_env = {
        'NINFER_GDN_TWO_STAGE': '1',
        'NINFER_PROMPT_FAST': '1',
        'NINFER_PROMPT_PV_F16': '1',
        'NINFER_SMALLT_PV_F16': '1',
    }
    if t4_profile and Path(t4_profile).is_file():
        fast_env['NINFER_DEVICE_PROFILES'] = str(t4_profile)

    def _base(kv, env=None):
        return {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': kv, 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': dict(env if env is not None else fast_env),
            'validated_speed': True, 'long_context_tokens': 64000,
            'regimes': ['sampled', 'greedy'],
        }

    q4_turbo = ['--gdn-state-fp16', '--qsa-indexer-dtype', 'int8']
    k6_alpha = ['--experts-per-token', '6', '--expert-token-alpha']

    if mode == 'phase7_sm75_v2_build':
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        common = _base('rk4v4', env=env256)
        return [
            ({**common, 'id': 'sm75v2-iq2s-d7-p065-b256', 'draft_min_p': 0.65,
              'extra_args': q4_turbo, 'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-d7-prune90', 'draft_min_p': 0.65,
              'extra_args': q4_turbo,
              'env': {**env256, 'NINFER_MOE_PRUNE_MASS': '0.90', 'NINFER_MOE_PRUNE_MIN_K': '4'},
              'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-d7-prune85', 'draft_min_p': 0.65,
              'extra_args': q4_turbo,
              'env': {**env256, 'NINFER_MOE_PRUNE_MASS': '0.85', 'NINFER_MOE_PRUNE_MIN_K': '4'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-d7-k6-alpha', 'draft_min_p': 0.65,
              'extra_args': q4_turbo + k6_alpha, 'run_retrieval': True}, None, None),
        ]
    if mode == 'phase7_up_iq2s':
        common = _base('rk4v4', env={})
        return [
            ({**common, 'id': 'up196-iq2s-d7-p065', 'draft_min_p': 0.65,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-iq2s-d7-turbo', 'draft_min_p': 0.65,
              'extra_args': q4_turbo, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-iq2s-d7-turbo-gumbel', 'draft_min_p': 0.65,
              'extra_args': q4_turbo + ['--gumbel-sampling']}, None, None),
            ({**common, 'id': 'up196-iq2s-d7-turbo-k6', 'draft_min_p': 0.65,
              'extra_args': q4_turbo + k6_alpha, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-iq2s-d7-turbo-nsys', 'draft_min_p': 0.65,
              'extra_args': q4_turbo, 'regimes': ['greedy'],
              'trace': True, 'trace_window': 'decode', 'trace_seconds': 3, 'trace_graph': 'node',
              'trace_labels': ['greedy-code_impl', 'greedy-long_code_review']}, None, None),
        ]
    if mode == 'phase7_up_q4km':
        common = _base('int8', env={})
        return [
            ({**common, 'id': 'up196-q4km-d7-p055', 'draft_min_p': 0.55,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-q4km-d7-turbo', 'draft_min_p': 0.55,
              'extra_args': q4_turbo, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-q4km-d7-turbo-adapt', 'draft_min_p': 0.55,
              'extra_args': q4_turbo + ['--adaptive-mtp', '--gumbel-sampling']}, None, None),
            ({**common, 'id': 'up196-q4km-d7-turbo-k6', 'draft_min_p': 0.55,
              'extra_args': q4_turbo + k6_alpha, 'run_retrieval': True}, None, None),
        ]
    if mode == 'phase7_up_nvfp4':
        common = _base('int8', env={})
        w4a8_turbo = ['--nvfp4-w4a8-int'] + q4_turbo
        return [
            ({**common, 'id': 'up196-nvfp4-d7-p055', 'draft_min_p': 0.55,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-nvfp4-d7-w4a8', 'draft_min_p': 0.55,
              'extra_args': ['--nvfp4-w4a8-int']}, None, None),
            ({**common, 'id': 'up196-nvfp4-d7-w4a8-turbo', 'draft_min_p': 0.55,
              'extra_args': w4a8_turbo, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-nvfp4-d7-w4a8-k6', 'draft_min_p': 0.55,
              'extra_args': w4a8_turbo + k6_alpha}, None, None),
        ]
    if mode == 'phase7_sm75v2_final_iq2s':
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        common = _base('rk4v4', env=env256)
        qsa_i8 = ['--qsa-indexer-dtype', 'int8']
        return [
            ({**common, 'id': 'sm75v2-iq2s-clean-k8', 'draft_min_p': 0.65,
              'extra_args': qsa_i8, 'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-clean-k6', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-clean-k6-p055', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + k6_alpha, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-iq2s-clean-prune90-nsys', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_MOE_PRUNE_MASS': '0.90', 'NINFER_MOE_PRUNE_MIN_K': '4'},
              'trace': True, 'trace_window': 'decode', 'trace_seconds': 3, 'trace_graph': 'node',
              'trace_labels': ['greedy-code_impl', 'greedy-long_code_review']}, None, None),
        ]
    if mode == 'phase7_sm75v2_final_q4km':
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        common = _base('int8', env=env256)
        qsa_i8 = ['--qsa-indexer-dtype', 'int8']
        return [
            ({**common, 'id': 'sm75v2-q4km-clean-k8', 'draft_min_p': 0.55,
              'extra_args': qsa_i8, 'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-q4km-clean-k6', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + k6_alpha, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'sm75v2-q4km-clean-prune90', 'draft_min_p': 0.55,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_MOE_PRUNE_MASS': '0.90', 'NINFER_MOE_PRUNE_MIN_K': '4'},
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase7_k6_iq2s_qual':
        common = _base('rk4v4', env={})
        return [
            ({**common, 'id': 'up196-iq2s-qsa-int8-only', 'draft_min_p': 0.65,
              'extra_args': ['--qsa-indexer-dtype', 'int8'], 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-iq2s-k6-clean', 'draft_min_p': 0.65,
              'extra_args': k6_alpha, 'run_vision_smoke': vision,
              'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'up196-iq2s-k5-clean', 'draft_min_p': 0.65,
              'extra_args': ['--experts-per-token', '5', '--expert-token-alpha'],
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase7_k6_q4km_qual':
        common = _base('int8', env={})
        return [
            ({**common, 'id': 'up196-q4km-qsa-int8-only', 'draft_min_p': 0.55,
              'extra_args': ['--qsa-indexer-dtype', 'int8'], 'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-q4km-k6-clean', 'draft_min_p': 0.55,
              'extra_args': k6_alpha, 'run_vision_smoke': vision,
              'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'up196-q4km-k5-clean', 'draft_min_p': 0.55,
              'extra_args': ['--experts-per-token', '5', '--expert-token-alpha'],
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase7_v016_q4km_k6':
        env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256'}
        common = _base('int8', env=env256)
        return [
            ({**common, 'id': 'v016-q4km-d7-p055-b256', 'draft_min_p': 0.55,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v016-q4km-d7-p055-lookup8', 'draft_min_p': 0.55,
              'lookup_ngram': 8, 'lookup_draft_tokens': 7}, None, None),
            ({**common, 'id': 'v016-q4km-k6-d7-p055-b256', 'draft_min_p': 0.55,
              'env': {**env256, 'NINFER_MOE_TOP_K': '6'},
              'run_retrieval': True, 'run_quality': True}, None, None),
        ]
    raise ValueError(f'Unknown Phase 7 mode: {mode}')


def _phase8_profiles(mode, vision=True, t4_profile=None):
    """Phase 8: SM75 Fork v3 bold speed sweep (DP4A HC, Turing IMMA MMQ, Bayesian cum-p, K=5/6/prune80, prefix reuse)."""
    fast_env = {
        'NINFER_GDN_TWO_STAGE': '1',
        'NINFER_PROMPT_FAST': '1',
        'NINFER_PROMPT_PV_F16': '1',
        'NINFER_SMALLT_PV_F16': '1',
    }
    if t4_profile and Path(t4_profile).is_file():
        fast_env['NINFER_DEVICE_PROFILES'] = str(t4_profile)

    def _base(kv, env=None):
        return {
            'split': 'tensor', 'tensor_split': '44,56', 'kv': kv, 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': 'bf16', 'draft': 7, 'env': dict(env if env is not None else fast_env),
            'validated_speed': True, 'long_context_tokens': 64000,
            'regimes': ['sampled', 'greedy'],
        }

    qsa_i8 = ['--qsa-indexer-dtype', 'int8']
    k6_alpha = ['--experts-per-token', '6', '--expert-token-alpha']
    k5_alpha = ['--experts-per-token', '5', '--expert-token-alpha']
    env256 = {**fast_env, 'NINFER_QSA_TOP_BLOCKS': '256', 'NINFER_HC_DP4A': '1'}

    if mode == 'phase8_sm75v3_iq2s':
        common = _base('rk4v4', env=env256)
        return [
            ({**common, 'id': 'v3-iq2s-hc-dp4a', 'draft_min_p': 0.65,
              'extra_args': qsa_i8, 'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-mmq7', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-mmq7-cump35', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-full-k6-nsys', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35'},
              'run_retrieval': True, 'run_quality': True,
              'trace': True, 'trace_window': 'decode', 'trace_seconds': 3, 'trace_graph': 'node',
              'trace_labels': ['greedy-code_impl', 'greedy-long_code_review']}, None, None),
        ]
    if mode == 'phase8_sm75v3_q4km':
        common = _base('int8', env=env256)
        return [
            ({**common, 'id': 'v3-q4km-hc-dp4a', 'draft_min_p': 0.55,
              'extra_args': qsa_i8, 'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-mmq7', 'draft_min_p': 0.55,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-mmq7-cump35', 'draft_min_p': 0.55,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-full-k6', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + k6_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35'},
              'run_retrieval': True, 'run_quality': True}, None, None),
        ]
    if mode == 'phase8_sm75v3_mmq_sweep':
        common = _base('rk4v4', env=env256)
        return [
            ({**common, 'id': 'v3-iq2s-mmq5', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '5'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-mmq7-rows8k', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_SM75_MMQ_MIN_ROWS': '8192'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-mmq7-lmhead-draft', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + ['--lm-head-draft'],
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7'}}, None, None),
            ({**common, 'id': 'v3-iq2s-mmq7-split5050', 'draft_min_p': 0.65,
              'tensor_split': '50,50', 'extra_args': qsa_i8 + k6_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7'},
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase8_prefix_and_split':
        common = _base('rk4v4', env={})
        return [
            ({**common, 'id': 'up196-iq2s-prefix-reuse', 'draft_min_p': 0.65,
              'prefix_reuse': True, 'extra_args': qsa_i8,
              'run_vision_smoke': vision, 'run_chat_conversation': True}, None, None),
            ({**common, 'id': 'up196-iq2s-lmhead-draft', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + ['--lm-head-draft']}, None, None),
            ({**common, 'id': 'up196-iq2s-split4852-k6', 'draft_min_p': 0.65,
              'tensor_split': '48,52', 'extra_args': qsa_i8 + k6_alpha,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'up196-iq2s-split5050-k6', 'draft_min_p': 0.65,
              'tensor_split': '50,50', 'extra_args': qsa_i8 + k6_alpha,
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase8_sm75v3_extreme':
        common = _base('rk4v4', env=env256)
        return [
            ({**common, 'id': 'v3-iq2s-cump25-k6', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.25'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-cump45-k6', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.45'},
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-k5-full', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k5_alpha,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35'},
              'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'v3-iq2s-prune80-full', 'draft_min_p': 0.65,
              'extra_args': qsa_i8,
              'env': {**env256, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_DRAFT_CUM_P': '0.35',
                      'NINFER_MOE_PRUNE_MASS': '0.80', 'NINFER_MOE_PRUNE_MIN_K': '4'},
              'run_retrieval': True, 'run_quality': True}, None, None),
        ]
    raise ValueError(f'Unknown Phase 8 mode: {mode}')


def _phase9_profiles(mode, vision=True, cal_profile_path=None):
    """Phase 9: SM75 Fork v4 (bit-exact 4-row 0-conflict DP4A HC up_mix, selective MMQ
    max-rows=16384, 3x-BF16 TP decode words) + calibrated 2026-12-19.6 T4 profile + INT8 TP prompt partials."""
    fast_env = {
        'NINFER_GDN_TWO_STAGE': '1',
        'NINFER_PROMPT_FAST': '1',
        'NINFER_PROMPT_PV_F16': '1',
        'NINFER_SMALLT_PV_F16': '1',
        'NINFER_QSA_TOP_BLOCKS': '256',
        'NINFER_HC_DP4A': '1',
    }
    use_cal_args = ['--device-profile', 'auto']
    if cal_profile_path is not None:
        use_cal_args += ['--device-profile-path', str(cal_profile_path)]
    cal_args = list(use_cal_args) if (cal_profile_path is not None and Path(cal_profile_path).is_file()) else (
        ['--device-profile', 'calibrate'] + (['--device-profile-path', str(cal_profile_path)] if cal_profile_path is not None else [])
    )

    def _base(kv, tensor_split='50,50', tp_prompt='int8', env=None):
        return {
            'split': 'tensor', 'tensor_split': tensor_split, 'kv': kv, 'ubatch': 2048,
            'vision': vision, 'vision_residency': 'overlay', 'spec_type': 'dflash2',
            'tp_prompt_partials': tp_prompt, 'draft': 7,
            'env': dict(env if env is not None else fast_env),
            'validated_speed': True, 'long_context_tokens': 64000,
            'regimes': ['sampled', 'greedy'],
        }

    qsa_i8 = ['--qsa-indexer-dtype', 'int8']
    k6_alpha = ['--experts-per-token', '6', '--expert-token-alpha']
    sel_mmq7 = {**fast_env, 'NINFER_SM75_MMQ_MIN_T': '7', 'NINFER_SM75_MMQ_MAX_ROWS': '16384'}
    sel_mmq5 = {**fast_env, 'NINFER_SM75_MMQ_MIN_T': '5', 'NINFER_SM75_MMQ_MAX_ROWS': '16384'}

    if mode == 'phase9_v3_fastcal_iq2s':
        # Zero-compile calibration + INT8 TP prompt partials + MMQ=0 (no lm_head regression) on SM75 v3.
        common = _base('rk4v4', tensor_split='50,50', tp_prompt='int8')
        return [
            ({**common, 'id': 'v3-iq2s-cal-nommq-k6-i8tp', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha + cal_args,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-cal-nommq-k6-bf16tp', 'draft_min_p': 0.65,
              'tp_prompt_partials': 'bf16',
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-cal-nommq-k8-i8tp', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-iq2s-cal-nommq-k6-p055', 'draft_min_p': 0.55,
              'prefix_reuse': True,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_chat_conversation': True}, None, None),
        ]
    if mode == 'phase9_v3_fastcal_q4km':
        # Zero-compile calibration + INT8 TP prompt partials + MMQ=0 + rk4v4 KV check on UD-Q4_K_M.
        common = _base('int8', tensor_split='48,52', tp_prompt='int8')
        return [
            ({**common, 'id': 'v3-q4km-cal-nommq-k6-4852', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + k6_alpha + cal_args,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-cal-nommq-k6-5050', 'draft_min_p': 0.55,
              'tensor_split': '50,50',
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-cal-nommq-k8-4852', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v3-q4km-cal-nommq-k6-rk4v4', 'draft_min_p': 0.55,
              'kv': 'rk4v4', 'prefix_reuse': True,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_chat_conversation': True}, None, None),
        ]
    if mode == 'phase9_sm75v4_iq2s':
        common = _base('rk4v4', tensor_split='50,50', tp_prompt='int8')
        return [
            ({**common, 'id': 'v4-iq2s-cal-selmmq-k8', 'draft_min_p': 0.65,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + cal_args,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-iq2s-nommq-k6', 'draft_min_p': 0.65,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-iq2s-selmmq-k6-nsys', 'draft_min_p': 0.65,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_quality': True,
              'trace': True, 'trace_window': 'decode', 'trace_seconds': 3, 'trace_graph': 'node',
              'trace_labels': ['greedy-code_impl', 'greedy-long_code_review']}, None, None),
            ({**common, 'id': 'v4-iq2s-selmmq-k6-p055-prefix', 'draft_min_p': 0.55,
              'env': sel_mmq7, 'prefix_reuse': True,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_chat_conversation': True}, None, None),
        ]
    if mode == 'phase9_sm75v4_q4km':
        common = _base('int8', tensor_split='48,52', tp_prompt='int8')
        return [
            ({**common, 'id': 'v4-q4km-cal-selmmq-k8', 'draft_min_p': 0.55,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + cal_args,
              'run_vision_smoke': vision, 'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-q4km-nommq-k6', 'draft_min_p': 0.55,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-q4km-selmmq-k6', 'draft_min_p': 0.55,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'v4-q4km-selmmq-k6-rk4v4', 'draft_min_p': 0.55,
              'kv': 'rk4v4', 'env': sel_mmq7, 'prefix_reuse': True,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True, 'run_chat_conversation': True}, None, None),
        ]
    if mode == 'phase9_sm75v4_q4km_rk4v4':
        common = _base('rk4v4', tensor_split='48,52', tp_prompt='int8')
        return [
            ({**common, 'id': 'v4-q4km-rk4v4-selmmq-k6-qual', 'draft_min_p': 0.55,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + k6_alpha + cal_args,
              'run_vision_smoke': vision, 'run_retrieval': True, 'run_quality': True}, None, None),
            ({**common, 'id': 'v4-q4km-rk4v4-selmmq5-k6', 'draft_min_p': 0.55,
              'env': sel_mmq5,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-q4km-rk4v4-selmmq-k6-4654', 'draft_min_p': 0.55,
              'tensor_split': '46,54', 'env': sel_mmq7,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-q4km-rk4v4-selmmq-k8', 'draft_min_p': 0.55,
              'env': sel_mmq7,
              'extra_args': qsa_i8 + use_cal_args,
              'run_retrieval': True}, None, None),
        ]
    if mode == 'phase9_sm75v4_sweep':
        common = _base('rk4v4', tensor_split='50,50', tp_prompt='int8')
        return [
            ({**common, 'id': 'v4-iq2s-selmmq5-k6', 'draft_min_p': 0.65,
              'env': sel_mmq5,
              'extra_args': qsa_i8 + k6_alpha + cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-iq2s-selmmq7-cump25-k6', 'draft_min_p': 0.65,
              'env': {**sel_mmq7, 'NINFER_DRAFT_CUM_P': '0.25'},
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-iq2s-selmmq7-qsa192-k6', 'draft_min_p': 0.65,
              'env': {**sel_mmq7, 'NINFER_QSA_TOP_BLOCKS': '192'},
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
            ({**common, 'id': 'v4-iq2s-selmmq7-split5248-k6', 'draft_min_p': 0.65,
              'tensor_split': '52,48', 'env': sel_mmq7,
              'extra_args': qsa_i8 + k6_alpha + use_cal_args,
              'run_retrieval': True}, None, None),
        ]
    raise ValueError(f'Unknown Phase 9 mode: {mode}')


def run_suite_job(root, job, protocol, models, scratch, output):
    engine = job['engine']
    spec = models[job['model']]
    if spec['engine'] != engine:
        raise ValueError(f"Model {job['model']} expects engine {spec['engine']}, not {engine}")
    vision = job.get('vision', True)
    started = float(os.environ.get('KINF_EXPERIMENT_STARTED', time.time()))
    deadline = started + protocol.get('max_job_seconds', 36000)

    patch_file = config_path(job['ninfer_patch'], root) if job.get('ninfer_patch') else None
    if job.get('prebuilt_override'):
        from .engines.ninfer import _try_prebuilt_archive
        ov = job['prebuilt_override']
        binary = _try_prebuilt_archive(
            ov,
            {'repo': 'iamwavecut/ninfer-all', 'revision': ov.get('revision', ov['tag'])},
            f"upstream_{ov['tag']}_override",
            f"runtime-ninfer-{ov['tag']}",
            scratch,
            output,
        )
        if binary is None:
            raise RuntimeError(f"Failed to download prebuilt override {ov['tag']}")
    else:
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
    if mode.startswith('phase9_'):
        bundled_cal = config_path('t4-device-profile.json', root)
        cal_prof = bundled_cal if bundled_cal.is_file() else (Path(output) / 't4-device-profile.json')
        arms = _phase9_profiles(mode, vision=vision, cal_profile_path=cal_prof)
        summary_name = 'phase9-summary.json'
    elif mode.startswith('phase8_'):
        t4_prof = config_path('t4-device-profile.json', root)
        arms = _phase8_profiles(mode, vision=vision, t4_profile=t4_prof if t4_prof.is_file() else None)
        summary_name = 'phase8-summary.json'
    elif mode.startswith('phase7_'):
        t4_prof = config_path('t4-device-profile.json', root)
        arms = _phase7_profiles(mode, vision=vision, t4_profile=t4_prof if t4_prof.is_file() else None)
        summary_name = 'phase7-summary.json'
    elif mode.startswith('phase6_'):
        t4_prof = config_path('t4-device-profile.json', root)
        arms = _phase6_profiles(mode, vision=vision, t4_profile=t4_prof if t4_prof.is_file() else None)
        summary_name = 'phase6-summary.json'
    elif mode.startswith('phase5_'):
        arms = _phase5_profiles(mode, vision=vision)
        summary_name = 'phase5-summary.json'
    elif mode.startswith('phase4_'):
        arms = _phase4_profiles(mode, vision=vision)
        summary_name = 'phase4-summary.json'
    elif mode.startswith('phase3_'):
        arms = _phase3_profiles(mode, vision=vision)
        summary_name = 'phase3-summary.json'
    else:
        arms = _phase2_profiles(mode, vision=vision)
        summary_name = 'phase2-summary.json'

    results = []
    runtime_fallback = None
    for idx, (profile, prompt_lengths, output_length) in enumerate(arms):
        if time.time() > deadline - 1800:
            event('deadline_guard_skip', arm=profile['id'])
            break
        rec = _run_arm(
            engine, binary, bundle, profile, protocol, output / profile['id'],
            prompt_lengths=prompt_lengths, output_length=output_length, greedy=True,
            quality_tasks=tasks if profile.get('run_quality') else None,
            scratch=scratch, deadline=deadline,
        )
        if idx == 0 and mode.startswith('phase5_') and rec['status'] == 'failed' and runtime_fallback is None:
            from .engines.ninfer import _try_prebuilt_archive
            event('sm75_fork_fallback_start', arm=profile['id'], error=(rec.get('error') or '')[:400])
            upstream_prebuilt = {
                'tag': '2026-12-18.2',
                'url': 'https://github.com/iamwavecut/ninfer-all/releases/download/2026-12-18.2/ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-ec9651297f56.tar.zst.001',
                'sha256': 'ac5a83b535c7558b5a357b275865eece348199e96eb0dd58ea9bb9eaeddaf4ef',
            }
            fallback_bin = _try_prebuilt_archive(
                upstream_prebuilt,
                {'repo': 'iamwavecut/ninfer-all', 'revision': 'ec9651297f56'},
                'upstream_2026_12_18_2_fallback',
                'runtime-ninfer-upstream-2026-12-18',
                scratch,
                output,
            )
            if fallback_bin is not None:
                runtime_fallback = {
                    'from_error': (rec.get('error') or '')[:1000],
                    'fallback_tag': '2026-12-18.2',
                }
                binary = fallback_bin
                results.append(rec)
                retry_profile = {**profile, 'id': profile['id'] + '-upstream'}
                rec = _run_arm(
                    engine, binary, bundle, retry_profile, protocol, output / retry_profile['id'],
                    prompt_lengths=prompt_lengths, output_length=output_length, greedy=True,
                    quality_tasks=tasks if retry_profile.get('run_quality') else None,
                    scratch=scratch, deadline=deadline,
                )
        results.append(rec)
        write_json(output / summary_name, {
            'job': job['slug'], 'mode': mode, 'engine': engine, 'model': job['model'],
            'runtime_fallback': runtime_fallback,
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
    if mode.startswith(('phase2_', 'phase3_', 'phase4_', 'phase5_', 'phase6_', 'phase7_', 'phase8_', 'phase9_')):
        run_suite_job(args.root, job, protocol, models, args.scratch, args.output)
    else:
        raise ValueError(f'Unsupported job mode: {mode}')


if __name__ == '__main__':
    main()
