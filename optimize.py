"""Measure llama.cpp decode speed on this machine and recommend a launch command."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from bench_driver import flags, measure
from search_space import candidates, parse_devices


def label(c):
    split = '/'.join(map(str, c['split']))
    return (f"{'+'.join(c['devices']) or 'CPU'} {c['mode']} {split} "
            f"layers={c['layers']} flash={c['flash']} threads={c['threads']}")


def tune(devices, size, threads, trial, limit):
    """Use measured solo rates to build split candidates. Recheck finalists separately."""
    history = []
    seen = set()

    def attempt(c, stage='search'):
        item = dict(config=c, stage=stage)
        history.append(item)
        print(f"{stage:7} {label(c)}", end=' ... ', flush=True)
        try:
            item.update(trial(c, stage))
            print(f"{item['median']:.2f} tok/s")
        except subprocess.TimeoutExpired:
            item['error'] = 'timeout'
        except (RuntimeError, ValueError, OSError) as exc:
            item['error'] = str(exc) if not isinstance(exc, OSError) else 'execution failed'
        if 'error' in item:
            print('skipped:', item['error'])
        return item

    def add(c):
        key = json.dumps(c, sort_keys=True)
        if key not in seen and len(seen) < limit:
            seen.add(key)
            return attempt(c)

    initial = candidates(devices, size, threads)
    solo = {}
    for c in initial:
        if not c['devices'] or (len(c['devices']) == 1 and c['layers'] == 99 and c['flash']):
            item = add(c)
            if item and c['devices'] and 'median' in item:
                solo[c['devices'][0]] = item['median']

    pool = candidates(devices, size, threads, solo)
    # Give both multi-GPU strategies a slot even under a small search budget.
    for mode in ('layer', 'tensor'):
        for c in pool:
            if len(c['devices']) > 1 and c['mode'] == mode:
                add(c)
                break
    for c in pool:
        add(c)

    ranked = sorted((x for x in history if 'median' in x),
                    key=lambda x: x['median'], reverse=True)
    finalists = []
    for item in ranked:
        result = attempt(item['config'], 'recheck')
        if 'median' in result:
            finalists.append(result)
        if len(finalists) == 2:
            break
    return history, max(finalists, key=lambda x: x['median'], default=None)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path, help='Path to a local GGUF file')
    p.add_argument('--bench', help='Path to llama-bench (default: local GPU Lab build or PATH)')
    p.add_argument('--threads', type=int, default=max(1, min(8, (os.cpu_count() or 2)//2)))
    p.add_argument('--tokens', type=int, default=64, help='Generated tokens per repetition')
    p.add_argument('--depth', type=int, default=0, help='Context tokens before generation')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--timeout', type=int, default=120, help='Seconds per subprocess')
    p.add_argument('--limit', type=int, default=12, help='Search trials before rechecking finalists')
    p.add_argument('--output', type=Path, help='Write a new JSON measurement file')
    args = p.parse_args()
    if min(args.tokens, args.repeats, args.timeout, args.threads) < 1 or args.depth < 0 or not 2 <= args.limit <= 32:
        p.error('Use positive counts, nonnegative depth and a limit of 2 to 32.')
    model = args.model.resolve()
    if not model.is_file() or model.suffix.lower() != '.gguf':
        p.error('Supply a local .gguf file.')
    with model.open('rb') as f:
        if f.read(4) != b'GGUF':
            p.error('Invalid GGUF header.')
    suffix = '.exe' if os.name == 'nt' else ''
    local = Path(__file__).resolve().parent / '.local_bench' / 'llama' / ('llama-bench'+suffix)
    exe = shutil.which(args.bench) if args.bench else (str(local) if local.is_file() else shutil.which('llama-bench'))
    if not exe:
        p.error('llama-bench missing. Specify --bench or add it to PATH.')
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        p.error('Choose a new output filename in an existing directory.')
    try:
        found = subprocess.run([exe, '--list-devices'], text=True, capture_output=True,
                               errors='replace', check=True, timeout=args.timeout)
    except (subprocess.SubprocessError, OSError):
        p.error('Failed to list devices. Check the llama-bench installation.')
    devices = parse_devices(found.stdout + '\n' + found.stderr)
    if not devices:
        print('No GPU detected. Testing CPU only.')
    for d in devices:
        print(f"{d['id']} {d['name']} ({d['free_mib']} MiB free)")

    def trial(c, stage):
        repeats = args.repeats if stage == 'search' else max(3, args.repeats+2)
        return measure(str(exe), str(model), c, args.tokens, repeats, args.depth, args.timeout)

    started = time.monotonic()
    history, winner = tune(devices, model.stat().st_size / 1048576, args.threads, trial, args.limit)
    if args.output:
        data = dict(model_bytes=model.stat().st_size, devices=devices, tokens=args.tokens,
                    depth=args.depth, trials=history, winner=winner, elapsed_s=round(time.monotonic()-started, 2))
        with args.output.open('x', encoding='utf8') as f:
            json.dump(data, f, indent=2, allow_nan=False)
    if not winner:
        print('No configuration passed rechecking.', file=sys.stderr)
        return 1
    server = Path(exe).resolve().with_name('llama-server'+suffix)
    context = max(512, args.depth+args.tokens)
    cmd = [str(server) if server.is_file() else 'llama-server', '-m', str(model),
           '-c', str(context), '--parallel', '1', *flags(winner['config'], server=True)]
    print(f"Best rechecked decode: {winner['median']:.2f} tok/s. Suggested server command:")
    if os.name == 'nt':
        print('& ' + ' '.join("'" + x.replace("'", "''") + "'" for x in cmd))
    else:
        print(shlex.join(cmd))
    return 0


if __name__ == '__main__':
    sys.exit(cli())
