"""Measure warm recipient selection with the Windows Intel RAPL package meter."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib.util
import json
from pathlib import Path
import socket
import statistics
import subprocess
import time


spec = importlib.util.spec_from_file_location('control', Path(__file__).with_name('audit-m1-recipient-control.py'))
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
frontier = control.frontier
NATIVE_REPEATS = 2048
ORDERS = (('base', 'qwen', 'new'), ('new', 'base', 'qwen'), ('qwen', 'new', 'base'))


@contextmanager
def meter():
    script = (
        "$ErrorActionPreference='Stop'; "
        "while ($null -ne [Console]::ReadLine()) { "
        "$sensor=Get-CimInstance Win32_PerfRawData_PowerMeterCounter_EnergyMeter -Filter \"Name='RAPL_Package0_PKG'\"; "
        "if ($null -eq $sensor) { throw 'Intel RAPL package meter unavailable' }; "
        "$sensor | Select-Object Energy,Time,Timestamp_Sys100NS,Frequency_Sys100NS | ConvertTo-Json -Compress }"
    )
    process = subprocess.Popen(['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding='utf-8', bufsize=1)

    def sample():
        process.stdin.write('sample\n')
        process.stdin.flush()
        response = process.stdout.readline()
        if not response:
            raise RuntimeError(process.stderr.read())
        return json.loads(response)

    try:
        yield sample
    finally:
        process.stdin.close()
        process.wait(timeout=15)


@contextmanager
def teacher(server, model, log_path):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [str(server.resolve()), '-m', str(model.resolve()), '--host', '127.0.0.1',
               '--port', str(port), '-ngl', '0', '-t', '4', '-tb', '4', '-c', '2048', '-np', '1']
    with log_path.open('xb') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError('Qwen server failed to start')
                try:
                    if frontier.llm.request(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError('Qwen server startup')
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def score_native(probe, cases, repeats):
    return sum(frontier.native_choice(probe.q(c['text']), c) == c['correct']
               for _ in range(repeats) for c in cases)


def score_qwen(port, cases):
    answers = 0
    for i, case in enumerate(cases):
        text, choices = control.prompt(case, thinking=False)
        grammar = 'root ::= ' + ' | '.join(json.dumps(s) for word in choices for s in (word, ' ' + word))
        body = dict(control.MODES['word'], prompt=text, grammar=grammar,
                    seed=frontier.SEED + i, cache_prompt=True)
        response = frontier.llm.request(port, 'completion', body)
        answers += control.answer_index(response, choices, thinking=False) == case['correct']
    return answers


def measure(meter_sample, workload, count):
    before = meter_sample()
    start = time.perf_counter()
    correct = workload()
    wall = time.perf_counter() - start
    after = meter_sample()
    if before['Frequency_Sys100NS'] != after['Frequency_Sys100NS']:
        raise ValueError('RAPL timebase changed during measurement')
    seconds = (after['Timestamp_Sys100NS'] - before['Timestamp_Sys100NS']) / after['Frequency_Sys100NS']
    energy = after['Energy'] - before['Energy']
    if min(seconds, energy) <= 0:
        raise ValueError('RAPL samples did not advance monotonically')
    # Report ratios using the cumulative hardware reading. Absolute units
    # require a separately documented conversion for the Windows provider.
    return dict(queries=count, correct=correct, before=before, after=after, wall_seconds=wall,
                window_seconds=seconds, energy_counter_delta=energy, energy_counter_per_query=energy / count)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--baseline', type=Path, required=True)
    cli.add_argument('--candidate', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    previous = json.loads(args.manifest.read_bytes())
    cases = previous['qwen']['cases']
    model = frontier.llm.ROOT / 'Qwen3-0.6B-Q8_0.gguf'
    server = next((frontier.llm.ROOT / 'llama').rglob('llama-server.exe'))
    artifact = frontier.slog.ROOT / 'graphs-v4.axcg.json'
    args.output.mkdir()
    frontier.write_json(args.output / 'manifest.json', dict(input=frontier.digest(args.manifest),
                        parser=frontier.pin(artifact, previous['parser']),
                        base=frontier.digest(args.baseline / 'semantic_graph_probe.exe'),
                        new=frontier.digest(args.candidate / 'semantic_graph_probe.exe'),
                        qwen=frontier.pin(model, previous['qwen']['model']),
                        server=frontier.pin(server, previous['qwen']['executable']),
                        script=frontier.digest(Path(__file__)), native_repeats=NATIVE_REPEATS,
                        orders=ORDERS, sensor='RAPL_Package0_PKG', qwen_threads=4))
    records = []
    with ExitStack() as stack:
        native = {key: stack.enter_context(frontier.probe(directory, 'semantic_graph_probe', artifact))
                  for key, directory in (('base', args.baseline), ('new', args.candidate))}
        port = stack.enter_context(teacher(server, model, args.output / 'qwen.log'))
        sample = stack.enter_context(meter())
        # Exclude model loading and make sure all three runtimes are warm.
        for process in native.values():
            score_native(process, cases[:8], 1)
        score_qwen(port, cases[:2])
        for run, order in enumerate(ORDERS):
            for mode in order:
                if mode == 'qwen':
                    result = measure(sample, lambda: score_qwen(port, cases), len(cases))
                else:
                    result = measure(sample, lambda: score_native(native[mode], cases, NATIVE_REPEATS),
                                     len(cases) * NATIVE_REPEATS)
                row = dict(run=run, mode=mode, **result)
                records.append(row)
                print(json.dumps(row), flush=True)
    summary = {mode: statistics.median(r['energy_counter_per_query'] for r in records if r['mode'] == mode)
               for mode in ORDERS[0]}
    frontier.write_json(args.output / 'energy.json', dict(median_energy_counter_per_query=summary, records=records))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
