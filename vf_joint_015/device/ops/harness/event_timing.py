"""Device-event graph timing, no super-kernel rewriting and no profiler."""
import math
import random
from common import positive, validate_rounds


def paired_graph_time(torch, prepared, seed=20261210, progress=None, calls_per_replay=1000):
    """prepared[name] supplies bench(), check(), and an audited compile receipt.

    All variants live in this single process on the same visible physical card.
    Caller is responsible for per-variant JIT/cache isolation and native receipts.
    Compilation and validation happen before timed capture. Device faults escape;
    the queue starts the next case in a fresh process, never reuses poisoned state.
    """
    graphs = {}
    for name, entry in prepared.items():
        bench, check = entry['bench'], entry['check']
        check()
        for _ in range(25):
            bench()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=False):
            for _ in range(calls_per_replay):
                bench()
        if graph.auto_dispatch_capture:
            raise RuntimeError('UNEXPECTED_GRAPH_REWRITING')
        for _ in range(3):
            graph.replay()
        torch.npu.synchronize()
        check()
        graphs[name] = graph
    rounds = {name: [] for name in graphs}
    schedule = []
    rng = random.Random(seed)
    for round_id in range(10):
        order = list(graphs)
        rng.shuffle(order)
        schedule.append(order)
        for name in order:
            graph = graphs[name]
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            estimate = positive(start.elapsed_time(end), 'PILOT_MS')
            elapsed_total = 0.0
            count_total = 0
            chunks = []
            while elapsed_total < 100:
                count = max(1, math.ceil((110 - elapsed_total) / estimate))
                if count > 1_000_000:
                    raise RuntimeError('IMPLAUSIBLE_EVENT_DURATION')
                start.record()
                for _ in range(count):
                    graph.replay()
                end.record()
                end.synchronize()
                elapsed = positive(start.elapsed_time(end), 'ELAPSED_MS')
                elapsed_total += elapsed
                count_total += count
                estimate = elapsed / count
                chunks.append({'graph_replays': count, 'device_ms': elapsed})
            iterations = count_total * calls_per_replay
            rounds[name].append({'round': round_id, 'iterations': iterations,
                                 'device_ms': elapsed_total,
                                 'latency_us': elapsed_total * 1000 / iterations,
                                 'calls_per_replay': calls_per_replay, 'chunks': chunks})
            prepared[name]['check']()
            if progress:
                progress({'rounds': rounds, 'schedule': schedule})
    for values in rounds.values():
        validate_rounds(values)
    return {'rounds': rounds, 'schedule': schedule, 'seed': seed,
            'warmup_calls': 25, 'graph_warmup_replays': 3,
            'auto_dispatch_capture': False, 'calls_per_replay': calls_per_replay}
