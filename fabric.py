"""Deterministic, bounded-buffer pipeline simulator. Decimal MB and milliseconds."""
from dataclasses import dataclass
from itertools import permutations
from math import isfinite


def number(obj, key, *, integer=False, zero=False):
    n = obj[key]
    if (type(n) not in (int, float) or not isfinite(n) or
            (integer and type(n) is not int) or n < 0 or (not zero and n == 0)):
        raise ValueError(f"Invalid {key}: {n!r}")
    return n


@dataclass(frozen=True)
class Stage:
    device: str
    first: int
    end: int
    allocated: float
    duration: float

    @property
    def count(self):
        return self.end - self.first


@dataclass
class Run:
    stages: tuple
    elapsed: float
    first_ms: float
    transfer_ms: float
    events: list

    @property
    def placement(self):
        return " > ".join(f"{s.device} x{s.count}" for s in self.stages)


class Lab:
    def __init__(self, cfg):
        self.devices = {}
        self.reserve = 1000 * number(cfg, "reserve_gb", zero=True)
        for d in cfg["devices"]:
            key = d["id"]
            if not isinstance(key, str) or not key.strip() or key in self.devices:
                raise ValueError("Each device needs a unique nonempty string id")
            for field in ("vram_gb", "memory_gbps", "tflops"):
                number(d, field)
            self.devices[key] = d
        if not self.devices:
            raise ValueError("No GPUs configured")
        w = cfg["workload"]
        self.batches = number(w, "microbatches", integer=True)
        self.buffers = number(w, "buffers", integer=True)
        self.activation = number(w, "activation_mb")
        self.layers = []
        for g in w["groups"]:
            for field in ("weights_mb", "cache_mb", "scratch_mb", "traffic_mb", "gflops"):
                number(g, field, zero=True)
            if not (g["traffic_mb"] or g["gflops"]):
                raise ValueError("A layer must do some work")
            self.layers.extend([g] * number(g, "count", integer=True))
        if not self.layers:
            raise ValueError("No layers configured")

        def delay(link):
            return self.activation / number(link, "gbps") + number(link, "latency_us", zero=True) / 1000

        default = delay(cfg["link"])
        self.links = {pair: default for pair in permutations(self.devices, 2)}
        for link in cfg.get("overrides", []):
            pair = link["src"], link["dst"]
            if pair not in self.links:
                raise ValueError(f"Invalid link {pair}")
            self.links[pair] = delay(link)
        self.stages = {}
        for key, d in self.devices.items():
            for start in range(len(self.layers)):
                resident = self.reserve + self.activation * self.buffers
                scratch = duration = 0
                for i in range(start, len(self.layers)):
                    g = self.layers[i]
                    resident += g["weights_mb"] + g["cache_mb"]
                    scratch = max(scratch, g["scratch_mb"])
                    duration += max(g["traffic_mb"] / d["memory_gbps"], g["gflops"] / d["tflops"])
                    if resident + scratch > 1000 * d["vram_gb"]:
                        break
                    self.stages[key, start, i+1] = Stage(key, start, i+1, resident+scratch, duration)

    def equal(self):
        q, r = divmod(len(self.layers), len(self.devices))
        start, plan = 0, []
        for i, key in enumerate(self.devices):
            end = start + q + (i < r)
            if end > start:
                if (key, start, end) not in self.stages:
                    return None
                plan.append(self.stages[key, start, end])
            start = end
        return self.simulate(tuple(plan))

    def plans(self, start=0, used=frozenset()):
        # A GPU can hold one contiguous interval or sit out.
        for key in self.devices:
            if key in used:
                continue
            for end in range(start+1, len(self.layers)+1):
                stage = self.stages.get((key, start, end))
                if stage is None:
                    break
                if end == len(self.layers):
                    yield (stage,)
                elif len(used)+1 < len(self.devices):
                    for tail in self.plans(end, used | {key}):
                        yield (stage,) + tail

    def simulate(self, plan, trace=False, execute=None):
        # Each batch holds its stage slot from incoming DMA through outgoing DMA.
        n = len(plan)
        compute = [0.] * n
        wire = [0.] * n
        slots = [[0.] * self.buffers for _ in plan]
        delays = [self.links[a.device, b.device] for a, b in zip(plan, plan[1:])]
        events = []
        for batch in range(self.batches):
            slot = batch % self.buffers
            ready = slots[0][slot]
            for i, stage in enumerate(plan):
                start = max(ready, compute[i])
                finish = compute[i] = (execute(stage, batch, start) if execute
                                       else start + stage.duration)
                if trace:
                    events.append((2*i, batch, start, finish))
                if i+1 < n:
                    send = max(finish, wire[i], slots[i+1][slot])
                    ready = wire[i] = send + delays[i]
                    slots[i][slot] = ready
                    if trace:
                        events.append((2*i+1, batch, send, ready))
                else:
                    slots[i][slot] = finish
            if batch == 0:
                first = compute[-1]
        return Run(plan, compute[-1], first, sum(delays)*self.batches, events)

    def search(self, limit=100000):
        best = None
        count = 0
        for plan in self.plans():
            if count == limit:
                raise ValueError("Search limit exceeded. Raise --limit or reduce layers/devices.")
            count += 1
            run = self.simulate(plan)
            if best is None or run.elapsed < best.elapsed:
                best = run
        return (self.simulate(best.stages, True) if best else None), count
