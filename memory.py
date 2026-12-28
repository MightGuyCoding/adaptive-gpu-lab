"""Layer-order prediction with per-device host DMA and bounded weight storage."""
from dataclasses import dataclass
from fabric import Lab, Stage, number


@dataclass(frozen=True)
class Layout:
    pinned: int
    slots: int


class MemoryLab(Lab):
    def __init__(self, cfg):
        super().__init__(cfg)
        host = cfg["host_link"]
        rate = number(host, "gbps")
        latency = number(host, "latency_us", zero=True) / 1000
        self.weights = [g["weights_mb"] for g in self.layers]
        self.copy_ms = [mb / rate + latency if mb else 0 for mb in self.weights]
        self.costs = {
            key: [max(g["traffic_mb"]/d["memory_gbps"], g["gflops"]/d["tflops"])
                  for g in self.layers] for key, d in self.devices.items()
        }
        self.layouts = {s: Layout(s.count, 0) for s in self.stages.values()}
        self.resident = self.stages.copy()

    def enable_streaming(self):
        """Extend the search only when the resident search found no fit."""
        for key, device in self.devices.items():
            for start in range(len(self.layers)):
                fixed = self.reserve + self.activation*self.buffers
                scratch = duration = 0
                for i in range(start, len(self.layers)):
                    fixed += self.layers[i]["cache_mb"]
                    scratch = max(scratch, self.layers[i]["scratch_mb"])
                    duration += self.costs[key][i]
                    index = key, start, i+1
                    if index in self.stages:
                        continue
                    budget = device["vram_gb"]*1000 - fixed - scratch
                    sizes = self.weights[start:i+1]
                    largest = max(sizes)
                    if largest > budget:
                        break
                    # Prefer overlap, then retain as much of the prefix as fits.
                    slots = 2 if 2*largest <= budget else 1
                    used = slots*largest
                    pinned = 0
                    for size in sizes:
                        if used + size > budget:
                            break
                        used += size
                        pinned += 1
                    stage = Stage(key, start, i+1, fixed+scratch+used, duration)
                    self.stages[index] = stage
                    self.layouts[stage] = Layout(pinned, slots)

    def replay(self, plan, predict, log=None):
        # Independent copy engines can start at time zero. Scheduling each
        # transfer at its earliest legal time models lookahead without polling.
        engines = {s: 0. for s in plan}
        free = {s: [0.] * self.layouts[s].slots for s in plan}
        moved = 0.

        def execute(stage, batch, now):
            nonlocal moved
            layout = self.layouts[stage]
            if batch and not layout.slots:
                return now + stage.duration
            costs = self.costs[stage.device]
            boundary = stage.first + layout.pinned
            if batch:
                now += sum(costs[stage.first:boundary])
            for i in range(boundary if batch else stage.first, stage.end):
                slot = None
                earliest = engines[stage]
                if i >= boundary:
                    ordinal = batch*(stage.end-boundary) + i-boundary
                    slot = ordinal % layout.slots
                    earliest = max(earliest, free[stage][slot])
                begin = earliest if predict else max(earliest, now)
                loaded = engines[stage] = begin + self.copy_ms[i]
                moved += self.weights[i]
                compute = max(now, loaded)
                now = compute + costs[i]
                if slot is not None:
                    free[stage][slot] = now
                if log is not None:
                    log.append((stage.device, batch+1, i+1, slot, begin, loaded, compute, now))
            return now

        return self.simulate(plan, execute=execute), moved

    def benchmark(self, limit=100000):
        self.stages = self.resident.copy()
        warm, count = self.search(limit)
        if warm:
            plan = warm.stages
        else:
            self.enable_streaming()
            fastest = None
            for candidate in self.plans():
                count += 1
                if count > limit:
                    raise ValueError("Streaming search limit exceeded")
                run, _ = self.replay(candidate, True)
                if fastest is None or run.elapsed < fastest.elapsed:
                    fastest = run
            if fastest is None:
                raise ValueError("Insufficient VRAM even with streaming")
            plan = fastest.stages
        demand, _ = self.replay(plan, False)
        predicted, moved = self.replay(plan, True)
        return warm, demand, predicted, moved, count
