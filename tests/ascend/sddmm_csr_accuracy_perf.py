"""SDDMMCsr / SDDMMCsrHetero accuracy against native DGL CPU and NPU kernel time.

From the repository root after sourcing CANN's set_env.sh:
    PYTHONPATH=python python tests/ascend/sddmm_csr_accuracy_perf.py
    PYTHONPATH=python python tests/ascend/sddmm_csr_accuracy_perf.py --mode perf
    PYTHONPATH=python python tests/ascend/sddmm_csr_accuracy_perf.py --mode accuracy --cases S01 H01

Graphs use CSR storage order as edge-ID order. Each accuracy row covers
every output element of all relations in one call.
MARE = max(r), MERE = mean(r), RMSE = sqrt(mean((actual - golden)**2)),
where r = abs(actual - golden) / (abs(golden) + 1e-7). CPU evaluates the
same input values in float64. Metrics accumulate in float64.
accuracy_<operator>.csv contains one row per case and feature dtype, with
per-operation metrics pooled over the tested index types. accuracy.csv retains
each index type separately. Summaries weight individual output elements.
Performance is msprof device kernel time in ms per operator call. For a
heterograph, each sample sums the relation kernel durations in that call.
performance_by_case.csv lists median ms per operation for each case.
"""
import argparse
import csv
import itertools
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import torch
import torch_npu  # Register the NPU backend before loading DGL.

import dgl
from dgl._sparse_ops import _gsddmm, _gsddmm_hetero

OPS = ("add", "sub", "mul", "div", "copy_lhs", "copy_rhs", "dot")


@dataclass(frozen=True)
class Scenario:
    name: str
    targets: str
    graphs: tuple
    feature: tuple
    # Each pair names the source/destination node types of one relation.
    node_pairs: str

    @property
    def operator(self):
        return "SDDMMCsr" if len(self.graphs) == 1 else "SDDMMCsrHetero"


SINGLE = tuple(
    Scenario(f"S{i:02}", targets, (graph,), feature, "ab")
    for i, (targets, graph, feature) in enumerate((
        ("eu", (128, 96, 511), (32,)),
        ("ee", (1024, 1024, 8192), (64,)),
        ("ev", (4096, 2048, 65536), (64,)),
        ("vu", (10000, 5000, 200000), (128,)),
        ("ve", (50000, 20000, 800000), (64,)),
        ("vv", (100000, 100000, 2000000), (64,)),
        ("uv", (4096, 4096, 65536), (8, 32)),
        ("uv", (50000, 50000, 800000), (8, 16)),
        ("uv", (10000, 20000, 200000), (128,)),
        ("uv", (100000, 100000, 1000000), (64,)),
        ("uv", (8192, 8192, 65536), (128,)),
        ("ue", (10000, 10000, 500000), (64,)),
        ("uv", (12000, 2000, 60000), (4, 32)),
        ("uv", (50000, 5000, 500000), (8, 16)),
        ("uv", (200000, 200000, 1000000), (64,)),
        ("uv", (8192, 8192, 131072), (4, 64)),
        ("uv", (4096, 4096, 65536), (8, 32)),  # Repeated in the supplied matrix.
        ("uv", (50000, 50000, 1000000), (4, 32)),
        ("uv", (20000, 20000, 250000), (96,)),
    ), 1)
)

HETERO = (
    Scenario("H01", "eu", ((128, 96, 511), (64, 48, 255)), (32,), "ab cd"),
    Scenario("H02", "ee", ((1024, 1024, 8192), (512, 512, 4096)), (64,), "ab cd"),
    Scenario("H03", "ev", ((4096, 2048, 65536), (2048, 1024, 32768)), (64,), "ab cd"),
    Scenario("H04", "vu", ((10000, 5000, 200000), (5000, 2500, 100000)), (128,), "ab cd"),
    Scenario("H05", "ve", ((50000, 20000, 800000), (25000, 10000, 400000)), (64,), "ab cd"),
    Scenario("H06", "vv", ((100000, 100000, 2000000), (50000, 50000, 1000000)), (64,), "ab cd"),
    Scenario("H07", "uv", ((4096, 2048, 32768), (2048, 1024, 16384), (4096, 1024, 8192)), (64,), "ab bc ac"),
    Scenario("H08", "uv", ((50000, 20000, 500000), (20000, 10000, 200000), (50000, 10000, 100000)), (32,), "ab bc ac"),
    Scenario("H09", "ue", ((10000, 1000, 200000), (10000, 500, 100000)), (128,), "ab ac"),
    Scenario("H10", "ev", ((50000, 10000, 800000), (50000, 5000, 400000)), (64,), "ab ac"),
    Scenario("H11", "uv", ((8192, 4096, 65536), (4096, 2048, 32768), (8192, 2048, 16384)), (8, 16), "ab bc ac"),
    Scenario("H12", "uv", ((50000, 20000, 600000), (20000, 10000, 250000), (50000, 10000, 150000)), (4, 16), "ab bc ac"),
    Scenario("H13", "uv", ((50000, 5000, 500000), (30000, 5000, 300000), (20000, 2000, 100000)), (32,), "ab cb de"),
    Scenario("H14", "uv", ((50000, 10000, 400000), (10000, 5000, 120000), (5000, 50000, 80000)), (64,), "ab bc ca"),
    Scenario("H15", "uv", ((200000, 50000, 2000000), (50000, 20000, 600000), (20000, 200000, 400000)), (32,), "ab bc ca"),
    Scenario("H16", "ue", ((20000, 5000, 300000), (20000, 3000, 200000), (10000, 5000, 100000)), (128,), "ab ac db"),
    Scenario("H17", "ev", ((100000, 20000, 1500000), (100000, 10000, 800000), (50000, 20000, 500000)), (64,), "ab ac db"),
)
SCENARIOS = SINGLE + HETERO
PERF = ("S03", "S04", "S12", "S14", "H03", "H04", "H13")


@dataclass
class Inputs:
    graph: object
    lhs: tuple
    rhs: tuple

    def to(self, device, dtype=None):
        return Inputs(self.graph.to(device),
                      tuple(x.to(device=device, dtype=dtype) if x is not None else None for x in self.lhs),
                      tuple(x.to(device=device, dtype=dtype) if x is not None else None for x in self.rhs))


def input_id(graph, target, etype):
    if target == "e":
        return graph.get_etype_id(etype)
    return graph.get_ntype_id(etype[0] if target == "u" else etype[2])


def prepare(case, idtype, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    data, nodes = {}, {}
    for i, ((src, dst), (m, n, edges)) in enumerate(zip(case.node_pairs.split(), case.graphs, strict=True)):
        for name, count in ((src, m), (dst, n)):
            if nodes.setdefault(name, count) != count:
                raise ValueError(f"{case.name}: inconsistent size for node type {name}")
        counts = torch.bincount(torch.randint(m, (edges,), generator=gen), minlength=m)
        ptr = torch.cat((torch.zeros(1, dtype=idtype), counts.cumsum(0, dtype=idtype)))
        col = torch.randint(n, (edges,), dtype=idtype, generator=gen)
        data[src, f"r{i}", dst] = ("csr", (ptr, col, torch.empty(0, dtype=idtype)))
    graph = dgl.heterograph(data, num_nodes_dict=nodes, idtype=idtype).formats("csr")
    assert graph.formats()["created"] == ["csr"]
    sides = []
    for side, target in enumerate(case.targets):
        values = [None] * (len(data) if target == "e" else len(nodes))
        for etype in graph.canonical_etypes:
            index = input_id(graph, target, etype)
            if values[index] is None:
                count = graph.num_edges(etype) if target == "e" else nodes[etype[0 if target == "u" else 2]]
                shape = (count,) + case.feature
                if side == 0:
                    values[index] = torch.randn(shape, generator=gen, dtype=dtype)
                else:
                    values[index] = torch.rand(shape, generator=gen, dtype=dtype).add_(0.5)
        sides.append(tuple(values))
    return Inputs(graph, *sides)


def run(case, inputs, op):
    graph = inputs.graph
    lhs = () if op == "copy_rhs" else inputs.lhs
    rhs = () if op == "copy_lhs" else inputs.rhs
    if len(case.graphs) == 1:
        etype = graph.canonical_etypes[0]
        left = lhs[input_id(graph, case.targets[0], etype)] if lhs else None
        right = rhs[input_id(graph, case.targets[1], etype)] if rhs else None
        return (_gsddmm(graph._graph, op, left, right, *case.targets),)
    return _gsddmm_hetero(graph._graph, op, len(lhs), *case.targets, lhs_and_rhs_tuple=lhs + rhs)


@dataclass
class Errors:
    count: int = 0
    max_relative: float = 0.
    sum_relative: float = 0.
    sum_squared: float = 0.
    peak_actual: float | None = None
    peak_golden: float | None = None

    def compare(self, actual, golden):
        # Chunk the double-precision temporaries for the million-edge cases.
        cpu = actual.cpu().view(-1)
        ref = golden.view(-1)
        for a, g in zip(cpu.split(1 << 20), ref.split(1 << 20), strict=True):
            self.count += g.numel()
            if torch.equal(a, g) and torch.isfinite(g).all():
                continue
            delta = a.double() - g.double()
            relative = delta.abs() / (g.double().abs() + 1e-7)
            largest = relative.max().item()
            if not math.isfinite(largest):
                raise ValueError("non-finite relative error")
            if largest > self.max_relative:
                self.max_relative = largest
                index = relative.argmax().item()
                self.peak_actual, self.peak_golden = a[index].item(), g[index].item()
            self.sum_relative += relative.sum().item()
            self.sum_squared += delta.square().sum().item()

    def merge(self, other):
        self.count += other.count
        if other.max_relative > self.max_relative:
            self.max_relative = other.max_relative
            self.peak_actual, self.peak_golden = other.peak_actual, other.peak_golden
        self.sum_relative += other.sum_relative
        self.sum_squared += other.sum_squared

    def metrics(self):
        return dict(elements=self.count, MARE=self.max_relative,
                    MERE=self.sum_relative / self.count, RMSE=math.sqrt(self.sum_squared / self.count),
                    actual_at_MARE=self.peak_actual, golden_at_MARE=self.peak_golden)


def metadata(case):
    return dict(case=case.name, operator=case.operator, targets=case.targets,
                graphs=str(case.graphs), feature=str(case.feature))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def accuracy(args, cases):
    totals = defaultdict(Errors)
    per_operation = defaultdict(Errors)
    writer = None
    with (args.output_dir / "accuracy.csv").open("w", newline="") as stream:
        for case, index_type, feature_type in itertools.product(cases, args.idtypes, args.dtypes):
            dtype = getattr(torch, feature_type)
            cpu = prepare(case, getattr(torch, index_type), dtype, args.seed + SCENARIOS.index(case))
            npu = cpu.to(args.device)
            cpu = cpu.to("cpu", torch.float64)
            for op in args.ops:
                golden = run(case, cpu, op)
                actual = run(case, npu, op)
                errors = Errors()
                for etype, a, g in zip(cpu.graph.canonical_etypes, actual, golden, strict=True):
                    shape = case.feature[:-1] + (1,) if op == "dot" else case.feature
                    shape = (cpu.graph.num_edges(etype),) + shape
                    if a.shape != shape or g.shape != shape or a.dtype != dtype or g.dtype != torch.float64:
                        raise ValueError(f"{case.name} {op} {etype}: expected {shape}, NPU {dtype} and CPU float64, "
                                         f"got {a.shape} {a.dtype} and {g.shape} {g.dtype}")
                    errors.compare(a, g)
                del actual, golden, a, g
                totals[case.operator, feature_type].merge(errors)
                totals["ALL", "ALL"].merge(errors)
                per_operation[case.name, feature_type, op].merge(errors)
                row = dict(**metadata(case), op=op, idtype=index_type, dtype=feature_type,
                           golden_dtype="float64", **errors.metrics())
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            print(f"{case.name} {index_type}/{feature_type} finished", flush=True)
    case_reports = defaultdict(list)
    for case, dtype in itertools.product(cases, args.dtypes):
        row = dict(**metadata(case), dtype=dtype, idtypes=",".join(args.idtypes), golden_dtype="float64")
        case_errors = Errors()
        op_columns = {}
        for op in args.ops:
            errors = per_operation[case.name, dtype, op]
            case_errors.merge(errors)
            metrics = errors.metrics()
            for name in ("MARE", "MERE", "RMSE"):
                op_columns[f"{op}_{name}"] = metrics[name]
        case_reports[case.operator].append({**row, **case_errors.metrics(), **op_columns})
    for operator, rows in case_reports.items():
        write_rows(args.output_dir / f"accuracy_{operator}.csv", rows)
    rows = [dict(operator=k[0], dtype=k[1], **value.metrics()) for k, value in totals.items()]
    write_rows(args.output_dir / "accuracy_summary.csv", rows)
    print("Accuracy summary", rows, flush=True)


def profile_workload(args, cases):
    for case in cases:
        npu = prepare(case, torch.int32, torch.float32, args.seed + SCENARIOS.index(case)).to(args.device)
        for op in args.ops:
            for _ in range(args.warmup + args.repeat):
                run(case, npu, op)
                torch.npu.synchronize(args.device)


def performance(args, cases):
    folder = Path(tempfile.mkdtemp(dir=args.output_dir, prefix="msprof_"))
    subprocess.run(["msprof", f"--output={folder}", "--task-time=on", "--ai-core=on",
                    sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--profile-worker"],
                   check=True)
    tasks = []
    for path in folder.rglob("mindstudio_profiler_output/op_summary*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                name = row["Op Name"].strip()
                if name.startswith("sddmm_csr_") and row["Task Type"].strip() == "AI_VECTOR_CORE":
                    tasks.append((Decimal(row["Task Start Time(us)"].strip()), name, float(row["Task Duration(us)"])))
    tasks.sort()
    repeats = args.warmup + args.repeat
    expected = sum(len(c.graphs) for c in cases) * len(args.ops) * repeats
    if len(tasks) != expected:
        raise ValueError(f"msprof recorded {len(tasks)} SDDMMCsr kernels, expected {expected} in {folder}")
    cursor, rows = 0, []
    for case, op in itertools.product(cases, args.ops):
        lt, rt = case.targets
        if op == "copy_lhs":
            rt = lt
        if op == "copy_rhs":
            lt = rt
        key = 4 * (3 * "uev".index(lt) + "uev".index(rt))
        symbol = f"sddmm_csr_f32_i32_{key}"
        samples = []
        for i in range(repeats):
            batch = tasks[cursor:cursor + len(case.graphs)]
            cursor += len(batch)
            if any(name != symbol or us <= 0 for _, name, us in batch):
                raise ValueError(f"{case.name} {op}: unexpected kernel sequence {batch}")
            if i >= args.warmup:
                samples.append(sum(us for _, _, us in batch) / 1000.)
        row = dict(**metadata(case), op=op, idtype="int32", dtype="float32", warmup=args.warmup,
                   repeats=args.repeat, median_ms=statistics.median(samples), mean_ms=statistics.mean(samples))
        rows.append(row)
        print(f"{case.name} {op:9} {row['median_ms']:.6f} ms", flush=True)
    write_performance_csvs(args.output_dir, rows)


def write_performance_csvs(output_dir, rows):
    write_rows(output_dir / "performance.csv", rows)
    by_case = {}
    for row in rows:
        case = row["case"]
        if case not in by_case:
            by_case[case] = {key: row[key] for key in
                             ("case", "operator", "targets", "graphs", "feature", "idtype", "dtype", "warmup", "repeats")}
        by_case[case][row["op"] + "_median_ms"] = row["median_ms"]
    write_rows(output_dir / "performance_by_case.csv", list(by_case.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("all", "accuracy", "perf"), default="all")
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in SCENARIOS])
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--idtypes", nargs="+", choices=("int32", "int64"), default=("int32", "int64"), help="accuracy index types")
    parser.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=("float32", "float64"), help="accuracy feature types")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("build/sddmm_csr_reports") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--profile-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1 or args.threads < 1:
        parser.error("repeat and threads must be positive, warmup must be nonnegative")
    cases = [c for c in SCENARIOS if not args.cases or c.name in args.cases]
    perf_cases = [c for c in cases if c.name in PERF]
    if args.mode == "perf" and not perf_cases:
        parser.error(f"performance cases: {', '.join(PERF)}")
    if not torch.npu.is_available():
        raise RuntimeError("An Ascend NPU is required")
    torch.set_num_threads(args.threads)
    dgl.utils.set_num_threads(args.threads)
    args.device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(args.device)
    with torch.inference_mode():
        if args.profile_worker:
            profile_workload(args, perf_cases)
            return
        args.output_dir = args.output_dir.resolve()
        args.output_dir.mkdir(exist_ok=True, parents=True)
        print(torch.npu.get_device_name(args.device), args.output_dir, flush=True)
        if args.mode in ("all", "perf") and perf_cases:
            performance(args, perf_cases)
        if args.mode in ("all", "accuracy"):
            accuracy(args, cases)


if __name__ == "__main__":
    main()
