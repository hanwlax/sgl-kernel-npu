"""Standalone, deterministic LongCat Indexer A/B checks; timing uses NPU profiler."""

import argparse
import csv
import hashlib
import json
from itertools import accumulate
from pathlib import Path

import torch


def cases(suite):
    small = [
        dict(name="short", q=[1], k=[256], heads=32, top=2048),
        dict(name="warmup", q=[1] * 4, k=[512, 1024, 1536, 2048], heads=32, top=2048),
        dict(name="split-tail", q=[1] * 4, k=[4097, 8191, 8192, 8193], heads=32, top=2048),
        dict(name="ties-signed", q=[1] * 4, k=[4096] * 4, heads=32, top=2048, ties=True),
        dict(name="fallback-prefill", q=[2, 3], k=[512, 513], heads=32, top=2048),
        dict(name="fallback-heads-topk", q=[1] * 4, k=[513] * 4, heads=8, top=128),
        dict(name="idle-rows", q=[1, 0, 1, 0], k=[4097] * 4, heads=32, top=2048),
    ]
    if suite == "smoke":
        return small
    return small + [dict(name="d64k", q=[1] * 4, k=[65668] * 4,
                         heads=32, top=2048, shared=65536, pages=769, width=544)]


def make_inputs(case, seed):
    rng = torch.Generator().manual_seed(seed)
    page = 128
    shared_pages = case.get("shared", 0) // page
    needed = [(n + page - 1) // page for n in case["k"]]
    width = case.get("width", max(needed))
    physical_count = case.get("pages", shared_pages + sum(n - shared_pages for n in needed))
    perm = torch.randperm(physical_count, generator=rng).to(torch.int32)
    table = torch.full((len(needed), width), -1, dtype=torch.int32)
    cursor = shared_pages
    for b, count in enumerate(needed):
        table[b, :shared_pages] = perm[:shared_pages]
        table[b, shared_pages:count] = perm[cursor:cursor + count - shared_pages]
        cursor += count - shared_pages
    assert cursor <= physical_count
    rows = sum(max(n, 1) for n in case["q"])
    # Binary fractions make dot products and weighted sums exactly representable
    # in FP32 here. This lets the FP64 oracle distinguish true ties from errors.
    query = torch.randint(-4, 5, (rows, case["heads"], 128), generator=rng).bfloat16() / 4
    key = torch.randint(-4, 5, (physical_count, page, 1, 128), generator=rng).bfloat16() / 4
    weights = torch.randint(-4, 5, (rows, case["heads"]), generator=rng).float() / 8
    if case.get("ties"):
        query.zero_()
    return dict(query=query, key=key, weights=weights,
                cur_seq_lengths_query=torch.tensor([0, *accumulate(case["q"])], dtype=torch.int64),
                cur_seq_lengths_key=torch.tensor([0, *accumulate(case["k"])], dtype=torch.int64),
                block_table=table)


def input_digest(data):
    h = hashlib.sha256()
    for name, tensor in sorted(data.items()):
        h.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def scores_fp64(case, data):
    result = []
    row = 0
    limit = torch.finfo(torch.float32).max / 2
    init, local = windows(case)
    for b, (nq, nk) in enumerate(zip(case["q"], case["k"])):
        pages = data["block_table"][b, :(nk + 127) // 128].long()
        key = data["key"][pages].reshape(-1, 128)[:nk].double()
        if nq == 0:
            result.append(torch.full((nk,), -torch.inf, dtype=torch.float64))
            row += 1
            continue
        for j in range(nq):
            q = data["query"][row].double()
            w = data["weights"][row].double()
            score = ((key @ q.T).relu() * w).sum(-1).clamp_max(limit / 2)
            visible = nk - nq + j + 1
            score[:init] = limit
            if local:
                score[max(0, visible - local):visible] = limit
            score[visible:] = -torch.inf
            result.append(score)
            row += 1
    return result


def windows(case):
    return (16, 1024) if case["top"] == 2048 else (0, 32)


def check_output(output, scores, top):
    ids, values = output
    assert ids.shape == values.shape == (len(scores), 1, top)
    assert ids.dtype == torch.int32 and values.dtype == torch.bfloat16
    for row, score in enumerate(scores):
        actual = ids[row, 0].long()
        assert bool(((actual >= -1) & (actual < len(score))).all()), (row, "invalid index")
        valid = actual >= 0
        count = min(top, int(score.isfinite().sum()))
        assert int(valid.sum()) == count, (row, "valid count", int(valid.sum()), count)
        chosen = actual[valid]
        assert len(chosen.unique()) == count, (row, "duplicate index")
        assert bool((chosen < len(score)).all()), (row, "out of range")
        selected = score[chosen]
        gold = score.topk(count).values
        torch.testing.assert_close(selected.sort(descending=True).values, gold, rtol=0, atol=0)
        expected = torch.full((top,), -torch.inf, dtype=torch.bfloat16)
        expected[valid] = selected.clamp_max(65504).bfloat16()
        torch.testing.assert_close(values[row, 0], expected, rtol=0, atol=0)
    return dict(oracle="FP64 exact dyadic scores; ties allowed only at equal scores",
                rows=len(scores), passed=True)


def provenance(package):
    import importlib.metadata
    root = Path(package.__file__).resolve().parent
    dist = importlib.metadata.distribution("sgl-kernel-npu")
    marker = root / "_indexer_decode_build.json"
    return dict(package=str(root), version=dist.version,
                build=json.loads(marker.read_text()) if marker.exists() else None,
                direct_url=json.loads(dist.read_text("direct_url.json") or "null"))


def kernel_stats(folder, repeats):
    tasks = []
    for file in folder.rglob("kernel_details.csv"):
        with file.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if "mlplightningindexer" in (row.get("Type", "") + row.get("Name", "")).replace("_", "").lower():
                    tasks.append(float(row["Duration(us)"]))
    if len(tasks) != repeats:
        raise RuntimeError(f"Expected {repeats} Indexer tasks, found {len(tasks)} under {folder}")
    return dict(tasks=len(tasks), mean_us=sum(tasks) / repeats,
                min_us=min(tasks), max_us=max(tasks))


def run(a):
    # Register this wheel's CANN vendor before initializing the device.
    import sgl_kernel_npu
    import torch_npu

    metadata = provenance(sgl_kernel_npu)
    if a.require_root and not Path(metadata["package"]).is_relative_to(a.require_root.resolve()):
        raise RuntimeError(f"Wrong kernel package imported: {metadata['package']}")
    if not metadata["build"] or metadata["build"].get("variant") != a.variant:
        raise RuntimeError("Wrong/missing A/B build marker; use build_decode.sh base|decode")
    metadata.update(torch=torch.__version__, torch_npu=torch_npu.__version__,
                    variant=a.variant, seed=a.seed, repeats=a.repeats,
                    checks=a.checks, suite=a.suite, cache_banks=a.banks,
                    graph_check=a.graph_check,
                    metric="NPU profiler kernel task time; not TPOT",
                    schema=str(torch.ops.npu.mlp_lightning_indexer._schemas))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("INDEXER_PROVENANCE", json.dumps(metadata), flush=True)
    torch.npu.set_device(a.device)
    device = torch.device(f"npu:{a.device}")
    records, saved = [], {}
    for case in cases(a.suite):
        cpu = [make_inputs(case, a.seed + b) for b in range(a.banks)]
        digests = [input_digest(x) for x in cpu]
        refs = [scores_fp64(case, x) for x in cpu]
        gpu = [{k: t.to(device) for k, t in x.items()} for x in cpu]
        init, local = windows(case)

        def invoke(bank, values=True, case_inputs=gpu):
            return torch.ops.npu.mlp_lightning_indexer(
                **case_inputs[bank % a.banks], layout_query="TND", layout_key="PA_BSND",
                sparse_count=case["top"], kv_block_len=1, q_block_len=1,
                init_num=init, local_num=local, sparse_mode=3, return_value=values)

        first = []
        for b in range(a.banks):
            result = tuple(t.cpu() for t in invoke(b))
            check_output(result, refs[b], case["top"])
            assert torch.equal(invoke(b, False)[0].cpu(), result[0]), "return_value=False differs"
            first.append(result)
        # Alternate different inputs across launches to exercise workspace reuse.
        for i in range(a.checks):
            b = i % a.banks
            result = tuple(t.cpu() for t in invoke(b))
            if not all(torch.equal(t, ref) for t, ref in zip(result, first[b])):
                raise RuntimeError(f"Non-deterministic result: {case['name']}, iteration {i}")
        if a.graph_check:
            # Follow the repo's graph tests: warm up, capture on a private
            # stream, then change inputs in place between replays.
            staging = {k: t.clone() for k, t in gpu[0].items()}
            graph = torch.npu.NPUGraph()
            stream = torch.npu.Stream()
            torch.npu.synchronize()
            with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
                graph_ids = torch.ops.npu.mlp_lightning_indexer(
                    **staging, layout_query="TND", layout_key="PA_BSND",
                    sparse_count=case["top"], kv_block_len=1, q_block_len=1,
                    init_num=init, local_num=local, sparse_mode=3, return_value=False)[0]
            torch.npu.synchronize()
            for i in range(a.checks):
                b = i % a.banks
                for key in staging:
                    staging[key].copy_(gpu[b][key])
                torch.npu.synchronize()
                graph.replay()
                assert torch.equal(graph_ids.cpu(), first[b][0]), (case["name"], "graph", i)
            del graph, graph_ids, staging, stream
        saved[case["name"]] = first
        torch.save(saved, a.out / "outputs.pt")
        print("INDEXER_CHECK", json.dumps(dict(case=case["name"], passed=True,
              banks=a.banks, repeated_checks=a.checks, graph_checked=a.graph_check,
              input_sha256=digests)), flush=True)
        for i in range(a.warmup):
            invoke(i, False)
        torch.npu.synchronize()
        folder = a.out / case["name"]
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
            with_stack=False, record_shapes=True,
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(folder)),
        ) as prof:
            invoke(0, False)
            torch.npu.synchronize()
            prof.step()
            for i in range(a.repeats):
                invoke(i, False)
            torch.npu.synchronize()
            prof.step()
        record = dict(case=case, input_sha256=digests,
                      check_pass=True, **kernel_stats(folder, a.repeats))
        records.append(record)
        (a.out / "summary.json").write_text(json.dumps(records, indent=2))
        print("INDEXER_PROFILE", json.dumps(record), flush=True)
        del gpu, cpu, refs, invoke
        torch.npu.empty_cache()


def compare(a):
    bm, om = [json.loads((p / "metadata.json").read_text()) for p in (a.base, a.decode)]
    for key in ("seed", "suite", "cache_banks", "torch", "torch_npu", "schema", "graph_check"):
        assert bm[key] == om[key], (key, bm[key], om[key])
    assert bm["variant"] == "base" and om["variant"] == "decode"
    assert bm["build"]["git_head"] == om["build"]["git_head"], "Different source revisions"
    outputs = [torch.load(p / "outputs.pt", map_location="cpu", weights_only=True) for p in (a.base, a.decode)]
    summaries = [json.loads((p / "summary.json").read_text()) for p in (a.base, a.decode)]
    assert outputs[0].keys() == outputs[1].keys()
    assert len(summaries[0]) == len(summaries[1]) == len(cases(bm["suite"]))
    for br, opt in zip(*summaries):
        assert br["case"] == opt["case"] and br["input_sha256"] == opt["input_sha256"]
        name = br["case"]["name"]
        assert len(outputs[0][name]) == len(outputs[1][name]) == bm["cache_banks"]
        for b, (old, new) in enumerate(zip(outputs[0][name], outputs[1][name])):
            assert len(old) == len(new) == 2
            for label, x, y in zip(("indices", "values"), old, new):
                count = int((x != y).sum())
                print("INDEXER_DIFF", json.dumps(dict(case=name, bank=b, tensor=label,
                      different_elements=count, elements=x.numel())), flush=True)
                assert count == 0, f"Baseline/decode {label} mismatch; do not use in service"
        print("INDEXER_AB", json.dumps(dict(case=name, exact=True, base_us=br["mean_us"],
              decode_us=opt["mean_us"], change_percent=(opt["mean_us"] / br["mean_us"] - 1) * 100)), flush=True)


def self_test():
    # CPU invariants: full queue vs growing queue, per-core offsets, resets,
    # ties, signed scores, partial tails and fewer than K real candidates.
    for start in (0, 3, 127):
        for tail in (1, 127, 511, 512):
            old = [(-float("inf"), -1)] * 2048
            new = old.copy()
            for j in range(9):
                n = tail if j == 8 else 512
                block = sorted([((i * 37 + j) % 33 - 16, (start + j) * 512 + i)
                                for i in range(n)] + [(-float("inf"), -1)] * (512 - n),
                               key=lambda x: -x[0])
                old = sorted(old + block, key=lambda x: -x[0])[:2048]
                count = j * 512
                safe = j < 4 and block[-1][0] > -torch.finfo(torch.float32).max and (
                    count == 0 or new[count - 1][0] > -torch.finfo(torch.float32).max)
                if j < 4 and n == 512 and safe:
                    merged = sorted(new[:count] + block, key=lambda x: -x[0])
                    new[:count + 512] = merged
                else:
                    new = sorted(new + block, key=lambda x: -x[0])[:2048]
                assert old == new, (start, tail, j)
    # Original sentinels must win ties with real -inf scores. Also exercise
    # the next tile after such a fallback, where the warmup prefix is not full.
    old = [(-float("inf"), -1)] * 2048
    new = old.copy()
    for j in range(5):
        block = [(0.0, j * 512 + i) for i in range(256)] + [(-float("inf"), j * 512 + i) for i in range(256, 512)]
        old = sorted(old + block, key=lambda x: -x[0])[:2048]
        count = j * 512
        safe = block[-1][0] > -torch.finfo(torch.float32).max and (
            count == 0 or new[count - 1][0] > -torch.finfo(torch.float32).max)
        if j < 4 and safe:
            new[:count + 512] = sorted(new[:count] + block, key=lambda x: -x[0])
        else:
            new = sorted(new + block, key=lambda x: -x[0])[:2048]
        assert new == old
    case = dict(name="cpu", q=[1, 0, 2], k=[129, 128, 257], heads=2, top=128)
    data = make_inputs(case, 42)
    scores = scores_fp64(case, data)
    assert len(scores) == 4 and scores[1].isneginf().all()
    assert len(input_digest(data)) == 64
    assert torch.equal(data["block_table"], make_inputs(case, 42)["block_table"])
    ids = torch.full((len(scores), 1, 128), -1, dtype=torch.int32)
    vals = torch.full(ids.shape, -torch.inf, dtype=torch.bfloat16)
    for row, score in enumerate(scores):
        num = min(128, int(score.isfinite().sum()))
        chosen = score.topk(num).indices
        ids[row, 0, :num] = chosen.int()
        vals[row, 0, :num] = score[chosen].clamp_max(65504).bfloat16()
    check_output((ids, vals), scores, 128)
    ids[1, 0, 0] = -2
    try:
        check_output((ids, vals), scores, 128)
    except AssertionError:
        pass
    else:
        raise AssertionError("Invalid negative index was accepted")
    print("PASS CPU warmup merge invariants, reset/tail/ties, PA mapping and FP64 reference")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("cpu-self-test")
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True, type=Path)
    c.add_argument("--decode", required=True, type=Path)
    r = sub.add_parser("run")
    r.add_argument("--variant", choices=["base", "decode"], required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--require-root", type=Path)
    r.add_argument("--graph-check", action="store_true")
    r.add_argument("--device", type=int, default=0)
    r.add_argument("--suite", choices=["smoke", "all"], default="all")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--banks", type=int, default=4)
    r.add_argument("--checks", type=int, default=64)
    r.add_argument("--warmup", type=int, default=5)
    r.add_argument("--repeats", type=int, default=64)
    args = p.parse_args()
    if args.command == "cpu-self-test":
        self_test()
    elif args.command == "compare":
        compare(args)
    else:
        if min(args.banks, args.checks, args.warmup, args.repeats) < 1:
            p.error("All repetition counts must be positive")
        run(args)
