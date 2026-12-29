"""Cost model for data movement, vector execution, synchronization and launch tails.
The inference interface receives structural facts, never workload IDs or calibration records.
Service terms are dimensionless proxies. They are not hardware cycle counters.
"""

from math import ceil, prod, log, log1p, fsum, isfinite, exp, sqrt


def features(pool, item, f):
    c = pool["cores"]
    info = pool["info"]
    n = prod(item["grid"])
    waves = ceil(n / c)
    assert n > 0 and c > 0 and f["program_count"] > 0
    active = min(n, c)
    slots = waves * c
    occupied = active / c
    last = n - (waves - 1) * c
    phase = float(waves > 1)
    parallel = n / slots
    odd_wave = (1 - last / c) * phase
    pack = item.get("f", 1)
    extent = max(info.get("sizes") or [info.get("width", 0)])
    tile = max(1, item.get("width", pack * extent))
    scalar = float(bool(info.get("scalar", False)))
    red = float(f["reduce_count"] > 0)
    single = float(item.get("single", False))
    # IR evidence bounds requested GM payload. Cache hits and bank conflicts are fitted.
    sources = info.get("streams", 0) - 1
    if sources < 1:
        sources = info.get("inputs", info.get("reads", 1))
    shared = info.get("shared", 0)
    inp = tile * (sources + shared / pack)
    out = pack if scalar else tile
    read_blocks = ceil(inp / 64)
    write_blocks = ceil(out / 64)
    # Program-normalized counters at the lowest supported IR.
    vr = f["ub_read_bytes"] / (n * 128)
    vw = f["ub_write_bytes"] / (n * 128)
    ub = vr + vw
    issue = (f["compute_ops"] + f["cast_count"] + f["reduce_count"] * 2) / n
    vf = f["vf_calls"] / n
    sync = f["sync_count"] / n
    scalar_move = f["v2s_count"] / n
    loops = f["loop_iterations"] / n
    on_path = f["critical_path_alu"] + 4 * f["critical_path_sfu"]
    live = f["peak_live_vector_bytes"] / 1024
    pressure = f["peak_ub_bytes"] / 253952
    read = 8 + read_blocks
    write = 8 + write_blocks
    vector = max(ub, issue) + 6 * vf + 3 * sync + loops + 2 * on_path
    serial = read + vector + write
    # Charge one complete pipeline fill. Additional waves can overlap the stages
    # only if the native launch has not requested single buffering.
    bound = max(read, vector, write)
    exposed = serial if single else bound
    service = serial + (waves - 1) * exposed
    hbm = n * (read + write) / c
    boundary = ub / max(1, read_blocks + write_blocks)
    slope = issue / max(1, read_blocks + write_blocks)
    depth = log1p(on_path)
    vf_work = log1p(vf)
    size = log1p(tile / 512)
    batch = log(waves)
    growth = log(pack)
    scalar_conflict = scalar * log1p(min(active, 32 / pack))
    spills = max(0.0, boundary - 2.0)
    hit = (serial - bound) / serial
    multi = single * phase
    overlap = phase * (1 - single)
    has_fold = float(pack > 1)
    l1 = max(live / 16, pressure)
    warm = log1p(n * (inp + out) / 65536.0)
    traffic = log1p(ub * waves / 128)
    contiguous = log1p(max(tile - 1024, 0) / 1024)
    terms = dict(
        roof=log(max(service, hbm)),
        pipe=log(service),
        fill=log(serial),
        bus=log1p(hbm),
        local=log1p(vector),
        local_waves=log1p(vector * waves),
        issue=log1p(issue * waves),
        critical=log1p(on_path * waves),
        launch=log1p(n),
        occupancy=occupied,
        tail_loss=1 - parallel,
        final_wave=odd_wave,
        turns=batch,
        pack=growth,
        packing=has_fold,
        length=size,
        bytes_per_task=log1p(read + write),
        load_to_store=log(read / write),
        short_load=max(0.0, log(1024 / tile)),
        wide=contiguous,
        wide_multi=contiguous * phase,
        block_critical=log1p(waves * tile / 512),
        overhang=log1p(odd_wave * tile / 512),
        cross=phase,
        single=single,
        serial=multi,
        pipeline=overlap,
        hidden=overlap * hit,
        exposed=multi * hit,
        lost=multi * batch,
        underfull=size * (1 - occupied),
        pressure=pressure,
        peak=log1p(live),
        pressure2=l1 * l1,
        average_vf=vf_work,
        vf=log1p(vf * waves),
        sync=log1p(sync * waves),
        scalar=log1p(scalar_move * waves),
        launch_sync=log1p((6 * vf + 3 * sync) * waves),
        scalar_conflict=scalar_conflict,
        short_write=scalar * occupied,
        line=scalar * log1p(active / pack),
        scalar_parallel=scalar * batch,
        scalar_pack=scalar * growth,
        scalar_packed=scalar * has_fold,
        scalar_hops=scalar * has_fold * batch,
        scalar_tail=scalar * odd_wave,
        scalar_path=scalar * depth,
        scalar_sweep=scalar * size,
        scalar_live=scalar * log1p(live),
        scalar_ub=scalar * traffic,
        scalar_window=scalar * vf_work,
        reduction_pack=red * growth,
        reduction_passes=red * vf_work,
        reduction_size=red * size,
        inter_wave=red * batch,
        tradeoff=red * multi,
        short_reduction=(red - scalar) * growth,
        pack_turns=growth * batch,
        pack_occupancy=growth * occupied,
        pack_pressure=growth * pressure,
        write=log1p(vw * waves),
        read=log1p(vr * waves),
        traffic=traffic,
        intensity=log1p(slope),
        spills=log1p(spills),
        stored=log1p(boundary),
        live_ops=log1p(live * issue / 128),
        live_traffic=log1p(live * ub / 128),
        control_cost=log1p(waves * (loops + vf + sync)),
        resource=log1p(max(ub, issue, 8 * vf) * waves),
        seq_to_width=depth * size,
        tail_work=log1p(vector * odd_wave),
        output_width=log1p(out / 64),
        payload_interaction=warm * log1p(spills),
        size_interaction=size * log1p(spills),
        occupancy_interaction=occupied * log1p(spills),
        overlap_intensity=multi * log1p(slope),
        overlap_work=multi * size,
        overlap_payload=multi * warm,
        overlap_red=multi * red,
        pipeline_pressure=pressure * overlap,
        overlap_spills=multi * log1p(spills),
        sync_per_step=log1p(sync / max(1, vf)),
        launch_path=log1p(vf * on_path),
        task_imbalance=odd_wave * occupied,
        overflow=log1p(max(0.0, tile * waves - 4096) / 4096),
        arith=log1p(f["critical_path_sfu"]) * size,
        vertical=log1p(f["reduce_count"] / n) * growth,
        mask=float(item.get("mask", False)),
        exposed_path=depth * batch,
    )
    assert all(isfinite(v) for v in terms.values())
    return {"svc_" + k: float(v) for k, v in terms.items()}


def log_score(x, fit):
    cols = fit["features"]
    assert len(cols) == len(fit["coef"])
    value = fsum(x[k] * v for k, v in zip(cols, fit["coef"], strict=True))
    assert isfinite(value)
    return value
