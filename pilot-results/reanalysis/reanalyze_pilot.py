"""Re-analyse the 12-circuit pilot in response to the supervisor's comments.

1. Per-circuit breakdown (raw / qiskit3 / tket / GPT round 1 / GPT after revision).
2. Do conventional pipelines recover GPT's adder savings?
   A. Qiskit level 3 at the CCX level, then decompose and level 3 again
   B. A + tket FullPeepholeOptimise
   C. PyZX full_reduce + extract + tket cleanup (on qiskit3 input, and on A)
   D. Relative-phase Toffoli for compute/uncompute CCX pairs (manual, known trick)
Every output is checked against the original unitary up to global phase.
"""
import json, sys, time, math, re
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.synthesis.arithmetic import adder_ripple_c04, adder_ripple_v95
from pytket import Circuit as TkCircuit, OpType
from pytket.passes import FullPeepholeOptimise, RemoveRedundancies
import pyzx as zx

ROOT = Path(__file__).resolve().parent.parent
cases = {c["id"]: c for c in json.load(open(ROOT / "cases.json"))}
BASIS = ["cx", "u"]


def from_gates(n, gates):
    qc = QuantumCircuit(n)
    for g in gates:
        name, *args = g
        if name == "cx":
            qc.cx(args[0], args[1])
        elif name in ("rx", "ry", "rz", "p"):
            getattr(qc, name)(args[1] * math.pi, args[0])
        elif name == "u":
            qc.u(*(a * math.pi for a in args[1:]), args[0])
        else:
            getattr(qc, name)(args[0])
    return qc


def stats(qc):
    qc = transpile(qc, basis_gates=BASIS, optimization_level=0)
    ops = qc.count_ops()
    cx = ops.get("cx", 0)
    total = sum(v for k, v in ops.items() if k not in ("barrier",))
    # CX depth: depth counting only cx gates
    cxdepth = qc.depth(filter_function=lambda i: i.operation.name == "cx")
    return dict(cx=cx, total=total, cx_depth=cxdepth)


def equiv(a, b):
    return Operator(a).equiv(Operator(b), atol=1e-8)


def build_adder(variant):
    m = re.match(r"adder_ripple_(c04|v95)\((\d+), kind='(\w+)'\), wires=\[([\d, ]+)\]", variant)
    fam, nbits, kind, wires = m.group(1), int(m.group(2)), m.group(3), [int(w) for w in m.group(4).split(",")]
    f = adder_ripple_c04 if fam == "c04" else adder_ripple_v95
    gate = f(nbits, kind=kind)
    qc = QuantumCircuit(len(wires))
    qc.compose(gate, qubits=wires, inplace=True)
    return qc


def to_tket(qc):
    qc = transpile(qc, basis_gates=["cx", "u", "ccx"], optimization_level=0)
    tk = TkCircuit(qc.num_qubits)
    for ins in qc.data:
        qs = [qc.find_bit(q).index for q in ins.qubits]
        nm = ins.operation.name
        if nm == "cx":
            tk.CX(*qs)
        elif nm == "ccx":
            tk.CCX(*qs)
        elif nm == "u":
            th, ph, la = (float(p) / math.pi for p in ins.operation.params)
            tk.add_gate(OpType.U3, [th, ph, la], qs)
    return tk


def from_tket(tk):
    from pytket.passes import AutoRebase
    tk = tk.copy()
    AutoRebase({OpType.CX, OpType.U3}).apply(tk)
    qc = QuantumCircuit(tk.n_qubits)
    for cmd in tk.get_commands():
        qs = [q.index[0] for q in cmd.qubits]
        if cmd.op.type == OpType.CX:
            qc.cx(*qs)
        elif cmd.op.type == OpType.U3:
            th, ph, la = (float(p) * math.pi for p in cmd.op.params)
            qc.u(th, ph, la, qs[0])
        else:
            raise ValueError(cmd.op.type)
    qc.global_phase = float(tk.phase) * math.pi
    return qc


def tket_fpo(qc):
    tk = to_tket(qc)
    FullPeepholeOptimise(allow_swaps=False).apply(tk)
    return from_tket(tk)


def pyzx_pipeline(qc):
    q = transpile(qc, basis_gates=["cx", "u3"], optimization_level=0)
    # PyZX reads QASM 2
    from qiskit import qasm2
    zc = zx.Circuit.from_qasm(qasm2.dumps(q))
    g = zc.to_graph()
    zx.full_reduce(g)
    ext = zx.extract_circuit(g.copy()).to_basic_gates()
    ext = zx.basic_optimization(ext)
    out = QuantumCircuit.from_qasm_str(ext.to_qasm())
    return tket_fpo(out)


def ccx_level_l3(hi):
    """Optimise with CCX still intact, then lower and re-optimise."""
    a = transpile(hi, basis_gates=["cx", "u", "ccx"], optimization_level=3, seed_transpiler=17)
    return transpile(a, basis_gates=BASIS, optimization_level=3, seed_transpiler=17), a


def rccx_pairs(qc_ccx):
    """Known trick: replace a CCX compute/uncompute pair with relative-phase
    Toffolis (3 CX each) when the pair brackets only gates that commute with
    the phase difference. Here we try every pair greedily and keep it if the
    full circuit is still equivalent."""
    data = list(qc_ccx.data)
    idx = [i for i, ins in enumerate(data) if ins.operation.name == "ccx"]
    best = qc_ccx
    used = set()
    for i in idx:
        for j in idx:
            if j <= i or i in used or j in used:
                continue
            if [qc_ccx.find_bit(q).index for q in data[i].qubits] != [qc_ccx.find_bit(q).index for q in data[j].qubits]:
                continue
            trial = QuantumCircuit(qc_ccx.num_qubits)
            trial.global_phase = best.global_phase
            cur = list(best.data)
            for k, ins in enumerate(cur):
                qs = [best.find_bit(q).index for q in ins.qubits]
                if k == i:
                    trial.rccx(*qs)
                elif k == j:
                    trial.rccx(*qs)  # rccx is self-inverse
                else:
                    trial.append(ins.operation, qs)
            if equiv(trial, qc_ccx):
                best = trial
                used |= {i, j}
                break
    return transpile(best, basis_gates=BASIS, optimization_level=3, seed_transpiler=17)


def model_rounds(model, cid, cond):
    p = ROOT / model / f"{cid}-{cond}.json"
    d = json.load(open(p))
    start = cases[cid][cond]["cx"]
    out = []
    best = start
    for at in d["attempts"]:
        if at["status"] == "verified":
            best = min(best, at["cx"])
        out.append(dict(best=best, cx=at.get("cx"), total=at.get("total"), depth=at.get("depth"), status=at["status"]))
    return out


rows = []
for cid, c in cases.items():
    r = dict(id=cid, family=c["family"], n=c["n"], variant=c["variant"],
             raw=c["raw"]["cx"], q3=c["qiskit3"]["cx"], tket=c["tket"]["cx"],
             q3_total=c["qiskit3"]["total"], tket_total=c["tket"]["total"])
    for cond in ("qiskit3", "raw"):
        g = model_rounds("gpt-5.6-sol", cid, cond)
        r[f"gpt_{cond}_r1"] = g[0]["best"]
        r[f"gpt_{cond}_r2"] = g[-1]["best"]
        # stats of the best verified attempt
        ver = [a for a in g if a["status"] == "verified"]
        if ver:
            b = min(ver, key=lambda a: a["cx"])
            r[f"gpt_{cond}_total"] = b["total"]
    rows.append(r)

# Alternative conventional pipelines on adders
for r in rows:
    c = cases[r["id"]]
    q3 = from_gates(c["n"], c["qiskit3"]["gates"])
    ref = from_gates(c["n"], c["raw"]["gates"])
    assert equiv(q3, ref)
    res = {}
    t = time.time(); f = tket_fpo(q3); assert equiv(f, ref); res["q3+tketFPO"] = stats(f)
    try:
        z = pyzx_pipeline(q3); assert equiv(z, ref), "pyzx mismatch"; res["q3+pyzx+tket"] = stats(z)
    except Exception as e:
        res["q3+pyzx+tket"] = f"error: {e}"
    if c["family"] == "sdk_ripple_adders":
        hi = build_adder(c["variant"])
        if not equiv(hi, ref):
            res["note"] = "rebuild mismatch"
        else:
            a, a_ccx = ccx_level_l3(hi); assert equiv(a, ref)
            res["ccx_count_before"] = transpile(hi, basis_gates=["cx", "u", "ccx"], optimization_level=0).count_ops().get("ccx", 0)
            res["ccx_count_after_L3"] = a_ccx.count_ops().get("ccx", 0)
            res["ccxL3"] = stats(a)
            b = tket_fpo(a); assert equiv(b, ref); res["ccxL3+tketFPO"] = stats(b)
            try:
                z = pyzx_pipeline(a); assert equiv(z, ref); res["ccxL3+pyzx+tket"] = stats(z)
            except Exception as e:
                res["ccxL3+pyzx+tket"] = f"error: {e}"
            rc = rccx_pairs(a_ccx); assert equiv(rc, ref)
            res["ccxL3+rccx_pairs"] = stats(rc)
            rc2 = tket_fpo(rc); assert equiv(rc2, ref); res["ccxL3+rccx_pairs+tketFPO"] = stats(rc2)
    r["alt"] = res
    print(r["id"], json.dumps(res), flush=True)

json.dump(rows, open(Path(__file__).resolve().parent / "reanalysis.json", "w"), indent=1)
