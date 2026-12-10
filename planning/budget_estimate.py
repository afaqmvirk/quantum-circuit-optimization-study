"""Estimate circuit sizes, tokens, API cost and compute time for the planned study.

Builds a stand-in for the 100-circuit main set with the planned size mix (80 circuits with
6-24 qubits, 20 with 32-40; 1-4 Trotter steps or layers), and measures the gate-list JSON in
the pilot's prompt format at both starting points: the circuit as built (Toffolis kept whole)
and an optimized circuit (Qiskit level 3, standing in for the best conventional output). Token and cost figures use the assumptions
listed under ASSUMPTIONS; change them there.
"""
import json, math, random, statistics as st, time
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.circuit.library import real_amplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
from qiskit.synthesis.arithmetic import adder_ripple_c04, adder_ripple_v95, adder_qft_d00

random.seed(4906)
BASIS = ["cx", "u"]

# ---------------------------------------------------------------- ASSUMPTIONS
TOKENS_PER_CHAR = 0.64          # fitted on pilot prompts (gate-list JSON)
SYSTEM_TOKENS = 400             # system prompt + instructions
FEEDBACK_TOKENS = 80
REASONING_R1 = 16_000           # reasoning tokens, first submission (pilot: 2.5-8k at medium on <=100 gates)
REASONING_R2 = 8_000            # reasoning tokens, revision
PRICES = {                      # USD per million tokens (input, output), standard tier, list prices December 2026
    "GPT-6.1-Sol": (2.00, 10.00),
    "Claude Opus 5.5": (4.00, 20.00),
    "Gemini 4 Neon": (3.00, 15.00),
    "DeepSeek-V4-Pro-0813 (hosted)": (1.30, 2.60),
    "Qwen3-Coder-30B (local)": (0.0, 0.0),
}
STARTS, RUNS = 2, 2              # before optimization, second pass; two runs each on the main set
EXTRA_RUNS, SUBSET = 3, 30       # three more runs (five in all) on a 30-circuit subset, both starts
# ----------------------------------------------------------------------------


def chain(n, kind):
    terms = []
    for i in range(n - 1):
        for p in (["ZZ"] if kind == "zz" else ["XX", "YY", "ZZ"]):
            terms.append((p, [i, i + 1], 1.0))
    for i in range(n):
        terms.append(("X" if kind == "zz" else "Z", [i], 0.7))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def trotter(n, kind, steps, t):
    qc = QuantumCircuit(n)
    gate = PauliEvolutionGate(chain(n, kind), time=t / steps, synthesis=LieTrotter())
    for _ in range(steps):
        qc.append(gate, range(n))
    return qc


def adder(name, bits):
    f = {"c04": lambda b: adder_ripple_c04(b, kind="fixed"),
         "v95": lambda b: adder_ripple_v95(b, kind="fixed"),
         "d00": lambda b: adder_qft_d00(b, kind="fixed")}[name]
    g = f(bits)
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    return qc


def ra(n, ent, reps):
    c = real_amplitudes(n, entanglement=ent, reps=reps)
    return c.assign_parameters([random.uniform(-math.pi, math.pi) for _ in c.parameters])


def size_band(i, total):
    # 80% 6-24, 20% 32-40
    return (6, 24) if i / total < 0.80 else (32, 40)


MAX_GATES = 1500                 # main-set cap after level-0 lowering (full rewrite must fit in output)


def l0_size(qc):
    return len(transpile(qc, basis_gates=BASIS + ["ccx"], optimization_level=0).data)


def make_family(fam, count):
    out = []
    for i in range(count):
        lo, hi = size_band(i, count)
        n = random.randint(lo, hi)
        if fam == "arith":
            kind = ["c04", "v95", "d00"][i % 3]
            q_per_bit = {"c04": 2, "v95": 3, "d00": 2}[kind]
            bits = max(2, (n - 1) // q_per_bit)
            build = lambda k, b=bits, kind=kind: (f"{kind}({b - k})", adder(kind, b - k))
        elif fam == "ham":
            kind = ["zz", "heis"][i % 2]
            steps = random.randint(1, 4); t = random.choice([0.5, 1.0, 2.0])
            build = lambda k, n=n, kind=kind, steps=steps, t=t: (
                f"{kind} n={n} steps={max(1, steps - k)}", trotter(n, kind, max(1, steps - k), t))
        else:
            ent = ["linear", "circular", "full"][i % 3]
            if ent == "full" and n > 12:
                ent = "linear"
            reps = random.randint(1, 4)
            build = lambda k, n=n, ent=ent, reps=reps: (
                f"RA n={n} {ent} reps={max(1, reps - k)}", ra(n, ent, max(1, reps - k)))
        k = 0
        name, qc = build(k)
        while l0_size(qc) > MAX_GATES:
            k += 1
            name, qc = build(k)
        out.append((name, qc))
    return out


def gate_json(qc):
    gates = []
    for ins in qc.data:
        qs = [qc.find_bit(q).index for q in ins.qubits]
        if ins.operation.name in ("cx", "ccx"):
            gates.append([ins.operation.name, *qs])
        else:
            gates.append(["u", qs[0], *[round(float(p) / math.pi, 12) for p in ins.operation.params]])
    return json.dumps(gates, separators=(",", ":"))


# 100 circuits split evenly across the three families; the 20 unseen circuits are built
# from the same generators, so the stand-in covers their sizes too
circuits = make_family("arith", 34) + make_family("ham", 33) + make_family("var", 33)

rows = []
for name, qc in circuits:
    l0 = transpile(qc, basis_gates=BASIS + ["ccx"], optimization_level=0)   # as built, Toffolis whole
    t = time.time()
    l3 = transpile(qc, basis_gates=BASIS, optimization_level=3, seed_transpiler=17)
    rows.append(dict(name=name, n=qc.num_qubits,
                     l0_gates=len(l0.data), l0_cx=l0.count_ops().get("cx", 0),
                     l3_gates=len(l3.data), l3_cx=l3.count_ops().get("cx", 0),
                     l0_chars=len(gate_json(l0)), l3_chars=len(gate_json(l3)),
                     l3_seconds=time.time() - t))

def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]

for key in ("l0_gates", "l3_gates", "l0_cx", "l3_cx"):
    xs = [r[key] for r in rows]
    print(f"{key:9} median {st.median(xs):6.0f}  p90 {pct(xs, .9):6}  max {max(xs):6}")
big = [r for r in rows if r["n"] >= 32]
print("32-40 qubit circuits: max l0 gates", max(r["l0_gates"] for r in big), "max l0 chars", max(r["l0_chars"] for r in big))

# tokens per trial for each starting point (best-conventional start ~ level-3 size)
def trial_tokens(chars):
    c = chars * TOKENS_PER_CHAR
    tin = (SYSTEM_TOKENS + c) + (SYSTEM_TOKENS + c + c + FEEDBACK_TOKENS)   # round 1 + round 2 (resends input + reply)
    tout = REASONING_R1 + c + REASONING_R2 + c
    return tin, tout

per_model_in = per_model_out = 0
for r in rows:
    for chars in (r["l0_chars"], r["l3_chars"]):
        i, o = trial_tokens(chars); per_model_in += RUNS * i; per_model_out += RUNS * o
# repeated runs on a 30-circuit subset at the second-pass start
subset = random.sample(rows, SUBSET)
for r in subset:
    for chars in (r["l0_chars"], r["l3_chars"]):
        i, o = trial_tokens(chars); per_model_in += EXTRA_RUNS * i; per_model_out += EXTRA_RUNS * o
trials = len(rows) * STARTS * RUNS + SUBSET * STARTS * EXTRA_RUNS
print(f"\ntrials per model {trials}; per model {per_model_in/1e6:.1f}M input, {per_model_out/1e6:.1f}M output tokens")
print(f"mean per trial {per_model_in/trials:,.0f} in / {per_model_out/trials:,.0f} out")
total = 0
for m, (pi, po) in PRICES.items():
    c = per_model_in / 1e6 * pi + per_model_out / 1e6 * po
    total += c
    print(f"  {m:32} ${c:8,.0f}")
print(f"  {'total (standard tier)':32} ${total:8,.0f}   batch tier where offered: ~${total/2:,.0f}")

# largest prompt
mx = max(rows, key=lambda r: r["l0_chars"])
print(f"largest prompt: {mx['name']} {mx['l0_chars']*TOKENS_PER_CHAR:,.0f} tokens of circuit")

# local model time: assume 40 output tok/s
local_out = per_model_out - trials * (REASONING_R1 + REASONING_R2)   # Qwen3-Coder does not reason
print(f"local Qwen (no reasoning) at 40 tok/s: {local_out/1e6:.1f}M tokens, {local_out/40/3600:.0f} h generation")
hi = sum(per_model_in / 1e6 * pi + (per_model_out + trials * (REASONING_R1 + REASONING_R2)) / 1e6 * po for pi, po in PRICES.values())
print(f"if reasoning doubles: ${hi:,.0f}")

# QUESO CPU time
queso = len(rows) * (10 + 180 + 1800)                       # three budgets from the best pipeline output
comp = (len(PRICES) * trials + len(rows)) * 180              # 180 s from every model output, and from each best output
print(f"QUESO searches: {queso/3600:.0f} CPU-hours; complementarity at most {comp/3600:.0f} CPU-hours")
json.dump(rows, open(__import__("pathlib").Path(__file__).with_name("budget_rows.json"), "w"), indent=1)
