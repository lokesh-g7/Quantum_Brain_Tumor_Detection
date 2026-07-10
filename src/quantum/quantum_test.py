from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

# Create a quantum circuit with 1 qubit
qc = QuantumCircuit(1)

# Apply Hadamard Gate
qc.h(0)

# Measure
qc.measure_all()

# Simulator
sim = AerSimulator()

# Execute
job = sim.run(qc, shots=1024)

result = job.result()

counts = result.get_counts()

print("=" * 50)
print("Quantum Circuit Output")
print("=" * 50)

print(counts)

print("=" * 50)

print(qc.draw())