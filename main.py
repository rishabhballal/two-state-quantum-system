import numpy as np
import energies
import rabi_osc
import resonance
import bloch_sphere

sig = [np.identity(2), np.array([[0, 1], [1, 0]]), \
    np.array([[0, 0 - 1j], [0 + 1j, 0]]), np.array([[1, 0], [0, -1]])]

print("\nPAULI MATRICES")
print("\n\u03C30:\n", sig[0])
print("\n\u03C31:\n", sig[1])
print("\n\u03C32:\n", sig[2])
print("\n\u03C33:\n", sig[3])
print("\nBloch vector form of the Hamiltonian:")
print("\nH = E_m*\u03C30 + Re(W)*\u03C31 + Im(W)*\u03C32 + \u0394*\u03C33")

energies.plot_avoided_crossing(sig)
rabi_osc.plot_oscillations(sig)
resonance.plot_resonance_curve(sig)
bloch_sphere.plot_logic_gates(sig)
