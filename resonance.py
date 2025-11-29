import numpy as np
import scipy.integrate as scin
import matplotlib.pyplot as plt
import energies

def plot_resonance_curve(sig):
    print("\nRESONANCE CURVE")

    e_m = 4
    degn = 1
    h = e_m*sig[0] + degn*sig[3]

    diag = energies.diagonal(h)
    e1, e2 = energies.eigenvalues(h, diag)
    freq21 = np.round((e1 - e2), 4)
    print("\nResonant frequency: \u03C90 =", freq21)

    amp_p = 1

    fig, ax = plt.subplots(figsize = (8,6))
    freq_dr = np.arange(freq21-5, freq21+5.1, 0.1)
    n = len(freq_dr)
    amp_g = np.arange(n, dtype=float)

    ctr = 0
    while ctr < n:
        low_lim = 0
        up_lim = 1.01*np.pi
        dt = 0.01*np.pi
        t = np.arange(low_lim, up_lim, dt)

        def differential(t, f):
            a = complex(0,1)*(freq21 - freq_dr[ctr])
            b = amp_p**2/4
            x, y = f
            dfdt = [y, a*y - b*x]
            return dfdt

        init = [complex(0,0), complex(0,-1)*amp_p/2]
        c2 = scin.solve_ivp(differential, (low_lim, up_lim),
                            init, t_eval = t)
        p2 = np.real(np.conjugate(c2.y)*c2.y)

        amp_g[ctr] = np.max(p2[0,:])
        ctr += 1

    ax.plot(freq_dr, amp_g, color='C4')
    ax.set_title('Resonance')
    ax.grid()
    ax.set_xlabel('Driving frequency: \u03C9')
    ax.set_ylabel('Transition probability: P')
    ax.text(0.872, 0.912, '\u03C90 = %s \nA = %s' %(freq21, amp_p),
            transform=ax.transAxes, bbox=dict(facecolor='white'))
    plt.show()
