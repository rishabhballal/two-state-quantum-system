import numpy as np
import scipy.integrate as scin
import matplotlib.pyplot as plt
import energies

def time_indep(sig, e_m, degn_ar, pert_ar, chi, flag1):
    psi_init = chi[0]
    fig, ax = plt.subplots(figsize = (8,6))

    for i in range(len(degn_ar)):
        pert_m = np.real(pert_ar[i])*sig[1] + np.imag(pert_ar[i])*sig[2]
        h = e_m*sig[0] + degn_ar[i]*sig[3] + pert_m
        diag = energies.diagonal(h)
        e_p, e_n = energies.eigenvalues(h, diag)
        psi1, psi2 = energies.eigenvectors(h, e_p, e_n, diag)
        c = energies.fourier_trick(psi_init, psi1, psi2)

        low_lim = 0
        up_lim = 0.502*np.pi
        step = 0.002*np.pi

        t = np.arange(low_lim, up_lim, step)
        n = len(t)
        p2 = np.arange(n, dtype=float)

        flag = 0
        ctr = 0
        while ctr < n:
            u_p = np.exp((complex(0,-1)*e_p*t[ctr]))
            u_n = np.exp((complex(0,-1)*e_n*t[ctr]))
            psi = c[0]*u_p*psi1 + c[1]*u_n*psi2
            prob_amp2 = energies.inner_product(chi[1], psi)
            p2[ctr] = np.round(np.real(energies.product(np.conjugate(prob_amp2),
              prob_amp2))[0,0], 4)
            ctr += 1

        if(flag1 == 0):
            color = np.array([0, 2, 3])
            label = '\u0394 = %s' %degn_ar[i]
        elif(flag1 == 1):
            color = np.array([3, 2, 0])
            label = 'W = %s' %pert_ar[i]
        ax.plot(t, p2, label=label, color='C%s' %color[i])

        freq21 = np.round((e_p - e_n), 4)
        print("\nRabi frequency:\n")
        print("\u03A9 = %s" %freq21)

        amp_th = np.round(np.real(pert_ar[i]**2/(degn_ar[i]**2
                                           + pert_ar[i]**2)), 4)
        print("\nMaximum transition probability:\n")
        print("P_max = %s" %amp_th)

    ax.set_title('Rabi oscillations (time-independent perturbation)')
    ax.grid()
    ax.set_xlabel('Time: t')
    ax.set_ylabel('Transition probability: P')
    ax.legend(loc='upper right')
    if(flag1 == 1):
        ax.set_yticks(np.arange(0, 1.1, 0.2))
    if(flag1 == 0):
        str1 = 'E_m = %s\nW = %d' %(e_m, pert_ar[i])
    elif(flag1 == 1):
        str1 = 'E_m = %s\n\u0394 = %d' %(e_m, degn_ar[i])
    ax.text(0.020, 0.912, str1, transform=ax.transAxes,
            bbox=dict(facecolor='white'))
    plt.show()

    flag1 += 1
    return flag1

def time_dep(amp_p, freq21, freq_dr, flag):
    fig, ax = plt.subplots(figsize = (8,6))

    for i in range(len(amp_p)):
        low_lim = 0
        if(flag == 0):
            up_lim = 2.01*np.pi
        elif(flag == 1):
            up_lim = 1.01*np.pi
        dt = 0.01*np.pi
        t = np.arange(low_lim, up_lim, dt)
        n = len(t)

        def differential(t, f):
            a = complex(0,1)*(freq21 - freq_dr[i])
            b = amp_p[i]**2/4
            x, y = f
            dfdt = [y, a*y - b*x]
            return dfdt

        init = [complex(0,0), complex(0,-1)*amp_p[i]/(2)]
        c2 = scin.solve_ivp(differential, (low_lim, up_lim), init, t_eval = t)
        p2 = np.real(np.conjugate(c2.y)*c2.y)

        color = np.array([0, 2, 3])
        if(flag == 0):
            label = '\u03C9 = %1.1f' %freq_dr[i]
        elif(flag == 1):
            label = 'A = %s' %amp_p[i]
        ax.plot(c2.t, p2[0,:], label=label, color='C%s' %color[i])

        freq_th = np.round(np.sqrt((freq21 - freq_dr[i])**2
                                   + amp_p[i]**2), 4)
        print("\nRabi frequency:\n")
        print("\u03A9 = %s" %freq_th)

        amp_th = np.round(amp_p[i]**2/(amp_p[i]**2
                          + (freq21 - freq_dr[i])**2), 4)
        print("\nMaximum transition probability:\n")
        print("P_max = %s" %amp_th)

    ax.set_title('Rabi oscillations (time-dependent perturbation)')
    ax.grid()
    ax.set_xlabel('Time: t')
    ax.set_ylabel('Transition probability: P')
    if(flag == 1):
        ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.legend(loc='upper right')
    if(flag == 0):
        str1 = '\u03C90 = %s\nA = %s' %(freq21, amp_p[i])
    elif(flag == 1):
        str1 = '\u03C90 = %s\n\u03C9 = %1.1f' %(freq21, freq_dr[i])
    ax.text(0.020, 0.912, str1, transform=ax.transAxes,
            bbox=dict(facecolor='white'))
    plt.show()

    flag += 1
    return flag

def plot_oscillations(sig):
    print("\nRABI OSCILLATIONS (TIME-INDEPENDENT PERTURBATION)")
    print("\nUnperturbed eigenstates: \u03C61, \u03C62")
    print("\nPerturbed eigenstates: \u03C81, \u03C82")
    e_m = 4

    degn_ar1 = np.array([0, 2, 4])
    pert_ar1 = 2*np.ones(3)

    degn_ar2 = 2*np.ones(3)
    pert_ar2 = np.array([1, 2, 4])

    chi = np.hsplit(np.identity(2), 2)

    print("\n\u03A8(0) = \u03C61")
    print("\n\u03A8(t) = c1(t)*\u03C81 + c2(t)*\u03C82")

    flag1 = time_indep(sig, e_m, degn_ar1, pert_ar1, chi, 0)
    flag1 = time_indep(sig, e_m, degn_ar2, pert_ar2, chi, flag1)

    print("\nRABI OSCILLATIONS (TIME-DEPENDENT PERTURBATION)")
    print("\n\u03A8(0) = \u03C61")
    print("\n\u03A8(t) = c1(t)*\u03C61 + c2(t)*\u03C62")
    e_m = 4
    degn = 1
    h = e_m*sig[0] + degn*sig[3]

    diag = energies.diagonal(h)
    e1, e2 = energies.eigenvalues(h, diag)
    freq21 = np.round((e1 - e2), 4)
    print("\nResonant frequency: \u03C90 =", freq21)

    print("\nPerturbation: W = (A/2) exp(-i\u03C9t)")

    amp_p1 = np.array([1, 1, 1])
    freq_dr1 = np.array([2, 3, 4])

    amp_p2 = np.array([4, 2, 1])
    freq_dr2 = np.array([4, 4, 4])

    flag = time_dep(amp_p1, freq21, freq_dr1, 0)
    flag = time_dep(amp_p2, freq21, freq_dr2, flag)
