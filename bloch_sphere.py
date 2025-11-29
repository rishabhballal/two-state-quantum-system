import numpy as np
import scipy.integrate as scin
import matplotlib.pyplot as plt
import matplotlib.lines as lines
import energies

print("\nBLOCH SPHERE REPRESENTATION OF QUANTUM LOGIC GATES")

def bloch_sphere(bl_vec, title):
    theta_sph = np.arange(0, 1.01*np.pi, 0.01*np.pi)
    phi_sph = np.arange(0, 2.01*np.pi, 0.01*np.pi)
    u, v = np.meshgrid(theta_sph, phi_sph)
    x = np.sin(u)*np.cos(v)
    y = np.sin(u)*np.sin(v)
    z = np.cos(u)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(x, y, z, color='c', rstride=10, cstride=10, alpha=0.1)
    def wireframe():
        theta = np.arange(0, 2*np.pi, 0.01*np.pi)
        x, y = np.cos(theta), np.sin(theta)
        ax.plot(x, y, 0, zdir='x', color='c', linestyle=(0, (5, 1)))
        ax.plot(x, y, 0, zdir='y', color='c', linestyle=(0, (5, 1)))
        ax.plot(x, y, 0, zdir='z', color='c', linestyle=(0, (5, 1)))
    wireframe()
    ax.text(0, -0.1, 1.1, '|\u03C71>')
    ax.text(0, -0.1, -1.2, '|\u03C72>')

    for i in range(len(bl_vec)):
        if(i%10 == 0):
            if(i == 0):
                color, alr = 'r', 0.3
            elif(i == len(bl_vec)-1):
                color, alr = 'k', 0.3
            else:
                color, alr = 'b', 0.2
            ax.quiver(0, 0, 0, bl_vec[i][0], bl_vec[i][1], bl_vec[i][2],
                      arrow_length_ratio=alr, color=color, linestyle='solid')

    ticks = np.arange(-1, 1.5, 0.5)
    ax.set_title(title)
    cust_leg = np.array([lines.Line2D([0], [0], color='r'),
                         lines.Line2D([0], [0], color='b'),
                         lines.Line2D([0], [0], color='k')])
    labels = np.array(['Initial', 'Rotation', 'Final'])
    ax.legend(cust_leg, labels, loc='best')
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=25, azim=25)
    plt.show()

expectation = lambda op, psi: np.real(energies.inner_product(psi, energies.product(op, psi)))

pulse = lambda freq, lim: lim/freq

def initial(i, sig):
    psi_init = np.hsplit(np.identity(2), 2)[i]
    u = int(expectation(sig[1], psi_init)[0,0])
    v = int(expectation(sig[2], psi_init)[0,0])
    w = int(expectation(sig[3], psi_init)[0,0])
    return u, v, w

def solver(up_lim, delta, amp, freq, u, v, w, init):
    def differential(t, f):
        x, y = f
        dfdt = [y, -freq**2*x]
        return dfdt

    time = np.arange(0, 1.01*up_lim, 0.01*up_lim)
    sol = scin.solve_ivp(differential, [0, 1.01*up_lim],
                         init, t_eval = time)
    t = sol.t
    v = sol.y

    dt = 0.01*up_lim
    bl_vec = []
    i = 0
    while(i < len(t)):
        bl_vec.append([u, v[0,i], w])

        du = -delta*v[0,i]*dt
        u += du
        dw = amp*v[0,i]*dt
        w += dw

        i += 1
    return bl_vec

def plot_logic_gates(sig):
    print("\nPauli X gate through resonant driving: bit flip")
    delta = 0
    amp = 1
    freq = np.sqrt(delta**2 + amp**2)

    pi_pulse = pulse(freq, np.pi)

    u, v, w = initial(0, sig)
    init = [v, -freq]

    bl_vec = solver(pi_pulse, delta, amp, freq, u, v, w, init)

    bloch_sphere(bl_vec, 'Bloch sphere: Pauli X gate')

    print("\nHadamard gate : superposition of bits")
    delta = 1
    amp = 1
    freq = np.sqrt(delta**2 + amp**2)

    pi_pulse = pulse(freq, np.pi)

    u, v, w = initial(0, sig)
    init = [v, -amp]

    bl_vec = solver(pi_pulse, delta, amp, freq, u, v, w, init)

    bloch_sphere(bl_vec, 'Bloch sphere : Hadamard gate')

    print("\nPauli Z gate through free precession : phase flip")
    delta = 1
    amp = 0
    freq = np.sqrt(delta**2 + amp**2)

    pi_pulse = pulse(freq, np.pi)

    temp = np.rint(bl_vec[-1])
    u, v, w = temp[0], temp[1], temp[2]

    init = [v, freq]
    bl_vec = solver(pi_pulse, delta, amp, freq, u, v, w, init)

    bloch_sphere(bl_vec, 'Bloch sphere : Pauli Z gate')
