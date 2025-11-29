import numpy as np
import scipy.linalg as scla
import matplotlib.pyplot as plt

diagonal = lambda m: scla.det(m - np.diag(m)*np.identity(2)) == 0

product = lambda m1, m2: np.matmul(m1, m2)

inner_product = lambda vec1, vec2: product(np.transpose(vec1), vec2)

def eigenvalues(m, diag):
    if diag:
        eig_val1 = np.real(m[0,0])
        eig_val2 = np.real(m[1,1])
    else:
        tr = np.round(np.trace(m),8)
        det = np.round(scla.det(m),8)
        eig_val1 = np.real(np.round(tr/2 + np.sqrt((tr/2)**2 - det), 8))
        eig_val2 = np.real(np.round(tr/2 - np.sqrt((tr/2)**2 - det), 8))
    return eig_val1, eig_val2

def eigenvectors(m, eig_val1, eig_val2, diag):
    if diag:
        eig_vec1, eig_vec2 = np.hsplit(np.identity(2), 2)
    else:
        rej1, m1 = np.hsplit(m - eig_val1*np.identity(2), 2)
        eig_vec2 = m1/scla.norm(m1)
        rej2, m2 = np.hsplit(m - eig_val2*np.identity(2), 2)
        eig_vec1 = m2/scla.norm(m2)
    return eig_vec1, eig_vec2

def eig_val_var(sig, e_m, pert_m = np.zeros((2,2))):
    ctr = 0
    low_lim = -6
    up_lim = 6.01
    step = 0.01
    n = int((up_lim - low_lim)/step)

    degn_ar = np.arange(low_lim, up_lim, step)
    eig_val = np.arange(2*n, dtype=float).reshape(2,n)
    for i in degn_ar:
        h = e_m*sig[0] + i*sig[3] + pert_m
        diag = diagonal(h)
        eig_val[0, ctr], eig_val[1, ctr] = eigenvalues(h, diag)
        ctr += 1
    return degn_ar, eig_val

def fourier_trick(vec, basis1, basis2):
    basis = np.column_stack((basis1, basis2))
    coeff = inner_product(basis, vec)
    return coeff

def plot_avoided_crossing(sig):
    print("\nAVOIDED CROSSING")
    e_m = 4
    print("\nMean energy: E_m = %s" %e_m)

    degn_ar, eig_val = eig_val_var(sig, e_m)
    fig, ax = plt.subplots(figsize = (8,6))
    ax.plot(degn_ar, eig_val[0,], label='E1')
    ax.plot(degn_ar, eig_val[1,], label='E2')
    ax.set_title("Unperturbed two state quantum system")
    ax.grid()
    ax.legend()
    ax.set_xlabel('Degeneracy: \u0394')
    ax.set_ylabel('Unperturbed energy eigenvalues: E')
    ax.text(0.020, 0.470, 'E_m = %s\nW = 0' %e_m, transform=ax.transAxes,
            bbox=dict(facecolor='white'))
    plt.show()

    pert = 2
    print("\nPerturbation: W = %s" %pert)
    pert_m = np.real(pert)*sig[1] + np.imag(pert)*sig[2]

    degn_ar, eig_val = eig_val_var(sig, e_m, pert_m)
    fig, ax = plt.subplots(figsize = (8,6))
    ax.plot(degn_ar, eig_val[0,], label='E+')
    ax.plot(degn_ar, eig_val[1,], label='E-')
    ax.set_title("Perturbed two state quantum system")
    ax.grid()
    ax.legend()
    ax.set_xlabel('Unperturbed degeneracy: \u0394')
    ax.set_ylabel('Perturbed energy eigenvalues: E')
    ax.text(0.020, 0.470, 'E_m = %s\nW = %s' %(e_m, pert),
            transform=ax.transAxes, bbox=dict(facecolor='white'))
    plt.show()
