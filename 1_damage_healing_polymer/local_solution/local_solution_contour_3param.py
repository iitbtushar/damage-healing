#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local solution of a Phase Field Model for Fracture + Healing
@author: tusharmandal, CPMELab, IIT Bombay
"""

# 
from user_defined import *

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
import matplotlib.tri as tri
import matplotlib.ticker as ticker

# -----------------------------
# Phase field model
# -----------------------------
xtol = 1e-36; Alpha_lim = 1 - xtol;
# Macauley bracket: max(x, tol), ensuring the result is never zero
def mac(x, tol=xtol):
    return sp.Piecewise((x, x > 0), (tol, True))
def macnp(x, tol=xtol):
    return np.maximum(x, tol)

## mechanics-polymerisation coupling 
kflagModel = 1
# 0: no coupling - alpha degrades by accumulated damage -- limited reservoir
# 1: alpha degrades through mechanical stress 
# 2: alpha degrades through mechanical stress + accumulated damage -- limited reservoir

### Define key functions
Phi, alpha = sp.symbols("Phi alpha")
if(kflagModel==0): 
    Dd = (1 - Phi)**2
    Dh = Phi**2 * (1-alpha)**2
elif(kflagModel==1):
    Dd = (1 - Phi*(1-alpha)**0.1)**2
    Dh = Phi**2 * (1-alpha)**10
elif(kflagModel==2):
    Dd = (1 - Phi*(1-alpha)**0.1)**2
    Dh = Phi**2 * (1-alpha)**10
    
#
def pfm():
    if(kflagPFMf==0): # AT2
        c0 = 2; 
        g = Phi**2
    if(kflagPFMf==1): # AT1
        c0 = 8./3.; 
        g = Phi; 
    return c0, g
#
# kappa, omega
def pfmParamsF(l0, Gc, c0):
    omega = Gc / l0 / c0
    kappa = 2. * Gc * l0 / c0
    return omega, kappa

### Key function control --------------------------
kflagPFMf = 1 #0: AT2, 1: AT1

# PF model parameters
l0 = 1; Gc = 1.;
c0, g = pfm() 
[omega, kappa] = pfmParamsF(l0, Gc, c0)
print("omega", omega) 



### Key computation controls -------------------
tol = 1e-8 # tolerance
T0 = 1e5 # time period 
tau = T0/10 #0.5 to 5
T01 = T0/10; T02 = T0; # load/unload duration 
nstep1 = 2000; nstep2 = 2000; 
ncycle = 2;
phi0 = 0. # initial damage
fmax = 10.*omega; # amplitude of (mechanical) loading/energy
H0 = 0.5*omega # amplitude of healing activation energy - a fraction of sigc^2/(2E0) = omega/2
#
fname = "data/local_solution" 

## Derivatives
dg = sp.diff(g, Phi)
ddg = sp.diff(dg, Phi)
dDd_dalpha = sp.diff(Dd, alpha)
dDh_dalpha = sp.diff(Dh, alpha)
ddDd_dalpha = sp.diff(dDd_dalpha, alpha)
ddDh_dalpha = sp.diff(dDh_dalpha, alpha)
dDd_dPhi = sp.diff(Dd, Phi)
dDh_dPhi = sp.diff(Dh, Phi)
ddDd_dPhi = sp.diff(dDd_dPhi, Phi)
ddDh_dPhi = sp.diff(dDh_dPhi, Phi)

## numpy functions
g_func = sp.lambdify( (Phi, alpha), g, "numpy")
dg_func = sp.lambdify( (Phi, alpha), dg, "numpy")
ddg_func = sp.lambdify( (Phi, alpha), ddg, "numpy")

Dd_func = sp.lambdify( (Phi, alpha), Dd, "numpy")
dDd_dalpha_func = sp.lambdify( (Phi, alpha), dDd_dalpha, "numpy")
ddDd_dalpha_func = sp.lambdify( (Phi, alpha), ddDd_dalpha, "numpy")
dDd_dPhi_func = sp.lambdify( (Phi, alpha), dDd_dPhi, "numpy")
ddDd_dPhi_func = sp.lambdify( (Phi, alpha), ddDd_dPhi, "numpy")

Dh_func = sp.lambdify( (Phi, alpha), Dh, "numpy")
dDh_dalpha_func = sp.lambdify( (Phi, alpha), dDh_dalpha, "numpy")
ddDh_dalpha_func = sp.lambdify( (Phi, alpha), ddDh_dalpha, "numpy")
dDh_dPhi_func = sp.lambdify( (Phi, alpha), dDh_dPhi, "numpy")
ddDh_dPhi_func = sp.lambdify( (Phi, alpha), ddDh_dPhi, "numpy")

# -----------------------------
# Coupled Problem
# -----------------------------
def coupled_healing_damage(
    ncycle = ncycle,
    T01=T01,
    T02=T02,
    phi0=phi0,
    fmax=fmax,
    H0 = H0,
    tau=tau,
    tol=tol,
    max_iter=100,
    fname = fname
):  
    
    ## log file ---- 
    f_log   = open (fname +".log", 'w' );
    f_log.write("t, f, fd, Phi, alpha \n");
    f_allog   = open (fname +".all.log", 'w' );
    
    ##
    Tmax = ncycle*T01 + (ncycle-1)*T02;
    nsteps = (ncycle)*nstep1 + (ncycle-1)*nstep2
    dtime1 = T01 / nstep1; # dt for loading
    dtime2 = T02 / nstep2; # dt for no loads (healing)
    dtime = dtime1; # initial dt
    dt=dtime;
    T=Tmax;
    
    M0 = 1./(tau*H0) # mobility parameter
    
    ### Utilities
    ## energies -- 
    def energy_mech(f, Phi, alpha):
        return f * Dd_func(Phi, alpha)
    def energy_chem(Phi, alpha, gamma):
        return H0 * Dh_func(Phi, alpha) * gamma
    def energy_frac(Phi, alpha):
        return omega * g_func(Phi, alpha)

    ## energy rate / dissipation -- 
    def dFdalpha(f, Phi, alpha, gamma):
        df = gamma*H0*dDh_dalpha_func(Phi, alpha) + f*dDd_dalpha_func(Phi, alpha)
        return df
    def dFdPhi(f, Phi, alpha, gamma):
        df = dDd_dPhi_func(Phi, alpha)*f + omega*dg_func(Phi, alpha) + gamma*H0*dDh_dPhi_func(Phi, alpha)
        return df
    def dissipation_chem(alpha_dot):
        return alpha_dot**2 / M0
    def dissipation_frac(f, Phi, alpha, gamma, Phi_dot):
        return -dFdPhi(f, Phi, alpha, gamma) * Phi_dot
    
    ## external excitation
    def AmpFunc(t):
        T00 = T01 + T02 # time period 
        phase = t % T00
        # if phase <= T01:
        #     f = (phase / T01);
        #     dtime_new = dtime1;
        # else:
        #     f = 0.;
        #     dtime_new = dtime2;
        if phase <= T01: 
            f = (phase / T01);
        else:
            f = 0.
        #
        phase_n = (t - dtime) % T00
        phase_p = (t + dtime) % T00
        #
        def calc_dtime(phase):
            if phase <= T01: 
                dtime_ = dtime1;
            else:
                dtime_ = dtime2;
            return dtime_
        dtime_new = min(calc_dtime(phase), calc_dtime(phase_n), calc_dtime(phase_p))
        return fmax * f, dtime_new
    
    ## chemical energy
    def energ_chem0(gamma):
        return gamma * H0

    ## solve effective damage
    def solve_Phi(f, gamma, alpha, Phi_lb=0.):
        def residual(Phi):
            return omega * dg_func(Phi, alpha) + dDd_dPhi_func(Phi, alpha) * f + energ_chem0(gamma) * dDh_dPhi_func(Phi, alpha)

        def jac(Phi):
            return omega * ddg_func(Phi, alpha) + ddDd_dPhi_func(Phi, alpha) * f +  energ_chem0(gamma) *  ddDh_dPhi_func(Phi, alpha)

        # --- Solve ---
        sol = root_scalar(residual, fprime=jac, x0=Phi_n, method='newton', xtol=1e-12, rtol=1e-16, maxiter=50)

        # --- enforce bounds + irreversibility ---
        Phi_new = max(Phi_lb, sol.root)   # irreversibility
        Phi_new = np.clip(Phi_new, 0.0, 1.0) # boundness
        return Phi_new
    
   
    ## evaluate absolute damage 
    def eval_phi(Phi, alpha, phi_lb=0.):
        phi = Phi  / macnp(1 - alpha)
        # --- enforce bounds + irreversibility ---
        phi_new = max(phi_lb, phi)   # irreversibility
        phi_new = np.clip(phi_new, 0.0, 1.0) # boundness
        return phi_new

    ## solve polymerisation
    def solve_alpha(Phi, f, gamma, alpha_n=0.):
    
        def residual(alpha):
            return (alpha - alpha_n)/dt + M0 * ( dDh_dalpha_func(Phi, alpha) * energ_chem0(gamma) + dDd_dalpha_func(Phi, alpha) * f )
    
        def jac(alpha):
            return 1.0/dt + M0 * ( ddDh_dalpha_func(Phi, alpha) * energ_chem0(gamma) + ddDd_dalpha_func(Phi, alpha) * f )
    
        # --- Solve ---
        sol = root_scalar(residual, fprime=jac, x0=alpha_n, method='secant', xtol=1e-12, rtol=1e-16, maxiter=50)
        # sol = root_scalar(residual, bracket=[0.0, Alpha_lim], method='brentq', xtol=1e-12, rtol=1e-14, maxiter=50)
    
        # --- enforce bounds ---
        alpha_new = np.clip(sol.root, 0.0, Alpha_lim)
        return alpha_new
    
    ## enforce the effect of limited reservoir
    def eval_Alpha(Alpha_n, d_alpha, gamma):
        if(kflagModel==0):
            Alpha_new = Alpha_n + max(d_alpha, 0) # accumulated damage
            gamma = 1 - Alpha_new
        elif(kflagModel==1):
            Alpha = Alpha_n + gamma * max(d_alpha, 0) # accumulated polymerisation
            gamma = 1 if Alpha < Alpha_lim else 0 # indicator function
            Alpha_new = Alpha_n + gamma * max(d_alpha, 0)
        elif(kflagModel==2):
            Alpha_new = Alpha_n + max(d_alpha, 0) # accumulated damage
            gamma = 1 - Alpha_new

        return Alpha_new, gamma
    
    # -----------------------------
    # Initialization
    # -----------------------------
    ## initialise variables
    phi = phi0
    alpha = 0.
    Phi = phi*(1-alpha)
    Alpha = 0; gamma = 1;

    # Initialise arrays
    t_hist = np.zeros(nsteps+1)
    phi_hist = np.zeros(nsteps+1)
    alpha_hist = np.zeros(nsteps+1)
    Phi_hist = np.zeros(nsteps+1)
    ft_hist = np.zeros(nsteps+1)
    fd_hist = np.zeros(nsteps+1)
    fdot_hist = np.zeros(nsteps+1)
    Alpha_hist = np.zeros(nsteps+1)
    gamma_hist = np.zeros(nsteps+1)
    
    Phi_dot_hist = np.zeros(nsteps+1)
    phi_dot_hist = np.zeros(nsteps+1)
    alpha_dot_hist = np.zeros(nsteps+1)
    
    Emech_hist = np.zeros(nsteps+1)
    Efrac_hist = np.zeros(nsteps+1)
    Echem_hist = np.zeros(nsteps+1)
    Dissipation_chem_hist = np.zeros(nsteps+1)
    Dissipation_frac_hist = np.zeros(nsteps+1)
    dFdalpha_hist = np.zeros(nsteps+1)
    dFdPhi_hist = np.zeros(nsteps+1)
    
    ##
    phi_hist[0] = phi0
    Phi_hist[0] = phi0
    fdot_hist[0] = 0.

    #
    t = 0.; t_n = 0; n = 0;
    # -----------------------------
    # Time loop
    # -----------------------------
    while n < nsteps+1:
        ft, dt = AmpFunc(t)
        t_n = t;
        phi_n = phi; alpha_n = alpha; Phi_n = Phi; Alpha_n = Alpha; # update t_n values
        
        
        
        # print("\nLoad step:{:d}, time: {:.4e}".format(n, t))
        f_allog.write("\nLoad step:{:d}, time: {:.4e}, dt: {:.4e}, f: {:.4e}\n".format(n, t, dt, ft))

        # --- staggered iterations ---
        for k in range(max_iter):
            
            # update variables
            phi_old = phi
            alpha_old = alpha
            Phi_old = Phi
            
            # set the lower-bound for damage states
            phi_lb = phi_n
            Phi_lb = phi_n*(1-alpha)
            
            ## solve for effective damage   
            Phi = solve_Phi(ft, gamma, alpha, Phi_lb)
            d_Phi = Phi - Phi_n
            
            # evaluate absolute damage state
            phi = eval_phi(Phi, alpha, phi_lb)
            d_phi = phi - phi_n
            
            ## alpha 
            alpha = solve_alpha(Phi, ft, gamma, alpha_n)
            d_alpha = (alpha - alpha_n)
            if(kflagModel==0):
                df = d_Phi * alpha
            elif(kflagModel==1):
                df = d_alpha
            elif(kflagModel==2):
                df = d_Phi * alpha
            Alpha, gamma = eval_Alpha(Alpha_n, df, gamma)
            
            
            
            # --- Convergence ---
            err_phi = abs(phi - phi_old);
            err_alpha = abs(alpha_old - alpha);
            err_Phi = abs(Phi_old - Phi);
            err = max(err_phi, err_alpha, err_Phi)
            
            f_allog.write("n: {:d} k:{:d} Alpha:{:.4e}\n".format(n, k, Alpha))
            
            # print("AM iteration:{:d} err: {:.4e}, {:.4e}, {:.4e}".format(k, err_phid, err_alpha, err_chi))
            f_allog.write("AM iteration:{:d} err: {:.4e}, {:.4e}, {:.4e}\n".format(k, err_phi, err_alpha, err_Phi))
            f_allog.write("f: {:.4e}, phi: {:.4e}, alpha: {:.4e}, Phi: {:.4e}\n".format(ft, phi, alpha, Phi))
            

            if err < tol:
                break

        ##
        # --- Final evaluation ---
        fd = ft * Dd_func(Phi, alpha)

        # --- Store ---
        t_hist[n] = t
        phi_hist[n] = phi
        alpha_hist[n] = alpha
        Phi_hist[n] = Phi
        ft_hist[n] = ft
        fd_hist[n] = fd
        Alpha_hist[n] = Alpha
        gamma_hist[n] =  gamma
        
        kflagdt = 1 # to control actual rate or increment
        dtval = dt if kflagdt else 1
        
        Phi_dot_hist[n] = d_Phi/dtval
        phi_dot_hist[n] = d_phi/dtval
        alpha_dot_hist[n] = d_alpha/dtval
        
        Emech_hist[n] = energy_mech(ft, Phi, alpha)
        Efrac_hist[n] = energy_frac(Phi, alpha)
        Echem_hist[n] = energy_chem(Phi, alpha, gamma)
        Dissipation_chem_hist[n] = dissipation_chem(d_alpha/dtval)
        Dissipation_frac_hist[n] = dissipation_frac(ft, Phi, alpha, gamma, d_Phi/dtval) 
        dFdalpha_hist[n] = dFdalpha(ft, Phi, alpha, gamma)
        dFdPhi_hist[n] = dFdPhi(ft, Phi, alpha, gamma)
        
        # write log
        f_log.write("{:.6e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}\n".format(t, ft, fd, phi, alpha, Phi, Alpha, Emech_hist[n], Efrac_hist[n], Echem_hist[n], Dissipation_chem_hist[n], Dissipation_frac_hist[n] ))
        
        # update loop index
        t = t_n + dt
        n += 1
        
    f_log.close() # close the files
    f_allog.close()
    return t_hist, ft_hist, fd_hist, phi_hist, alpha_hist, Phi_hist, Alpha_hist, gamma_hist, Emech_hist, Echem_hist, Efrac_hist, Dissipation_chem_hist, Dissipation_frac_hist, dFdalpha_hist, dFdPhi_hist, Phi_dot_hist,  phi_dot_hist, alpha_dot_hist, nsteps

#####
def get_range(var):
    return np.min(var), np.max(var)



#################################### MAIN code ####################################
f_log   = open (fname +"_contour.log", 'w' );
T02 = T0; # without load duration 
  
## range of parameters
log_H0_min, log_H0_max = np.log10(1e-3)*omega, np.log10(0.5)
log_tau_min, log_tau_max = np.log10(1e-5)*omega, np.log10(1)
log_t0_min, log_t0_max = np.log10(1e-5)*omega, np.log10(1)
N = 30; # number of data points

## initialise lists
X_arr, Y_arr = [], []
alpha_arr, eta_arr, alphadot_arr, chidot_arr, alphadot2_arr, chidot2_arr = [], [], [], [], [], []
H0_arr, tau_arr, t0_arr = [],[],[]; 
    
#=============================================
## evaluate field variables -------
for i in range(N + 1):
    for j in range(N + 1 - i):
        k = N - i - j
        
        # Barycentric relative weights (sum to 1)
        w_H0  = i / N
        w_tau = j / N
        w_t0  = k / N
        
        #
        log_H0  = log_H0_min  + w_H0  * (log_H0_max  - log_H0_min)
        log_tau = log_tau_min + w_tau * (log_tau_max - log_tau_min)
        log_t0  = log_t0_min  + w_t0  * (log_t0_max  - log_t0_min)
        
        # physical values of the parameters
        H0  = 10 ** log_H0 * omega
        tau = 10 ** log_tau * T0
        t0  = 10 ** log_t0 * T0
        
        ## solve physics
        t, ft, fd, phid, alpha, chi, Alpha, gamma, Emech, Echem, Efrac, Dchem, Dfrac, dF_dalpha, dF_dchi, chi_dot, phid_dot, alpha_dot, nsteps = coupled_healing_damage(H0=H0,tau=tau,fmax=10.*omega, T01=t0, T02=T02); 
        ft_min, ft_max  = get_range(ft); 
        
        # Map ternary (x, y, z) coordinates into 2D Cartesian (X, Y) coordinates
        # X=(1,0,0) -> Left base, Y=(0,1,0) -> Right base, Z=(0,0,1) -> Top apex
        X_coord = w_tau + 0.5 * w_t0
        Y_coord = w_t0 * (np.sqrt(3) / 2)
        
        ## Store values
        X_arr.append(X_coord); Y_arr.append(Y_coord);
        #
        H0_arr.append(H0); tau_arr.append(tau); t0_arr.append(t0); 
        #
        alpha_ = alpha[nstep1+nstep2]
        alpha_arr.append(alpha_)
        #
        fd1 = np.max(fd[0:nstep1]); 
        fd2 = np.max(fd[nstep1+nstep2:nstep1+nstep2+nstep1]);
        eta_arr.append(fd2/fd1)
        # rates in the unload phase
        dadt = np.average(alpha_dot[nstep1:nstep1+10])
        dchidt = np.average(chi_dot[nstep1:nstep1+10])
        alphadot_arr.append(dadt)
        chidot_arr.append(dchidt)
        # rates in the reloading phase
        dadt = np.average(alpha_dot[nstep1+nstep2:nstep1+nstep2+10])
        dchidt = np.average(chi_dot[nstep1+nstep2:nstep1+nstep2+10])
        alphadot2_arr.append(dadt)
        chidot2_arr.append(dchidt)
        msg = f"H0: {H0/omega:.1e}, tau: {tau/T0:.2e}, t0: {t0/T0:.2e}, fd: {fd2/omega:.2f} {fd1/omega:.2f}, alpha: {alpha_:.2f}, dadt:{dadt:.2e}"
        print(msg)
        f_log.write(msg + "\n")
            

# Convert collected lists to numpy arrays
X_arr = np.array(X_arr); Y_arr = np.array(Y_arr);
H0_arr = np.array(H0_arr); tau_arr = np.array(tau_arr); t0_arr = np.array(t0_arr); 
alpha_arr = np.array(alpha_arr)
eta_arr   = np.array(eta_arr) 
alphadot_arr   = np.array(alphadot_arr) 
alphadot2_arr   = np.array(alphadot2_arr) 
chidot_arr   = np.array(chidot_arr) 
chidot2_arr   = np.array(chidot2_arr) 
     

############ contour plot ----------------------------
# -------------------------
# Global font settings
# -------------------------
plt.rcParams.update({
    "font.size": 16,          # default text size
    "axes.labelsize": 20,     # xlabel and ylabel
    "axes.titlesize": 20,     # title
    "xtick.labelsize": 16,    # x tick labels
    "ytick.labelsize": 16,    # y tick labels
    "legend.fontsize": 16,
    "figure.titlesize": 22,
})

##
# kflag #0: Alpha; 1: eta, 2: alpha_dot, 3: Phi_dot, 4: alpha_dot, 5: Phi_dot
for kflag in range(6):
    if(kflag==0):
        F = alpha_arr; flabel = r"$\bar\alpha$ [-]"
        filename = "pdf/local_solution_contour_3param.pdf";
        # vmin=0.8; vmax=1;
        vmin=np.min(F); vmax=np.max(F);
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.2f')
    if(kflag==1):
        F = eta_arr; flabel = r"$\eta$ [-]"
        filename = "pdf/local_solution_contour_3param_eta.pdf";
        vmin=np.min(F); vmax=np.max(F);
        #vmin=0.1; vmax=0.65;
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.2f')
    if(kflag==2):
        F=alphadot_arr; flabel = r"$\dot\alpha$ [s$^{-1}$]"
        filename = "pdf/local_solution_contour_3param_alphadot.pdf";
        vmin=np.min(F); vmax=np.max(F);
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.1e')
    if(kflag==3):
        F = chidot_arr; flabel = r"$\dot\Phi$ [s$^{-1}$]"
        filename = "pdf/local_solution_contour_3param_Phidot.pdf";
        vmin=np.min(F); vmax=np.max(F);
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.1e')
    if(kflag==4):
        F = alphadot2_arr; flabel = r"$\dot\alpha$ [s$^{-1}$]"
        filename = "pdf/local_solution_contour_3param_alphadot2.pdf";
        vmin=np.min(F); vmax=np.max(F);
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.1e')
    if(kflag==5):
        F = chidot2_arr; flabel = r"$\dot\Phi$ [s$^{-1}$]"
        filename = "pdf/local_solution_contour_3param_Phidot2.pdf";
        vmin=np.min(F); vmax=np.max(F);
        vmin=0; 
        levels = np.linspace(vmin, vmax, 11)
        sformat = ticker.FormatStrFormatter('%.1e')
    #
    sxlabel = r"$H_0/\omega=1$"
    sylabel = r"$\tau/T_0=1$"
    szlabel = r"$t_0/T_0=1$"
    # -------------------------
    # 2D contour plot
    # -------------------------
    
    fig, ax = plt.subplots(figsize=(7, 6))
    triangulation = tri.Triangulation(X_arr, Y_arr)
    contour = ax.tricontourf(triangulation, F, cmap='jet', levels=levels, vmin=vmin, vmax=vmax, extend='both') #  
    
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3)/2], [0, 0]])
    ax.plot(corners[:, 0], corners[:, 1], color='black', linewidth=1.5)
    
    # ax.text(0, -0.04, sxlabel, fontsize=16, fontweight='bold', ha='center')
    # ax.text(1, -0.04, sylabel, fontsize=16, fontweight='bold', ha='center')
    # ax.text(0.5, (np.sqrt(3)/2) + 0.03, szlabel, fontsize=16, fontweight='bold', ha='center')
    
    ax.set_aspect('equal')
    ax.axis('off')
    # plt.colorbar(contour, ax=ax, orientation='horizontal', pad=0.08, shrink=0.8, label=flabel)
    plt.colorbar(contour, label=flabel, pad=0.08, shrink=0.6, format=sformat)
    
    
    plt.tight_layout()
    plt.savefig(filename, format="pdf", bbox_inches="tight")
    #plt.show()

f_log.close()