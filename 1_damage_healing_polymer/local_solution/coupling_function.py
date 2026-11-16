#!/usr/bin/env python3

"""
Generate pdf plots

""" 

# 
from user_defined import *
from matplotlib.ticker import StrMethodFormatter

#############################
import sympy as sp
import numpy as np

# -----------------------------
# Phase field model
# -----------------------------
xtol = 1e-18; Alpha_lim = 1 - xtol;
# Macauley bracket: max(x, tol), ensuring the result is never zero
def mac(x, tol=xtol):
    return sp.Piecewise((x, x > 0), (tol, True))
def macnp(x, tol=xtol):
    return np.maximum(x, tol)

### Define key functions
Phi, alpha, p, q = sp.symbols("Phi alpha p q")
Dd = ( 1 - Phi*(1-alpha)**p )**2
Dh = Phi**2 * (1-alpha)**q

# Symbolic derivatives
dDd_dalpha = sp.diff(Dd, alpha)
dDh_dalpha = sp.diff(Dh, alpha)
ddDd_dalpha = sp.diff(dDd_dalpha, alpha)
ddDh_dalpha = sp.diff(dDh_dalpha, alpha)
dDd_dPhi = sp.diff(Dd, Phi)
dDh_dPhi = sp.diff(Dh, Phi)
ddDd_dPhi = sp.diff(dDd_dPhi, Phi)
ddDh_dPhi = sp.diff(dDh_dPhi, Phi)

##
D_h_np = sp.lambdify(
    (Phi, alpha, q),
    (Dh, dDh_dPhi, dDh_dalpha),
    modules="numpy",
)

D_d_np = sp.lambdify(
    (Phi, alpha, p),
    (Dd, dDd_dPhi, dDd_dalpha),
    modules="numpy",
)

#####
def get_data(Phi, alpha, p=0.1, q=10, kflag=0):
    Dd, dDd_dPhi, dDd_dalpha = D_d_np(Phi, alpha, p);
    Dh, dDh_dPhi, dDh_dalpha = D_h_np(Phi, alpha, q); 
    
    if(kflag==0): y = Dd
    if(kflag==1): y = Dh
    if(kflag==2): y = dDd_dalpha
    if(kflag==3): y = dDh_dalpha
    if(kflag==4): y = dDd_dPhi
    if(kflag==5): y = dDh_dPhi
    
    return y
    
    
#################### Line plots ###########################
Phi_vals = np.linspace(0, 1, 200)
alpha_vals = np.linspace(0, Alpha_lim, 200)
markint = 10; lw = 0.5; ms = 2;

######################################
kflag = 2 # select a tag
#
if (kflag==0):
    x = alpha_vals
    pdfname = "pdf/D_d_vs_alpha.pdf";
    flabely = r"$D_d\;(\Phi=1)$"
    flabelx = r"$\alpha$"
#  
if (kflag==1):
    x = alpha_vals
    pdfname = "pdf/D_h_vs_alpha.pdf";
    flabely = r"$D_h\;(\Phi=1)$"
    flabelx = r"$\alpha$"
#  
if (kflag==2):
    x = alpha_vals
    pdfname = "pdf/D_d_vs_d_alpha.pdf";
    flabely = r"$\partial D_d/ \partial \alpha \;(\Phi=1)$"
    flabelx = r"$\alpha$"
#  
if (kflag==3):
    x = alpha_vals
    pdfname = "pdf/D_h_vs_d_alpha.pdf";
    flabely = r"$\partial D_h/ \partial \alpha \;(\Phi=1)$"
    flabelx = r"$\alpha$"

#=============================================
fig, ax = plt.subplots(1, 1, figsize=set_size('elsevier', fraction=0.5));
plt.grid(True, which="both", axis="x", linewidth=0.5);
plt.grid(True, which="both", axis="y", linewidth=0.5);


############
if(kflag==0):
    y = get_data(1, x, p=1, kflag=kflag)
    ax.plot(x, y, "-ok", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=1$")
    #
    y = get_data(1, x, p=0.5, kflag=kflag)
    ax.plot(x, y, "-sb", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=0.5$")
    #
    y = get_data(1, x, p=0.1, kflag=kflag)
    ax.plot(x, y, "-^r", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=0.1$")


############
if(kflag==1):
    #
    y = get_data(1, x, q=2, kflag=kflag)
    ax.plot(x, y, "-ok", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=2$")
    #
    y = get_data(1, x, q=6, kflag=kflag)
    ax.plot(x, y, "-sb", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=6$")
    #
    y = get_data(1, x, q=10, kflag=kflag)
    ax.plot(x, y, "-^r", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=10$")

############
if(kflag==2):
    y = get_data(1, x, p=1, kflag=kflag)
    ax.plot(x, y, "-ok", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=1$")
    #
    y = get_data(1, x, p=0.5, kflag=kflag)
    ax.plot(x, y, "-sb", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=0.5$")
    #
    y = get_data(1, x, p=0.1, kflag=kflag)
    ax.plot(x, y, "-^r", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$p=0.1$")
    
    ax.set_ylim([-0.2, 10.2])

############
if(kflag==3):
    #
    y = get_data(1, x, q=2, kflag=kflag)
    ax.plot(x, y, "-ok", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=2$")
    #
    y = get_data(1, x, q=6, kflag=kflag)
    ax.plot(x, y, "-sb", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=6$")
    #
    y = get_data(1, x, q=10, kflag=kflag)
    ax.plot(x, y, "-^r", lw=lw, ms=ms, markeredgewidth=lw, markerfacecolor="w", markevery=markint, label=rf"$q=10$")

    ax.set_ylim([-10.2, 0.2])

# 

ax.set_ylabel(flabely);
ax.set_xlabel(flabelx);


# legend
legend = ax.legend(loc="best", ncol=1)
# legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3)
# modify some legend properties
frame = legend.get_frame()
frame.set_edgecolor('k')
frame.set_linewidth(0.5)

plt.tight_layout()
plt.savefig(pdfname, format='pdf')



#################### Contour plot #####################
Phi_vals = np.linspace(0, 1, 50)
alpha_vals = np.linspace(0, Alpha_lim, 50)
PHI, ALPHA = np.meshgrid(Phi_vals, alpha_vals)

######################################
kflag = 1 # 0: Dd; 1: Dh
#
if (kflag==0):
    flabel = r"$D_d$"
    arr = [1, 0.5, 0.1]
    fname = "pdf/contour_D_d_p_"
#
if (kflag==1):
    flabel = r"$D_h$"
    arr = [2, 6, 10]
    fname = "pdf/contour_D_h_q_"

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


# -------------------------
# plot
# -------------------------


for elem in arr:
    plt.figure(figsize=(5, 5))
    
    if(kflag==0): 
        pdfname = fname + str(elem) + ".pdf";
        Z = get_data(PHI, ALPHA, p=elem, kflag=kflag)
    if(kflag==1): 
        pdfname = fname + str(elem) + ".pdf";
        Z = get_data(PHI, ALPHA, q=elem, kflag=kflag)
    
    contour = plt.contourf(PHI, ALPHA, Z, levels=10, cmap='jet')
    #plt.colorbar(contour, label=flabel)
    plt.xlabel(r"$\Phi$")
    plt.ylabel(r"$\alpha$")
    
    plt.gca().xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    plt.gca().yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    
    # Make x and y axes have equal scale
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(pdfname, format="pdf", bbox_inches="tight")





