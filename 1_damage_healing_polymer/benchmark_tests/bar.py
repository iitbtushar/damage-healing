#!/usr/bin/env python
# coding: utf-8
'''
 Dolfinx code for fracture healing
'''
#
from mpi4py import MPI # MPI to be imported before dolfinx : conda issue (https://fenicsproject.discourse.group/t/failed-to-run-poisson-demo-case-with-dolfinx-version-0-7-0/12488/5)
from dolfinx import fem, geometry, mesh, nls
from dolfinx import cpp as _cpp
from dolfinx.fem.petsc import (create_vector, create_matrix) 
from dolfinx.io import gmsh as gmshio
from dolfinx.mesh import create_unit_square, locate_entities
import dolfinx.plot
from petsc4py.PETSc import ScalarType
from petsc4py import PETSc
from mpi4py import MPI
import ufl
import basix.ufl
import gmsh
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import comb
import pylab as pylab
from dolfinx.io import XDMFFile
from dolfinx.io import VTXWriter
import os
import time
import sys


###########################################
## SNES solver options
###########################################
# https://petsc.org/release/overview/linear_solve_table/
# https://jsdokken.com/dolfinx-tutorial/chapter4/solvers.html
# (https://petsc.org/release/manualpages/PC/PCType/)
# https://petsc.org/release/manualpages/KSP/KSPType/
# (https://petsc.org/main/manualpages/Mat/MatSolverType/)
# (https://petsc.org/release/manualpages/SNES/SNESSetFromOptions/)
#
petsc_options = {
    "snes_type": "vinewtonrsls",
    "snes_linesearch_type": "basic", # "basic" # backtracking (Armijo) line search
    "ksp_type": "preonly",
    "ksp_atol": 1e-16, 
    "ksp_rtol": 1e-24, 
    "pc_type": "lu", #"lu"
    "pc_factor_mat_solver_type": "mumps", # "mumps", "superlu"
    "snes_atol": 1e-9, # ||F|| < atol 
    "snes_rtol": 1e-16, # ||F|| < rtol*||F_initial||
    "snes_stol": 0.0,
    "snes_max_it": 20,
    # "snes_monitor": "",
    # "snes_linesearch_monitor":"",
    # "ksp_monitor": "",
}
#
petsc_options_bt = {
    "snes_type": "vinewtonrsls",
    "snes_linesearch_type": "bt", # "basic" # backtracking (Armijo) line search
    "ksp_type": "preonly",
    "ksp_atol": 1e-16, 
    "ksp_rtol": 1e-24, 
    "pc_type": "lu", #"lu"
    "pc_factor_mat_solver_type": "mumps", # "mumps", "superlu"
    "snes_atol": 1e-9, # ||F|| < atol 
    "snes_rtol": 1e-16, # ||F|| < rtol*||F_initial||
    "snes_stol": 0.0,
    "snes_max_it": 20,
    # "snes_monitor": "",
    # "snes_linesearch_monitor":"",
    # "ksp_monitor": "",
}
#
petsc_options_phi = petsc_options_bt
petsc_options_mech = petsc_options

########################
'''
 /* converged */
  SNES_CONVERGED_FNORM_ABS      = 2, /* ||F|| < atol */
  SNES_CONVERGED_FNORM_RELATIVE = 3, /* ||F|| < rtol*||F_initial|| */
  SNES_CONVERGED_SNORM_RELATIVE = 4, /* Newton computed step size small; || delta x || < stol || x ||*/
  SNES_CONVERGED_ITS            = 5, /* maximum iterations reached */
  SNES_BREAKOUT_INNER_ITER      = 6, /* Flag to break out of inner loop after checking custom convergence. */
                                     /* it is used in multi-phase flow when state changes */
  /* diverged */
  SNES_DIVERGED_FUNCTION_DOMAIN      = -1, /* the new x location passed the function is not in the domain of F */
  SNES_DIVERGED_FUNCTION_COUNT       = -2,
  SNES_DIVERGED_LINEAR_SOLVE         = -3, /* the linear solve failed */
  SNES_DIVERGED_FNORM_NAN            = -4,
  SNES_DIVERGED_MAX_IT               = -5,
  SNES_DIVERGED_LINE_SEARCH          = -6,  /* the line search failed */
  SNES_DIVERGED_INNER                = -7,  /* inner solve failed */
  SNES_DIVERGED_LOCAL_MIN            = -8,  /* || J^T b || is small, implies converged to local minimum of F() */
  SNES_DIVERGED_DTOL                 = -9,  /* || F || > divtol*||F_initial|| */
  SNES_DIVERGED_JACOBIAN_DOMAIN      = -10, /* Jacobian calculation does not make sense */
  SNES_DIVERGED_TR_DELTA             = -11,
  SNES_CONVERGED_TR_DELTA_DEPRECATED = -11,
'''

###########################################
## User-defined functions
###########################################

## Kinematics ----------------------------------------
# define state of stress and geometry
def getState(kflagState):
    kflagAxisym = 0; 
    if(kflagState == 0): 
        nDim = 1; nStress = 1; #1D
    elif(kflagState == 1):
        nDim = 2; nStress = 4; #plane-strain
    elif(kflagState == 2):
        nDim = 2; nStress = 4; #plane-stress
    elif(kflagState == 3):
        nDim = 3; nStress = 6; #3D
    elif(kflagState == 4):
        nDim = 2; nStress = 4; #axisymmetric
        kflagAxisym = 1
    return nDim, nStress, kflagAxisym

# strain 
def eps(v):
    e = ufl.sym(ufl.grad(v))
    eps_tens = e
    if(nDim == 2):
        if(kflagAxisym): # axisymmetric
            eps_tens = ufl.as_tensor([[e[0, 0], e[0, 1], 0],
                              [e[0, 1], e[1, 1], 0],
                              [0, 0, v[0]/x[0]]])
        else:
            eps_tens = ufl.as_tensor([[e[0, 0], e[0, 1], 0],
                              [e[0, 1], e[1, 1], 0],
                              [0, 0, 0]])
    return eps_tens

# Electric field 
def Efield(psi):
    E = -ufl.grad(psi)
    if(nDim==2): Evec = ufl.as_vector([E[0], E[1], 0.])
    if(nDim==3): Evec = ufl.as_vector([E[0], E[1], E[2]])
    return Evec

# ---------------------------------
# phase field fracture
# ---------------------------------
# phase field fracture
# scaling parameter
def pfmPFMfc0():
    if(kflagPFMf==0): c = 2. # AT2
    if(kflagPFMf==1): c = 8./3. # AT1
    if(kflagPFMf==2): c = np.pi # PF-CZM
    return c
# kappa, omega
def pfmParamsF(l0, Gc):
    c0 = pfmPFMfc0()
    omega = Gc / l0 / c0
    kappa = 2. * Gc * l0 / c0
    return omega, kappa
#
def gf(phi):
    if(kflagPFMf==0): f = phi**2. # AT2
    if(kflagPFMf==1): f = phi # AT1
    if(kflagPFMf==2): f = 2*phi - phi**2 # PF-CZM
    return f
#
def pfmParamsCohesive():
    lch = Gc * E / sigmamax**2 
    c0 = pfmPFMfc0()
    gamma = 2./c0*(lch / lf)
    return gamma
#
def hf(phi):
    if(kflagPFMf==0 or kflagPFMf==1): 
        f = (1-phi)**2 # AT2/AT1
    elif(kflagPFMf==2): # PF-CZM
        gamma = pfmParamsCohesive()
        f = (1-phi)**2 / ( (1-phi)**2 + gamma*(1 - (1-phi)**2) ) 
    return f
#
dgf = lambda phi: ufl.diff(gf(phi), phi)
#
dhf = lambda phi: ufl.diff(hf(phi), phi)

# ---------------------------------
# Allen Cahn phase field
# ---------------------------------
#
g = lambda phi: phi**2*(1.-phi)**2
h = lambda phi: 6.*phi**5 - 15.*phi**4 + 10.*phi**3
dg = lambda phi: ufl.diff(gf(phi), phi)
dh = lambda phi: ufl.diff(hf(phi), phi)
# phase field parameters
def pfmParams(l0, gamma):
    a = 12.; b = 1.5;
    omega = a * gamma / l0
    kappa = b * gamma * l0
    return omega, kappa

# ----------------------------------
## constitutive relation (JF)
# ----------------------------------

# # stress tensor
# def stress(u, psi, phif, phi):
#     """
#     Stress tensor: sigma = g * C:eps - ge * e^T . E
#     Index form: sigma_ij = g*C_ijkl*eps_kl - ge*e_kij*E_k
#     """
#     eps_u = eps(u)
#     E = Efield(psi)
#     i, j, k, l = ufl.indices(4)
#     sigma = ufl.as_tensor( degF(phif, phi) * ( 
#         elasticity[i, j, k, l] * eps_u[k, l] 
#         - pzelec [k, i, j] * E[k] ), (i, j) )
#     return sigma

# Electric displacement vector
def D_piezo(u, psi, phif, phi):
    """
    Tensor form : D = ge * (e:eps + kappa.E)
    Index form: D_i = ge * (e_ijk*eps_jk + kappa_ij*E_j)
    """
    eps_u = eps(u)
    E = Efield(psi)
    i, j, k = ufl.indices(3)
    D = ufl.as_tensor( degF(phif, phi) * ( pzelec[i, j, k] * eps_u[j, k] + permittivity[i, j] * E[j] ),(i,) )
    return D

# ----------------------------------
## constitutive relation
# ----------------------------------
###----- (Xia et al. 2026 CMAME) -----
def phiall(phif, phi):
    return ufl.variable(phif * (1.- phi**2))
# degradation function
def degF_xia(phif, phi):
    chi = phiall(phif, phi)
    f = (1. - xtol)*( hf(chi) ) + xtol 
    return f
# free energy density  
def fed_xia(u, psi, phif, phi): 
    eps_u = eps(u)
    i, j, k, l = ufl.indices(4)
    sigma_mech = ufl.as_tensor(elasticity[i, j, k, l] * eps_u[k, l], (i, j))
    fed_mech = 0.5 * ufl.inner(sigma_mech, eps_u) # no split
    #
    chi = phiall(phif, phi) # combined damage
    phi_inf = 0.1 * chi
    fed_frac = kappaf*ufl.inner(ufl.grad(chi), ufl.grad(chi)) + omegaf * gf(chi)
    fed_heal = kappah*ufl.inner(ufl.grad(phi), ufl.grad(phi)) + omegah * gf(phi - phi_inf)
    f = degF(phif, phi) * ( fed_mech ) + fed_frac + fed_heal
    return f
# stress
def stress_xia(u, psi, phif, phi):
    """
    Stress tensor: sigma = g * C:eps - ge * e^T . E
    Index form: sigma_ij = g*C_ijkl*eps_kl - ge*e_kij*E_k
    """
    eps_u = eps(u)
    i, j, k, l = ufl.indices(4)
    sigma = ufl.as_tensor( degF(phif, phi) * ( 
        elasticity[i, j, k, l] * eps_u[k, l] ), (i, j) )
    return sigma

# Von-mises 
def normVM(sig): # Von Mises equivalent stress
    s_ = ufl.dev(sig)
    return ufl.sqrt(3 / 2. * ufl.inner(s_, s_))

## Mapping -------------------------------------------------
class interpolate_expr:
    """
    class for interpolation : suitable for CG/DG
    """
    def __init__(self, ufl_expr, fem_func:fem.Function):
        self.quadrature_points =  fem_func.function_space.element.interpolation_points
        self.ufl_expr = ufl_expr
        self.fem_func = fem_func
    def eval(self):
        self.fem_func.interpolate(fem.Expression(self.ufl_expr, self.quadrature_points))

## Evaluate at a point -------  
from dolfinx import geometry
def evaluate_function(u, points, padding=1e-8):
    """
    Evaluate a dolfinx.fem.Function at given physical points.

    Parameters
    ----------
    u : dolfinx.fem.Function
        Function to evaluate.
    points : array-like
        Shape (N, gdim) or (gdim,)
    padding : float
        Geometric search padding.

    Returns
    -------
    np.ndarray
        Evaluated values.
    """

    mesh = u.function_space.mesh
    gdim = mesh.geometry.dim

    points = np.asarray(points, dtype=np.float64)

    # Single point -> shape (1, gdim)
    if points.ndim == 1:
        points = points[None, :]

    # Pad to 3D as required by dolfinx
    if gdim < 3:
        padded = np.zeros((points.shape[0], 3), dtype=np.float64)
        padded[:, :gdim] = points
        points = padded

    pdata = geometry.determine_point_ownership(
        mesh,
        points,
        padding=padding
    )

    values = u.eval(pdata.dest_points, pdata.dest_cells)

    local_value = values[0] if len(values) else None

    all_values = mesh.comm.allgather(local_value)

    value = next((v for v in all_values if v is not None), None)

    return value.item()
#
# MPI related functions --------------------------
#
def mpi_print_all(s):
    print(f"Rank {MPI.COMM_WORLD.rank}: {s}")
#
def mpi_print(s):
    if(MPI.COMM_WORLD.rank==0):
        print(f"{s}")    
#
def mpi_write(file,s):
    if(MPI.COMM_WORLD.rank==0):
        file.write(f"{s}")   
#
def mpi_max(s):
    return msh.comm.allreduce(s, MPI.MAX)
#
def mpi_min(s):
    return msh.comm.allreduce(s, MPI.MIN)
#
def mpi_sum(s):
    return msh.comm.allreduce(s, MPI.SUM)
#
def mpi_len(s):
    return msh.comm.allreduce(len(s), MPI.SUM)
#
def mpi_mean(s):
    return mpi_sum(s) / mpi_len(s)
#
## compute crack tip location
def computePitLoc(pit_x, kflagCoord:int, kflag:int,  dof_index):

     # location of pit in each cpu
    if(len(dof_index[0])>0):
        # compare with old value in each cpu
        if(kflag==1):
            xloc = np.max(dof_coord[dof_index[:], kflagCoord]) # coordinate
            pit_x = max( pit_x, xloc ); 
        else:
            xloc = np.min(dof_coord[dof_index[:], kflagCoord]) # coordinate
            pit_x = min( pit_x, xloc );
    
    # get data over all cpu
    if(kflag): 
        pit_x = mpi_max(pit_x); 
    else:
        pit_x = mpi_min(pit_x); 
    return pit_x

# DoF
def info_problem_size(W):
    nDOF_local = W.dofmap.index_map.size_local * W.dofmap.index_map_bs
    nDOF = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    return round(nDOF*1e-3)

## utility functions ------------
#
def as_tensor_3d(X):
    if(nDim == 2):
        tens = ufl.as_tensor([[X[0], X[3], 0],
                      [X[3], X[1], 0],
                      [0, 0, X[2]]])
    if(nDim == 3):
        tens = ufl.as_tensor([[X[0], X[3], X[5]],
                      [X[3], X[1], X[4]],
                      [X[5], X[4], X[2]]])
    return tens

# 
def as_tensor_ndim(e):
    if(nDim == 2):
        tens = ufl.as_tensor([[e[0, 0], e[0, 1]],
                          [e[0, 1], e[1, 1]]])
    if(nDim == 3): tens = e;
    return tens

# ------------------------------------------
# Higher order structural tensors
# ------------------------------------------
# generate fourth order elasticity tensor
def ufl_tensor_order4(mech):
    # 6x6 Voigt stiffness matrix
    Cv = [
        [mech["C11"], mech["C12"], mech["C13"], mech["C14"], mech["C15"], mech["C16"]],
        [mech["C12"], mech["C22"], mech["C23"], mech["C24"], mech["C25"], mech["C26"]],
        [mech["C13"], mech["C23"], mech["C33"], mech["C34"], mech["C35"], mech["C36"]],
        [mech["C14"], mech["C24"], mech["C34"], mech["C44"], mech["C45"], mech["C46"]],
        [mech["C15"], mech["C25"], mech["C35"], mech["C45"], mech["C55"], mech["C56"]],
        [mech["C16"], mech["C26"], mech["C36"], mech["C46"], mech["C56"], mech["C66"]],
    ]

    # Voigt -> tensor index map
    vm = {
        0: (0, 0),  # 11
        1: (1, 1),  # 22
        2: (2, 2),  # 33
        3: (1, 2),  # 23
        4: (0, 2),  # 13
        5: (0, 1),  # 12
    }

    # Full 4th-order tensor
    C4 = [[[[0.0 for _ in range(3)] for _ in range(3)] for _ in range(3)] for _ in range(3)]

    for I in range(6):
        for J in range(6):
            i, j = vm[I]
            k, l = vm[J]
            val = Cv[I][J]

            C4[i][j][k][l] = val
            C4[j][i][k][l] = val
            C4[i][j][l][k] = val
            C4[j][i][l][k] = val

    C = ufl.as_tensor(C4)
    return C 

# Generate 3rd order piezo-electric tensor 
def ufl_tensor_order3(pz):
    """
    Build piezoelectric data in:
      1) 3x6 Voigt-style dictionary input
      2) full 3rd-order UFL tensor e[i,j,k]
    Voigt order used here: [11, 22, 33, 23, 13, 12]
    Assumes the piezoelectric matrix pz uses the standard engineering-strain
    convention:
        [eps11, eps22, eps33, 2*eps23, 2*eps13, 2*eps12]
    """

    # Build 3x6 matrix from dictionary
    ev = [
        [pz["e11"], pz["e12"], pz["e13"], pz["e14"], pz["e15"], pz["e16"]],
        [pz["e21"], pz["e22"], pz["e23"], pz["e24"], pz["e25"], pz["e26"]],
        [pz["e31"], pz["e32"], pz["e33"], pz["e34"], pz["e35"], pz["e36"]],
    ]

    # Voigt -> tensor map
    vm = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]

    # Full 3rd-order tensor e[i][j][k]
    e3 = [[[0.0 for _ in range(3)] for _ in range(3)] for _ in range(3)]

    for i in range(3):              # electric displacement index
        for J, (j, k) in enumerate(vm):
            v = ev[i][J]

            if J < 3:
                # normal strain terms: 11, 22, 33
                e3[i][j][k] = v
            else:
                # shear terms: 23, 13, 12
                # engineering shear => split equally between jk and kj
                e3[i][j][k] = 0.5 * v
                e3[i][k][j] = 0.5 * v

    e = ufl.as_tensor(e3)
    return e

# Genrate second order permittivity tensor
def ufl_tensor_order2(perm):
    """
    Build permittivity data in:
      1) dictionary input
      2) full 2nd-order UFL tensor kappa[i,j]

    Expected keys:
        k11, k22, k33, k12, k13, k23

    Symmetry is enforced:
        k12 = k21, k13 = k31, k23 = k32
    """
    perm2 = [
        [perm["k11"], perm["k12"], perm["k13"]],
        [perm["k12"], perm["k22"], perm["k23"]],
        [perm["k13"], perm["k23"], perm["k33"]],
    ]
    return ufl.as_tensor(perm2)



######################################################
### Model Parameters
######################################################
# Problem
name_ = "bar_mesh10_H0.5" # problem name 
fname_ = "./output/" + name_

## Geometry and Mesh
msh, cell_tags, facet_tags, *_ = gmshio.read_from_msh("mesh/bar/mesh10.msh", MPI.COMM_WORLD, 0, gdim=2)

# Key controls
H0_frac = 0.5; # H0 = H0_frac*omegaf
tau_frac = 0.1; # tau = tau_frac*T0
#
kflagInterpMat = 0; #0: Do not interpolate Gc = Gc^virgin
healG_frac = 1; # Gc_healed / Gc_virgin [0 to 1] 
healE_frac = 1; # E_healed / E_virgin [0 to 1]  
#
umax = 5.0 # maximum arm displacement [mm]
# u_dot = 1e-4; # loading rate [mm/s] 
T0 = (24*3600); # 1 day -- constant [s]
# T01 = umax / u_dot; # load duration [s]
T01 = T0/10; # load duration [s]
T02 = T0; # unload (healing) duration [s]
ncycle = 2
Tmax = ncycle*T01 + (ncycle-1)*T02; # total duration for simulation
dtime1 = T01 / 1000; # dt for loading
dtime2 = T02 / 1000; # dt for no loads (healing)
dtime = dtime1; # initial dt

## general model parameters -----------
xtol = 1e-12 
kflagPitLoc = 1 # kflag : 0:min; 1:max
kflagState = 1 # 0:1D; 1:plane-strain; 2:plane-stress; 3:three-dimensional(3D); 4:axisymmetric; 
kflagPFMf = 1 # 0: AT2; 1: AT1; 2: PF-CZM;
kflagBoundSolver = 1 # for phase field fracture / healing
kflagAdaptiveTime = 0 # 0: no; 1: yes
kflagAdaptiveTimeAmp = 1; # direct prescription through Amplitude function
xlog_interval = 1; # interval to write log to a text file (look for mpi_print)
xout_interval = 100; # interval to write the graphical output to xdmf or VTX (VTX does not work for Quad mesh)
kflagXOUT = 2; # 0: separate xdmf for each load step | 1: for single xdmf for all | 2: VTX output
Stagger_MaxIter = 5000;  Stagger_MaxErr = 1e-5; # controls for stagger solver

# simulation time
start_time = MPI.Wtime()

## model parameters [N,s,mm,K,mol,Volt] -------------------------------------------
geom = {}
#
FuncEval = {
    "kflagEvalPoint": 1, # 0: no, 1: yes for point eluation
    "point": [50., 0], # give coordinate where evaluate the function/variable
    "kflagEvalRange": 0, # 0: for max/min evaluation
}
# --------------------------
# Mechanical- Piezoelectric material parameters
# --------------------------
# Isotropic elasticity
E0, nu = 1e3, 0.; #E[MPa], nu[-]
# Fracture 
frac = {"l0" : 1.,  # length scale [mm]
        "Gc" : 1.,  # interface energy [N/mm]
        "sigmamax": 20., # tensile strength/cohesive strength [MPa]
        }
# Healing 
# Healing represents underlying bio/chemical repair mechanisms at a phenomenological level, whose macroscopic effects are governed by the model parameters {η,β,γ}
heal = {
        "tau": T0*tau_frac, # characteristic reaction time for polymerisation [s]
        }
# Piezoelectric (C/mm^2)
# piezoelec = { 
# "e11":0.0,"e12":0.0,"e13":0.0,"e14":0.0,"e15":10.97e-6,"e16":0.0,
# "e21":0.0,"e22":0.0,"e23":0.0,"e24":10.97e-6,"e25":0.0,"e26":0.0,
# "e31":-2.94e-6,"e32":-2.94e-6,"e33":11.80e-6,"e34":0.0,"e35":0.0,"e36":0.0
# }
# An hypothetical tensor to check mech-elec coupling
piezoelec = {
    "e11":  2.1e-6, "e12": -1.3e-6, "e13":  3.2e-6, "e14":  1.7e-6, "e15": 10.5e-6, "e16": -2.4e-6,
    "e21": -1.8e-6, "e22":  2.6e-6, "e23":  1.9e-6, "e24":  9.8e-6, "e25": -1.5e-6, "e26":  2.2e-6,
    "e31": -4.7e-6, "e32": -3.9e-6, "e33": 12.8e-6, "e34":  1.4e-6, "e35": -2.1e-6, "e36":  1.6e-6,
}

# Permittivity (F/mm)
perm = {
"k11":5.762e-12,
"k22":5.762e-12,
"k33":4.753e-12,
"k12":0.0,
"k13":0.0,
"k23":0.0
}

# Numerical parameters
numerical = {
            "order_elem" : 1,    # linear/quadratic elements
            }
# loading
loading = {
    "umax": umax, # [mm]
    "psimax": 0., # electrical potential [Volts]
    "Tmax": Tmax, # max time [s] 
    "dtime": dtime, # initial time increment [s]
    "dtime_Max": dtime, # Max time increment [s]
    "dtime_Min": dtime/100., # min time increment [s]
    "dtimeFrac_Max": 1.2, # fraction of dtime increase [-]
    "dtimeFrac_Min": 0.25, # fraction of dtime decrease [-]
    "istepAdapt": 1, # start adaptive after this load step [-]
    "timeAdapt": 0, # start adaptive after this time [s]
}

# get dimension and state of stress
nDim, nStress, kflagAxisym = getState(kflagState)
mpi_print("\nState:: nDim: {:d}, nStress: {:d}, kflagAxisym: {:d}".format(nDim, nStress, kflagAxisym))

# numerical
order_elem = numerical["order_elem"];


## Obtain the material tensors ---- 
# #
# mech = {
#     "C11": lam + 2.0*mu,
#     "C22": lam + 2.0*mu,
#     "C33": lam + 2.0*mu,
#     "C44": mu,
#     "C55": mu,
#     "C66": mu,
#     "C12": lam,
#     "C13": lam,
#     "C23": lam,
#     "C14": 0.0, "C15": 0.0, "C16": 0.0,
#     "C24": 0.0, "C25": 0.0, "C26": 0.0,
#     "C34": 0.0, "C35": 0.0, "C36": 0.0,
#     "C45": 0.0, "C46": 0.0, "C56": 0.0
# }
# elasticity = ufl_tensor_order4(mech) # UFL fourth-order elasticity tensor
pzelec = ufl_tensor_order3(piezoelec) # UFL third-order piezoelectricity tensor
permittivity = ufl_tensor_order2(perm)  # UFl second-order permittivity tensor

######################################################
## Function spaces and functions
######################################################
# elements
Uelem = basix.ufl.element("Lagrange", msh.basix_cell(), order_elem, shape=(nDim,)) #disp
Velem = basix.ufl.element("Lagrange", msh.basix_cell(), order_elem) #phif

# function space
U = fem.functionspace(msh, Uelem) #{disp}
V = fem.functionspace(msh, Velem) #{electric potential}
Vf = fem.functionspace(msh, Velem) #{phif}, alpha
Ve = fem.functionspace(msh, Velem) #{phif}, alpha
#
Ux = U.sub(0); Uy = U.sub(1);  # sub-spaces

# disp
u_disp, v_disp, disp = ufl.TrialFunction(U), ufl.TestFunction(U), fem.Function(U, name="disp") # trial, test, current solution
disp_n, disp_nn, disp_dot = fem.Function(U), fem.Function(U), fem.Function(U) # for time evolution and adaptivity

# electrical potential
u_psi, v_psi, psi = ufl.TrialFunction(V), ufl.TestFunction(V), fem.Function(V, name="psi") # trial, test, current solution
psi_n, psi_nn = fem.Function(V), fem.Function(V) # for time evolution and adaptivity

## phif - efefctive damage state
u_phif, v_phif, phif = ufl.TrialFunction(Vf), ufl.TestFunction(Vf), fem.Function(Vf, name="phif") # trial, test, current solution
phif_n, phif_nn, phif_old, phif_ub, phif_lb, phif_dot = fem.Function(Vf), fem.Function(Vf), fem.Function(Vf), fem.Function(Vf), fem.Function(Vf) , fem.Function(Vf) # for time adaptivity and staggered iteration
phif_ub.x.array[:] = 1.
phif_lb.x.array[:] = 0.

## phi - absolute damage state
phi, phi_n, phi_nn, phi_old, phi_dot = fem.Function(Vf, name="phi"), fem.Function(Vf), fem.Function(Vf), fem.Function(Vf), fem.Function(Vf) # for time adaptivity and staggered iteration

## alpha - state of polymerisation [0, 1]
u_alpha, v_alpha = ufl.TrialFunction(Ve), ufl.TestFunction(Ve) # trial, test function
alpha, alpha_n, alpha_nn, alpha_old, alpha_dot, alpha_lb, alpha_ub = fem.Function(Ve, name="alpha"), fem.Function(Ve), fem.Function(Ve), fem.Function(Ve), fem.Function(Ve), fem.Function(Ve), fem.Function(Ve)
alpha_ub.x.array[:] = 1.
alpha_lb.x.array[:] = 0.
Gamma, Gamma_n, Gamma_nn = fem.Function(Ve, name="Gamma"), fem.Function(Ve), fem.Function(Ve) # accumulated polymerisation
gamma = fem.Function(Ve, name="gamma") # indicator function for saturation
#
mpi_print("Function and Function spaces for global fields.")

## Additional spaces for mapping and postprocessing
Os = fem.functionspace(msh, basix.ufl.element("Lagrange", msh.basix_cell(), order_elem))  # scalar
Ov = fem.functionspace(msh, basix.ufl.element("Lagrange", msh.basix_cell(), order_elem, shape=(3,))) # vector 
Ot = fem.functionspace(msh, basix.ufl.element("Lagrange", msh.basix_cell(), order_elem, shape=(3,3))) # tensor 
Od = fem.functionspace(msh, basix.ufl.element("DG", msh.basix_cell(), 0))  # Discontinuous Galerkin - scalar

## Additional variables
sigmaH = fem.Function(Os, name="sigmaH")
sigmaVM = fem.Function(Os, name="sigmaVM")
Efield_out = fem.Function(Ov, name="Efield")
sigma_out = fem.Function(Ot, name="stress")
degF_out = fem.Function(Os, name="degF")
Gc_out = fem.Function(Os, name="Gc")
thick = fem.Function(Od, name="thick")


######################################################
## Combine variables
######################################################
ww = [disp, phif]
ww_n = [disp_n, phif_n]
ww_nn = [disp_nn, phif_nn]
##
wwL = [phi, alpha, Gamma]
wwL_n = [phi_n, alpha_n, Gamma_n]

## problem size
mpi_print("Problem size (mech):: nDOF {:d}k".format(info_problem_size(U)))
mpi_print("Problem size (psi):: nDOF {:d}k\n".format(info_problem_size(V)))


######################################################
## Boundary conditions
######################################################
# get facets
gdim = msh.topology.dim
fdim = msh.topology.dim - 1
msh.topology.create_connectivity(fdim, gdim)
# 
Ux_0, Ux_ = Ux.collapse() #ux
Uy_0, Uy_ = Uy.collapse() #uy

## unaxial bar
facet_tags_force = [2]; # where to compute applied force
right = facet_tags.find(2);
left = facet_tags.find(4);

# generate BCs
bcs_mech = []
uAppl = fem.Constant(msh,PETSc.ScalarType(0.))
bcs_mech.append(fem.dirichletbc(uAppl, fem.locate_dofs_topological(Ux, fdim, right), Ux))
bcs_mech.append(fem.dirichletbc(0., fem.locate_dofs_topological(Ux, fdim, left), Ux))
bcs_mech.append(fem.dirichletbc(0., fem.locate_dofs_topological(Uy, fdim, left), Uy))

# electrical loading
bcs_psi = []
psiAppl = fem.Constant(msh,PETSc.ScalarType(0.))
#
bcs_phif = []
bcs_phif.append(fem.dirichletbc(0., fem.locate_dofs_topological(Vf, fdim, left), Vf))
bcs_phif.append(fem.dirichletbc(0., fem.locate_dofs_topological(Vf, fdim, right), Vf))

#
bcs_alpha = []
bcs_alpha.append(fem.dirichletbc(0., fem.locate_dofs_topological(Ve, fdim, left), Ve))
bcs_alpha.append(fem.dirichletbc(0., fem.locate_dofs_topological(Ve, fdim, right), Ve))

# ## SENP
# facet_tags_force = [7]; # where to compute applied force
# top = np.concatenate([facet_tags.find(tag)for tag in facet_tags_force])
# bot = np.append( facet_tags.find(3), facet_tags.find(4)); 
# bot = np.asarray(bot);
# # generate BCs
# bcs_mech = []
# bcs_mech.append(fem.dirichletbc(0., fem.locate_dofs_topological(Uy, fdim, bot), Uy))
# bcs_mech.append(fem.dirichletbc(0., fem.locate_dofs_topological(Ux, fdim, top), Ux))
# # mech loading
# uAppl = fem.Constant(msh,PETSc.ScalarType(0.))
# bcs_mech.append(fem.dirichletbc(uAppl, fem.locate_dofs_topological(Uy, fdim, top), Uy))

# # electrical loading
# bcs_psi = []
# psiAppl = fem.Constant(msh,PETSc.ScalarType(0.))
# #
# bcs_phif = []
#
mpi_print("Boundary conditions.")


######################################################
## Initial conditions
######################################################
 

######################################################
## "dx", "ds", "2*pi*r"
######################################################
dx = ufl.Measure("dx",domain=msh)
ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
fnormal = ufl.FacetNormal(msh)

# Tabulating coordinates
dof_coord = V.tabulate_dof_coordinates()

# update for axisymmetry
x = ufl.SpatialCoordinate(msh);
thick.x.array[:] = 1.
twoPiR = 1.*thick; 
if (kflagAxisym): twoPiR = 2.*np.pi*x[0]*thick
mpi_print("dx, ds, and facet normals")


######################################################
### Variational formulation
######################################################
# Variational formulation 
dt = fem.Constant(msh,PETSc.ScalarType(1.)) # time increment
kflagdt = 1 # to control actual rate or increment
dtval = dt if kflagdt else fem.Constant(msh,PETSc.ScalarType(1.))

##
# Fracture
lf = frac["l0"]
Gf0 = frac["Gc"]
# Healing
tau = heal["tau"]

######################################################
## Interpolated material parameters
######################################################
## evaluate
def interp_mat(Gamma, phi, f_v, f_p):
    eps = PETSc.ScalarType(1e-3)
    f = ufl.conditional(Gamma>eps, Gamma*f_p + (1-phi)*f_v, f_v)
    return f
if(kflagInterpMat):
    E = interp_mat(Gamma_n, phi_n, E0, healE_frac * E0)
    Gf = interp_mat(Gamma_n, phi_n, Gf0, healG_frac * Gf0)
else:
    E = E0; 
    Gf = Gf0;
#
lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)); 
mu  = E / (2.0 * (1.0 + nu)); 
kbulk = E / (3.*(1.-2.*nu)); 
#
[omegaf, kappaf] = pfmParamsF(lf, Gf) # get phase field model parameters
sigmamax = frac["sigmamax"]
#
H0 = omegaf* H0_frac # H0 = frac*Gc/(c0*l0) = 2*frac*sig_c^2/(2E0)
M0 = 1/(tau*H0)

##
def safe_sqrt(D):
    return ufl.sqrt(ufl.conditional(D > 0, D, 0))
##
def clamp(x, xmin, xmax):
    return ufl.conditional(
        ufl.lt(x, xmin), xmin,
        ufl.conditional(ufl.gt(x, xmax), xmax, x)
    )
####
# Eigenvalues of a 3x3 tensor 
def eigenvalues(A):
    """
    Returns (s1, s2, s3) sorted ascending for a 3x3 tensor A (assumed real eigenvalues).
    Best used for symmetric stress tensors.
    """ 
    if ufl.shape(A) != (3, 3):
        raise ValueError(f"A must be (3,3), got {ufl.shape(A)}")
    #
    eps = 1e-20
    A = ufl.variable(A)

    q = ufl.tr(A) / 3.0
    B = A - q * ufl.Identity(3)

    j = ufl.tr(B*B) / 2.0
    b = ufl.tr(B*B*B) / 3.0

    p = 2.0 / ufl.sqrt(3.0) * safe_sqrt(j)
    r = 4.0 * b / p**3

    # Clamp r to (-1, 1)
    r = clamp(r, -1.0 + eps, 1.0 - eps)

    thalpha = ufl.acos(r) / 3.0

    s1 = q + p * ufl.cos(thalpha + 2.0*ufl.pi/3.0)  # min
    s2 = q + p * ufl.cos(thalpha + 4.0*ufl.pi/3.0)  # mid
    s3 = q + p * ufl.cos(thalpha) # max
    return s1, s2, s3

####
def fed_mech_iso(eps_el):
    fed_mech_pos = 0.5*kbulk*ufl.tr(eps_el)**2 + mu*ufl.inner(ufl.dev(eps_el), ufl.dev(eps_el))
    fed_mech_neg = fem.Constant(msh,PETSc.ScalarType(0.))
    return fed_mech_pos, fed_mech_neg

####
def fed_mech_miehe(eps_el):
    # get eigenvalues (min to max)
    eig1, eig2, eig3 = eigenvalues(eps_el) 
    tr_eps = eig1 + eig2 + eig3

    ## Positive part
    eig1_pos = ufl.conditional(eig1 > 0, eig1, 0)
    eig2_pos = ufl.conditional(eig2 > 0, eig2, 0)
    eig3_pos = ufl.conditional(eig3 > 0, eig3, 0)
    tr_pos = ufl.conditional(tr_eps > 0, tr_eps, 0)
    fed_mech_pos = 0.5 * lam * tr_pos**2 + mu * (eig1_pos**2 + eig2_pos**2 + eig3_pos**2)

    ## negative part
    eig1_neg = ufl.conditional(eig1 < 0, eig1, 0)
    eig2_neg = ufl.conditional(eig2 < 0, eig2, 0)
    eig3_neg = ufl.conditional(eig3 < 0, eig3, 0)
    tr_neg = ufl.conditional(tr_eps < 0, tr_eps, 0)
    fed_mech_neg = 0.5 * lam * tr_neg**2 + mu * (eig1_neg**2 + eig2_neg**2 + eig3_neg**2)
    return fed_mech_pos, fed_mech_neg

##
kflagsplit=1 # 0: isotropic - no split, 1: miehe's split
def fed_mech_split(eps_el):
    if(kflagsplit==0): fed_mech_pos, fed_mech_neg = fed_mech_iso(eps_el) #iso
    if(kflagsplit==1): fed_mech_pos, fed_mech_neg = fed_mech_miehe(eps_el) #Miehe
    return fed_mech_pos, fed_mech_neg

## degradation/interpolating functions
pp = 0.1; qq = 10; xtols = 1e-36; # exponents
Alpha_lim = fem.Constant(msh,PETSc.ScalarType(1 - xtols))
#
def poly_healing(alpha): # safe polynomial for healing
    safe_base = ufl.conditional(alpha < Alpha_lim, (1-alpha), (1-Alpha_lim))
    return safe_base**pp
#
def poly_healing_q(alpha): # safe polynomial for healing
    safe_base = ufl.conditional(alpha < Alpha_lim, (1-alpha), (1-Alpha_lim))
    return safe_base**qq
#
def degF(phif, alpha):
    f = (1 - xtol)*( (1-phif*poly_healing(alpha))**2 ) + xtol 
    return f
# 
def degFh(phif, alpha):
    f = (1 - xtol)*( phif**2 * poly_healing_q(alpha) ) + xtol 
    return f
## free energy density and stress/microstress -- 
# stress tensor
def stress(u, phif, alpha):
    eps_u = eps(u)
    sigma = kbulk*ufl.tr(eps_u)*ufl.Identity(3) + 2*mu*ufl.dev(eps_u) 
    return degF(phif, alpha) * sigma 
# mechanical energy
def fed_mech(u, phif, alpha):
    eps_u = eps(u)
    fed_mech_pos, fed_mech_neg = fed_mech_split(eps_u)
    fed_mech_mech =  degF(phif, alpha) * fed_mech_pos + fed_mech_neg
    return fed_mech_mech
# positive part of the effective strain energy density
def fed_mech_e_plus(u):
    eps_u = eps(u)
    fed_mech_pos, fed_mech_neg = fed_mech_split(eps_u)
    return fed_mech_pos

## fracture energy
#
def fed_frac(phif, alpha):
    return omegaf * gf(phif) + 0.5*kappaf*ufl.inner(ufl.grad(phif), ufl.grad(phif))

# chemical energy
def fed_chem(phif, alpha, gamma):
    return gamma * H0 * degFh(phif, alpha)
# total Helmholtz free energy
def fed(u, phif, alpha, gamma):
    f = fed_mech(u, phif, alpha) + fed_frac(phif, alpha) + fed_chem(phif, alpha, gamma)
    return f

## evaluate absolute damage: 
def eval_phi(phif, alpha, phi_lb):
    phi_new = phif # robust -- "phi" is mainly controlled by the irreversibility
    phi_new = ufl.conditional(phi_new > phi_lb, phi_new, phi_lb)
    return phi_new
#
phi_new = eval_phi(phif, alpha, phi_n)

## evaluate accumulated alpha with effect of limited reservoir capacity:
def eval_Gamma(Gamma_n, d_alpha, gamma):
    Gamma_new = Gamma_n + gamma * ufl.conditional(d_alpha > 0, d_alpha, 0)
    gamma_new = ufl.conditional(Gamma_new < Alpha_lim, 1, 0)
    Gamma_new = ufl.conditional(Gamma_new < Alpha_lim, Gamma_new, Alpha_lim)
    return Gamma_new, gamma_new 
#
Gamma_new, gamma_new = eval_Gamma(Gamma_n, alpha - alpha_n, gamma) 

# total potential energy
Psi = fed(disp, phif, alpha, gamma_new)*twoPiR*dx 
# damage 
F_phif = ufl.derivative(Psi, phif, v_phif) 

# healing
# F_alpha = (alpha - alpha_n)/dt*v_alpha*twoPiR*dx + M0 * ufl.derivative(Psi, alpha, v_alpha)  
F_alpha_1 = M0 * ufl.derivative(Psi, alpha, v_alpha) # energetic driving 
F_alpha_2 = (alpha - alpha_n)/dt*v_alpha*twoPiR*dx # 
F_alpha = F_alpha_1 + F_alpha_2

# mechanical
F_mech = ufl.inner(stress(disp, phif, alpha), eps(v_disp))*twoPiR*dx 

##
problem_mech = fem.petsc.NonlinearProblem(F_mech, disp, J = ufl.derivative(F_mech, disp, u_disp), bcs = bcs_mech, 
    petsc_options=petsc_options_mech, petsc_options_prefix="abc_")
##
problem_phif = fem.petsc.NonlinearProblem(F_phif, phif, J = ufl.derivative(F_phif, phif, u_phif), bcs = bcs_phif, 
    petsc_options=petsc_options_phi, petsc_options_prefix="abc_")
##
problem_alpha = fem.petsc.NonlinearProblem(F_alpha, alpha, J = ufl.derivative(F_alpha, alpha, u_alpha), bcs = bcs_alpha, 
    petsc_options=petsc_options_phi, petsc_options_prefix="abc_")
#
def set_bounds(solver, lb, ub):
    solver.setVariableBounds(lb.x.petsc_vec, ub.x.petsc_vec)
#
if kflagBoundSolver: 
    set_bounds(problem_phif.solver, phif_lb, phif_ub)
    set_bounds(problem_alpha.solver, alpha_lb, alpha_ub)

# combine problems
# problem_str = ["Mech"]
# problem_all = [problem_mech];
problem_str = ["Mech", "Frac", "alpha"]
problem_all = [problem_mech, problem_phif, problem_alpha];



######################################################
## functions for multi-physics
######################################################
def print_log(prob, out):
    mpi_print("{:s}:: number of iterations : {:d}, {:d}, conv-reason: {:d}, Fnorm: {:.3e}".format(prob, out[0], out[1], out[2], out[3]) )#
#
def fem_assemble_scalar(a):
    err = dolfinx.fem.assemble_scalar( dolfinx.fem.form(ufl.inner(a, a)*twoPiR*dx) ); 
    err = np.sqrt(mpi_sum(err))
    return err

# update/reset values
def updateVar(target, source):
    target.x.array[:] = source.x.array[:] # update
    source.x.scatter_forward() # mpi

######################################################
## Additional stuffs for post-process
######################################################
# text output
fname = fname_ + ".log";  f_log   = open ( fname, 'w' );
f_log.write("t, pit_x, uAppl, force_normal, force[0], force[1], phif, phi, alpha, Gamma, EnergyMech, EnergyFrac, EnergyHeal, \n")

## initial pit location
[pit_x0, pit_y0] = FuncEval["point"];
pit_x = pit_x0; pit_y = pit_y0; # initiate

### Evaluate applied force (mechanical) ------
def eval_external_mech():
    traction = ufl.dot( as_tensor_ndim(stress(disp, phif, alpha)), fnormal)
    traction_normal = ufl.dot(ufl.dot( as_tensor_ndim(stress(disp, phif, alpha)), fnormal), fnormal)

    force = np.zeros(nDim)
    force_normal = 0.
    Work_ext = 0.; Power_ext = 0.;

    for tag in facet_tags_force:
        force += np.array([ dolfinx.fem.assemble_scalar(dolfinx.fem.form(traction[i] * twoPiR * ds(tag))) for i in range(nDim)])
        force_normal += dolfinx.fem.assemble_scalar(dolfinx.fem.form(traction_normal * twoPiR * ds(tag)))
    return mpi_sum(force_normal), mpi_sum(force) 

####### Energy and Dissipation ---------
diss_chem = alpha_dot*alpha_dot/M0 
Energy_mech = dolfinx.fem.form( fed_mech(disp, phif, alpha)* twoPiR*dx )
Energy_chem = dolfinx.fem.form( fed_chem(phif, alpha, gamma)* twoPiR*dx )
Energy_frac = dolfinx.fem.form( fed_frac(phif, alpha)* twoPiR*dx )
Energy_dot = dolfinx.fem.form( ufl.action(F_mech, disp_dot) + ufl.action(F_phif, phif_dot) + ufl.action(F_alpha_1, alpha_dot) )
Diss_frac = dolfinx.fem.form( - ufl.action(F_phif, phif_dot) )
# Diss_chem = dolfinx.fem.form( diss_chem * twoPiR*dx )
Diss_chem = dolfinx.fem.form( - ufl.action(F_alpha_1, alpha_dot) )

# mechanical external work
traction = ufl.dot( as_tensor_ndim(stress(disp, phif, alpha)), fnormal) # evaluate traction 
MechWork_ext = dolfinx.fem.form( ufl.dot(traction, disp) * twoPiR * ds ) # external work
MechPower_ext = dolfinx.fem.form( ufl.dot(traction, disp_dot) * twoPiR * ds ) # external power

# store the rank for each elements in the CPUs
mesh_part_out = fem.Function(Od, name="rank")
mesh_part_out.x.array[:] = MPI.COMM_WORLD.rank
##
fed_out = fem.Function(Os, name="fed_mech")

## interpolate for solution
map_phi = interpolate_expr( phi_new, phi );
# map_alpha = interpolate_expr( alpha_new, alpha );
map_Gamma = interpolate_expr( Gamma_new, Gamma );
map_gamma = interpolate_expr( gamma_new, gamma );
interpolate_all = [map_phi, map_Gamma, map_gamma] #map_alpha

## more output 
map_sigmaH = interpolate_expr( 1./3.*ufl.tr(stress(disp, phif, alpha)), sigmaH );
map_sigmaVM = interpolate_expr( normVM(stress(disp, phif, alpha)), sigmaVM );
map_sigma = interpolate_expr( stress(disp, phif, alpha), sigma_out );
#
map_all = [map_sigmaH, map_sigmaVM, map_sigma]
xout_vars = [alpha, Gamma, gamma, disp, phif, phi, sigmaH, sigmaVM, sigma_out, mesh_part_out, thick]

## Graphical output
# XDMF output
xout_encoding = dolfinx.io.XDMFFile.Encoding.HDF5 # HDF5 # ASCII (HDF5: for parallel)
if(kflagXOUT == 1):
    xout = fname_+".xdmf"; xout = XDMFFile(MPI.COMM_WORLD, xout,'w', encoding=xout_encoding)
    xout.write_mesh(msh); 
if(kflagXOUT == 2): #VTX
    xoutfile = fname_+".bp"; # filename
    xout = VTXWriter(msh.comm, xoutfile, xout_vars ); # add all variables for write
mpi_print("Additional stuffs for post-processing.")


############################################
## Time stepping
############################################
Tmax = loading["Tmax"] # max time of simulation
## Amplitudes
def AmpFunc(t, dtime=dtime1):
    T00 = T01 + T02 # time period 
    phase = t % T00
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
    umax = loading["umax"]
    return umax * f, dtime_new

## Time stepping --------------------------------------------------
dtime = loading["dtime"] # initial time increment
dtime_Max = loading["dtime_Max"]; dtime_Min = loading["dtime_Min"]; # Max/Min time increment allowed (important for stability of solution)
dtimeFrac_Max = loading["dtimeFrac_Max"]; dtimeFrac_Min = loading["dtimeFrac_Min"];
mpi_print("Tmax: {:.1e}s, dtime: {:.1e}s, dtime_Max: {:.1e}s, dtime_Min: {:.1e}s".format(Tmax, dtime, dtime_Max, dtime_Min));
# iteration/adaptive stepping
iter_Max = 20000 # max iterations for time adaptivity
istepAdapt = loading["istepAdapt"]; # start adaptive after this load step
timeAdapt = loading["timeAdapt"]; # start adaptive after this time
errMax = 1e3; # max error in consecutive steps [Key parameter for time adaptivity
t = 0.; t_n = 0.; istep = 0; # time, load step
# --------------------------------------------------
while (t_n < Tmax):
    ## ---------------------------------------------------
    mpi_print("\nLoad step: {:d}, Time: {:.3e}s, Simulation time: {:.3e}s".format(istep, t, MPI.Wtime()-start_time))
    ## ---------------------------------------------------
    err = 1e12; 
    # check the error norm
    while (err > errMax):
        uAppl.value, dtime_amp = AmpFunc(t) # applied displacement, ...
        # time increment
        dt.value = dtime 

        # update the lower bound for damage | healing can decrease but it can not be negative
        if(kflagBoundSolver): 
            phif_lb.x.array[:] = phi_n.x.array[:]*(1-alpha.x.array[:]) # nodal update
            phif_lb.x.scatter_forward()

        # --- Staggered solver ---------------------------------------------------
        for iStagger in range(Stagger_MaxIter):
            # keep old values
            updateVar(phif_old, phif); 
            updateVar(phi_old, phi); 
            updateVar(alpha_old, alpha); 

            ## Solve
            Fnorm_all, iter_all, conv_reason_all = [], [], []
            #
            for i, problem in enumerate(problem_all):
                solver = problem_all[i].solver;
                problem_all[i].solve()
                out = [solver.getIterationNumber(), solver.getKSP().getIterationNumber(), solver.getConvergedReason(), solver.getFunctionNorm()]
                print_log(problem_str[i], out)
                iter_all.append(out[0]); 
                conv_reason_all.append(out[2])
                Fnorm_all.append(out[3])
            ##
            Fnorm = mpi_max(np.max(Fnorm_all))
            iter = mpi_max(np.max(iter_all))
            conv_reason = mpi_min(np.min(conv_reason_all))
            
            ##
            # interpolate
            for i in range(len(interpolate_all)):
                interpolate_all[i].eval()

            ## evaluate rates
            disp_dot.x.array[:] = (disp.x.array - disp_n.x.array) / dtval.value
            phif_dot.x.array[:] = (phif.x.array - phif_n.x.array) / dtval.value 
            phi_dot.x.array[:] = (phi.x.array - phi_n.x.array) / dtval.value 
            alpha_dot.x.array[:] = (alpha.x.array - alpha_n.x.array) / dtval.value 
            
            ## compute Error norm
            err = [];
            err.append(fem_assemble_scalar(phif - phif_old)); 
            err.append(fem_assemble_scalar(phi - phi_old)); 
            err.append(fem_assemble_scalar(alpha - alpha_old)); 
            mpi_print("AM iteration: {:d}, error: {:.4e}, {:.4e}, {:.4e}".format(iStagger, err[0], err[1], err[2]))
            err = np.max(err[0:2]) # select which error for 

            if( (err < Stagger_MaxErr) or (istep <istepAdapt) or (Fnorm > errMax)): break 
        mpi_print("AM iteration completed after: {:d} iterations, Fnorm: {:.4e}.".format(iStagger, Fnorm))
               

        ## condition for next load step without adpativity
        if (istep < istepAdapt): 
            # update time
            t_n = t
            t = t_n + dtime # time
            break 
        
        ### Adaptive time step "dtime" based on incremental norm and number of SNES iterations
        if ( kflagAdaptiveTime and (dtime <= dtime_Max) and (dtime > dtime_Min) and (t > timeAdapt)):
            # compute norm of increment of "phi"
            err_phi = fem_assemble_scalar(phif - phif_n); 
            mpi_print("Adaptive time:: increment norm: {:.4e}".format(err))

            # time adaptivity
            if (((err > errMax) or (Fnorm > errMax) or np.isnan(Fnorm) or np.isinf(Fnorm))): 
                dtime = max(dtimeFrac_Min*dtime, dtime_Min) # decrease time increment
                t = t_n # reset time
                # reset to old values
                # global vars
                for i in range(len(ww)):
                    updateVar(ww[i], ww_n[i]); updateVar(ww[i], ww_n[i]);
            #
            elif( iter < iter_Max ):
                dtime = min(dtimeFrac_Max*dtime, dtime_Max) # increase the next time increment (without reset)
            else:
                dtime = max(dtimeFrac_Min*dtime, dtime_Min) # decrease the next time increment (without reset)

        ## 
        elif(kflagAdaptiveTimeAmp): # direct prescription of dtime through amplitude function
            dtime = dtime_amp

        ## update time (in all cases adaptive/non-adaptive)
        t_n = t
        t = t_n + dtime # time
        mpi_print("dtime: {:.4e}".format(dtime))

    ## write logs
    if( istep % xlog_interval == 0 or (istep < istepAdapt) or (t>= Tmax - 0.5*dtime) ): 
        mpi_print("write log")      
        # corrosion/fracture pit depth
        # computePitLoc(pit_x, kflagCoord:int, kflag:int,  dof_index)
        # kflagCoord :: 0:x, 1:y, z:2 | kflag : 0:min; 1:max
        val = phif.x.array[:]; # get the numpy array
        dof_index = np.where( val > 0.8 ) # dof indices of the values above a certain threshold 
        pit_x = computePitLoc(pit_x, 0, kflagPitLoc, dof_index)
        pit_y = computePitLoc(pit_y, 1, kflagPitLoc, dof_index)
        # load-disp
        force_normal, force = eval_external_mech(); # , MechWorkExt, MechPowerExt
        # energy
        EnergyMech = mpi_sum( dolfinx.fem.assemble_scalar(Energy_mech) );
        EnergyFrac = mpi_sum( dolfinx.fem.assemble_scalar(Energy_frac) );
        EnergyChem = mpi_sum( dolfinx.fem.assemble_scalar(Energy_chem) );
        DissFrac = mpi_sum( dolfinx.fem.assemble_scalar(Diss_frac) );
        DissChem = mpi_sum( dolfinx.fem.assemble_scalar(Diss_chem) );
        MechPowerExt = mpi_sum( dolfinx.fem.assemble_scalar(MechPower_ext) );
        MechWorkExt = mpi_sum( dolfinx.fem.assemble_scalar(MechWork_ext) );
        EnergyDot = mpi_sum( dolfinx.fem.assemble_scalar(Energy_dot) ); 
        ## Error = \dot{F} + D - P_ext (first law)
        PowerErr = EnergyDot + DissFrac + DissChem - MechPowerExt 

        ## Point evalutation
        if (FuncEval["kflagEvalPoint"] == 1):
            pt = FuncEval["point"]
            # pt = [pit_x, pit_y]
            phif_eval = evaluate_function(phif, pt)
            phi_eval = evaluate_function(phi, pt)
            alpha_eval = evaluate_function(alpha, pt)
            Gamma_eval = evaluate_function(Gamma, pt)

            phif_dot_eval = evaluate_function(phif_dot, pt)
            phi_dot_eval = evaluate_function(phi_dot, pt)
            alpha_dot_eval = evaluate_function(alpha_dot, pt)

            # save data
            mpi_print("pit: {:.6e}, u: {:.4e}, force: {:.4e}, {:.4e}, {:.4e}, phif: {:.4e}, phi: {:.4e}, alpha: {:.4e}, Gamma: {:.4e}, phi_dot: {:.4e}, {:.4e}, {:.4e}, EnergyMech: {:.4e}, EnergyFrac: {:.4e}, EnergyChem: {:.4e}, MechWorkExt: {:.4e}, MechPowerExt: {:.4e}, DissFrac: {:.4e}, DissChem: {:.4e}, EnergyDot: {:.4e}, PowerErr: {:.4e}".format(pit_x, uAppl.value, force_normal, force[0], force[1], phif_eval, phi_eval, alpha_eval, Gamma_eval, phif_dot_eval, phi_dot_eval, alpha_dot_eval, EnergyMech, EnergyFrac, EnergyChem, MechWorkExt, MechPowerExt, DissFrac, DissChem, EnergyDot, PowerErr));
            f_log.write("{:.6e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}, {:.4e}\n".format(t_n, pit_x, uAppl.value, force_normal, force[0], force[1], phif_eval, phi_eval, alpha_eval, Gamma_eval, phif_dot_eval, phi_dot_eval, alpha_dot_eval, EnergyMech, EnergyFrac, EnergyChem, MechWorkExt, MechPowerExt, DissFrac, DissChem, EnergyDot, PowerErr))
    
    ## graphical output -----------------------------------
    if(istep % xout_interval == 0 or t>= Tmax - 0.5*dtime):
        for i in range(len(map_all)): map_all[i].eval() # mapping 
        mpi_print("xout")
        ##### individual xdmf for each loadstep ####
        if(kflagXOUT==0):
            xoutname = fname_+"_"+str(istep)
            xout = xoutname + ".xdmf"; 
            xout = XDMFFile(MPI.COMM_WORLD, xout,'w', encoding=xout_encoding)
            xout.write_mesh(msh); 
            for i in range(len(xout_vars)):
                xout.write_function(xout_vars[i], t_n); 
            xout.close();
        ########## single file for all output #############
        if(kflagXOUT==1):
            for var in xout_vars: xout.write_function(var, t_n)
        ########## VTX #############
        if(kflagXOUT==2): xout.write(t_n) # write to VTX
    
    ## update second last converged solution (and t_n variables for time adaptivity) ----- 
    mpi_print("update variables")
    # interpolate
    for i in range(len(interpolate_all)):
        interpolate_all[i].eval()
    # global variables
    for i in range(len(ww)):
        updateVar(ww_nn[i], ww_n[i]); updateVar(ww_n[i], ww[i]);
    # local variables
    for i in range(len(wwL)):
        updateVar(wwL_n[i], wwL[i]);

    ## update load step
    istep += 1  

## close files 
f_log.close();
xout.close();

# simulation time
end_time = MPI.Wtime()
mpi_print("\nSimulation completed in: {:.1e} s".format(end_time-start_time))
