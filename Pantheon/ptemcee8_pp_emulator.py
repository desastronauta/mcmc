import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
from astropy.cosmology import LambdaCDM
import numpy as np
import ptemcee, h5py
from multiprocessing import Pool
# import my module
sys.path.append(os.path.expanduser('../'))
import sne_functions as sne
from sne_functions import c

import pickle
with open("/home/camilo/peculiarvelocities/emulator_4d/emulator.pkl", "rb") as f:
    emu = pickle.load(f)

nmod = 628
ndim = 8 ; nwalkers = 50 ; ntemps=4 ; nsteps=15000; save_interval = 1500#
path_savefile = "/share/storage3/bets/camilo_storage3/Pantheon/"
savefilename = 'ptemcee_pp_emu_v2.h5'

data = sne.Pantheon_data()

def logprior(theta):
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    OL = 1-Om-Ok
    h = H0/100
    #################### priors
    if not (4*Ok**3 + 27*OL*Om**2 > 0): return -np.inf

    if not (-0.6<Ok<0.6)     : return -np.inf
    if not (0<OL<1)          : return -np.inf
    if not (0<Om<1.5)        : return -np.inf 
    if not (0.005<Ob<0.2)    : return -np.inf
    if not (Om>Ob)           : return -np.inf
    if not (0<sig8<2)        : return -np.inf
    if not (40<H0<100)       : return -np.inf
    if not (20<Mag<26)       : return -np.inf
    if not (-1<gamma<3)      : return -np.inf
    if not (1<sigv<500)      : return -np.inf

    #### prior BBN
    prior_bbn = ((Ob*h*h - 0.02196) / 0.00063)**2
    return - 0.5 * prior_bbn

def logprob_8(theta):
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    OL = 1-Om-Ok

    #################### theory - model (Astropy)
    cosmo = LambdaCDM(H0=H0, Om0=Om, Ode0=OL, Ob0=Ob)
    rcomh = cosmo.comoving_transverse_distance(data['zCMB']).value*h
    lum_dis = rcomh/h*H0/c*(1+data['zHEL'])
    vecdif = data['mB'] - 5*np.log10(lum_dis) - Mag

    ###
    cov_tot = data['cov'].copy()
    try:
        cov_emul = sne.cov_emulated(theta, data, rcomh, nmod,emu)
        non_lin = (5/np.log(10)/c)**2 * ( sigv**2 - 240**2 )
        cov_emul += np.diag(non_lin/(data['zCMB'][:nmod])**2)
        n = cov_emul.shape[0]
        cov_full = np.zeros_like(data['cov'])
        cov_full[:n, :n] = cov_emul
        cov_tot += cov_full
    except Exception as e:
        print(f"Could not compute emulated covariance: {e}", 'for theta=', theta)
    ###
    if np.all(cov_tot == data['cov']) : return -np.inf 

    if np.all( np.linalg.eigvals(cov_tot) > 0):
        pass
    else: return -np.inf
    
    inv_cov_tot = np.linalg.inv(cov_tot)
    signo, log_det_tot = np.linalg.slogdet(cov_tot)
    inv_L_tot_fil = np.linalg.cholesky(inv_cov_tot)
    ####################

    mahalanobis = np.linalg.multi_dot([vecdif,inv_L_tot_fil,inv_L_tot_fil.T,vecdif])
    return -0.5 * mahalanobis - 0.5 * log_det_tot

# Parameter-specific initialization
def create_custom_initial_positions(ntemps, nwalkers, ndim):
    """
    Create initial positions with different distributions for each parameter
    Ok, Om, Ob, sig8, h0, Mag, gamma, sigv
    """
    initial_positions = np.zeros((ntemps, nwalkers, ndim))

    initial_positions[:, :, 0] = np.random.normal(0, 0.05, size=(ntemps, nwalkers))
    initial_positions[:, :, 1] = np.random.normal(0.35, 0.05, size=(ntemps, nwalkers))
    initial_positions[:, :, 2] = np.random.normal(0.042, 0.005, size=(ntemps, nwalkers))
    initial_positions[:, :, 3] = np.random.uniform(0.4, 1, size=(ntemps, nwalkers))
    initial_positions[:, :, 4] = np.random.normal(70, 5, size=(ntemps, nwalkers))
    initial_positions[:, :, 5] = np.random.normal(23.8, 0.1, size=(ntemps, nwalkers))
    initial_positions[:, :, 6] = np.random.uniform(0.3, 0.7, size=(ntemps, nwalkers))
    initial_positions[:, :, 7] = np.random.normal(300, 10, size=(ntemps, nwalkers))
    
    return initial_positions

print('getting into the pool')

with Pool() as pool:
    print("Running Parallel Tempered MCMC...", flush=True)

    sampler = ptemcee.Sampler(nwalkers, ndim, logprob_8, logprior,
                            ntemps=ntemps, pool=pool)  
    
    initial_positions = create_custom_initial_positions(ntemps, nwalkers, ndim)
    # Run in chunks of save_interval steps
    total_chunks = nsteps // save_interval
    for chunk in range(total_chunks):
        print(f"Running chunk {chunk + 1}/{total_chunks} ({save_interval} steps)...", flush=True)
        #################################
        for t in range(ntemps):
            for w in range(nwalkers):
                theta = initial_positions[t, w]
                lp = logprior(theta)
                ll = logprob_8(theta) if np.isfinite(lp) else np.nan

                if not np.isfinite(lp) or not np.isfinite(ll):
                    print(
                        f"Outside support: temp={t}, walker={w}, theta={theta}, "
                        f"logprior={lp}, logprob={ll}",
                        flush=True,
                    )
        #################################
        # Run the sampler for save_interval steps
        sampler.run_mcmc(initial_positions, save_interval)
        # Save progress to HDF5 file
        print(f"Saving progress to {savefilename}...", flush=True)
        sne.save_to_h5(os.path.join(path_savefile, savefilename), sampler, save_interval)

        # Update initial positions to the current state for the next chunk
        initial_positions = sampler.chain[:, :, -1, :]  # Last position of each walker
