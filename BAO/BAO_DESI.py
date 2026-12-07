import numpy as np
import os, sys, emcee, h5py
from multiprocessing import Pool

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import sne_functions as sne

from LikeClass import FS8Data, FS8Theory, FS8Likelihood
from LikeClass import BAOData, BAOLikelihood
from LikeClass import JointLikelihood, ParamSpace

nwalkers, nsteps, save_interval = 30, 40000, 10000          # your values
savefilename  = "bao_fs8_semPV.h5" ; wlowz = False

path_savefile = "/share/storage3/bets/camilo_storage3/BAO/chains"

PARAMS = ["Ok", "Om", "sig8", "H0", "gamma", "rd"] 
space = ParamSpace(free=["Om", "sig8", "H0", "gamma","rd"],
                   fixed={"Ok": 0.0},params=PARAMS)

PRIOR = {"Om": (0.05, 0.5), "sig8": (0.3, 1.2), "H0": (40, 100), 
        "gamma": (0.0, 1.5), "rd": (100, 200),}

INIT = {
    "Om":   lambda s: np.random.normal(0.3, 0.03, s),
    "sig8": lambda s: np.random.normal(0.83, 0.04, s),
    "H0":   lambda s: np.random.uniform(60, 85, s),
    "gamma":lambda s: np.random.normal(0.55, 0.15, s),
    "rd" :  lambda s: np.random.uniform(130, 170, s)
}

def logprior(p):
    for k, (lo, hi) in PRIOR.items():
        if not (lo < p[k] < hi):
            return -np.inf
    return 0.0

# ---------- build ----------
bao_data = BAOData("/share/storage3/bets/camilo_storage3/BAO/data/DESI_DR2_BAO_measurements.csv")
bao_like = BAOLikelihood(bao_data)

fs8_data    = FS8Data(with_lowz=wlowz)
fs8_like = FS8Likelihood(fs8_data, FS8Theory(fs8_data.z))
like    = JointLikelihood(bao_like, fs8_like)

def logprob_free(theta_free):
    """ emcee calls: log prior + log likelihood"""
    p = space.to_dict(theta_free)
    lp = logprior(p)
    if not np.isfinite(lp):
        return -np.inf
    return lp + like.loglike(p)


if __name__ == "__main__":
    filepath = os.path.join(path_savefile, savefilename)
    ndim = space.ndim

    # initial positions, shape (nwalkers, ndim), columns in the order of space.free
    p0 = np.stack([INIT[k](nwalkers) for k in space.free], axis=-1)
    assert all(np.isfinite(logprob_free(x)) for x in p0), "some walkers start outside the prior"

    with Pool() as pool:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, logprob_free, pool=pool)

        initial_positions = p0
        total_chunks = nsteps // save_interval
        for chunk in range(total_chunks):
            print(f"Running chunk {chunk + 1}/{total_chunks} ({save_interval} steps)...")
            sampler.run_mcmc(initial_positions, save_interval, progress=True)

            print(f"Saving progress to {filepath}...")
            sne.save_to_h5_emcee(filepath, sampler, save_interval,
                     free_params=space.free, fixed_params=space.fixed)
            initial_positions = sampler.get_chain()[-1, :, :]