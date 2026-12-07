import os, sys
import numpy as np
from astropy.table import Table
from scipy.linalg import block_diag
from scipy.integrate import cumulative_trapezoid
import ptemcee
from astropy.cosmology import LambdaCDM
from scipy.interpolate import interp1d

if not hasattr(np, "float"):
    np.float = float

sys.path.append(os.path.expanduser('~'))
from sne_functions import c
import sne_functions as sne

class SNData:
    def __init__(self, data):
        self.zhd = np.asarray(data["zHD"])
        self.zcmb = np.asarray(data["zCMB"])
        self.zhel = np.asarray(data["zHEL"])
        self.mB   = np.asarray(data["mB"])
        self.cov  = np.asarray(data["cov"])
        self.raw  = data

class LCDMSNTheory:                      
    def __init__(self, sn):
        self.sn = sn
    def predict(self, p):
        h = p["H0"] / 100
        cosmo = LambdaCDM(H0=p["H0"], Om0=p["Om"], Ode0=1 - p["Om"] - p["Ok"], Ob0=p["Ob"])
        if self.sn.cov is None:
            rcomh = cosmo.comoving_transverse_distance(self.sn.zhd).value * h
        else:
            rcomh = cosmo.comoving_transverse_distance(self.sn.zcmb).value * h
        lum_dis = rcomh * 100 / c * (1 + self.sn.zhel)
        return rcomh, 5 * np.log10(lum_dis)

class PVCovariance:
    def __init__(self, sn, nmod, method="exact", emulator=None):
        self.sn, self.nmod = sn, nmod
        self.method = method

        if method == "exact":
            self.cov_func = sne.cov_davis_new
        elif method == "emulated":
            if emulator is None:
                raise ValueError("You must provide emulator file.")
            self.cov_func = sne.cov_emulated
            self.emulator = emulator
        else:
            raise ValueError(f"Unknown covariance method: {method}")

    def __call__(self, p, rcomh):
        #the only place order matters is in cov_davis_new function
        if self.method == "emulated":
            cov_emul = self.cov_func(p, self.sn.raw, rcomh, self.nmod, self.emulator)
            non_lin = (5/np.log(10)/c)**2 * ( p['sigv']**2 - 240**2 )
            cov_emul += np.diag(non_lin/(self.sn.raw['zCMB'][:self.nmod])**2)
            cov_full = np.zeros_like(self.sn.raw['cov'])
            cov_full[:self.nmod, :self.nmod] = cov_emul
            return cov_full
        
        theta_list = [p[k] for k in ["Ok", "Om", "Ob", "sig8", "H0", "Mag", "gamma", "sigv"]]
        return self.cov_func(theta_list, self.sn.raw, rcomh, self.nmod)
        
class SNPVLikelihood:
    def __init__(self, sn, theory, pvcov):
        self.sn, self.theory, self.pvcov = sn, theory, pvcov
        if pvcov is None:
            self._L = np.linalg.cholesky(self.sn.cov)
            self._logdet = 2 * np.sum(np.log(np.diag(self._L)))

    def loglike(self, p):
        rcomh, mu_like = self.theory.predict(p)
        vecdif = self.sn.mB - mu_like - p["Mag"]

        if self.pvcov is None:
            L, logdet = self._L, self._logdet
        else:
            cov_pv = self.pvcov(p, rcomh)
            if np.all(cov_pv == -np.inf):
                return -np.inf
            cov_tot = self.sn.cov + cov_pv
            try:
                L = np.linalg.cholesky(cov_tot)
            except np.linalg.LinAlgError:
                return -np.inf
            logdet = 2 * np.sum(np.log(np.diag(L)))

        y = np.linalg.solve(L, vecdif)
        return -0.5 * (y @ y) - 0.5 * logdet

class FS8Data:                            # unchanged
    def __init__(self, with_lowz):
        fs8_data = {'z':[0.07,0.295,0.510,0.706,0.930,1.317,1.491],
            'fsig8':[0.4497,0.378,0.516,0.484,0.422,0.375,0.435],
            'fsig8_err':[0.055,0.094,0.061,0.055,0.048,0.043,0.045],
            'tracer':['BGS+PV','BGS','LRG1','LRG2','LRG3','ELG2','QSO']}

        self.z     = np.asarray(fs8_data["z"])[1:]
        self.fsig8 = np.asarray(fs8_data["fsig8"])[1:]
        self.err   = np.asarray(fs8_data["fsig8_err"])[1:]
        
        if with_lowz:
            self.z     = np.asarray(fs8_data["z"])
            self.fsig8 = np.asarray(fs8_data["fsig8"])
            self.err   = np.asarray(fs8_data["fsig8_err"])

class FS8Theory:
    def __init__(self, z, nz=500):        
        self.z = np.asarray(z)
        self.z_dense = np.linspace(0, np.max(self.z), nz)
        self.dz = np.diff(self.z_dense)

    def predict(self, Ok, Om, sig8, gamma):   
        z_dense, dz = self.z_dense, self.dz
        Ez2 = Om * (1 + z_dense)**3 + Ok * (1 + z_dense)**2 + (1 - Om - Ok)
        Omega_m = Om * (1 + z_dense)**3 / Ez2
        f = Omega_m**gamma

        integrand = f / (1 + z_dense)
        I = np.zeros_like(z_dense)
        I[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dz)

        fsigma8 = f * sig8 * np.exp(-I)
        return interp1d(z_dense, fsigma8, kind="cubic")(self.z)

class FS8Likelihood:
    def __init__(self, data, theory):
        self.data, self.theory = data, theory

    def loglike(self, p):
        fs8_theory = self.theory.predict(p["Ok"], p["Om"], p["sig8"], p["gamma"])
        chi2 = np.sum(((self.data.fsig8 - fs8_theory) / self.data.err)**2)
        return -0.5 * chi2

class JointLikelihood:    

    def __init__(self, *likes):
        self.likes = likes

    def loglike(self, p):
        total = 0.0
        for l in self.likes:
            total += l.loglike(p)
            if not np.isfinite(total):
                return -np.inf
        return total


class BAOData:

    def __init__(self, filename):

        data = Table.read(filename, format="ascii.csv")

        self.obs, self.z_used, self.obs_type, blocks = [], [], [], []

        for row in data:

            z = row["z_eff"]

            if np.isfinite(row["DM_over_rd"]):   # anisotropic BAO

                DM, DH = row["DM_over_rd"], row["DH_over_rd"]
                sDM, sDH = row["DM_over_rd_err"], row["DH_over_rd_err"]
                rho = row["rM_H"]

                self.obs += [DM, DH]
                self.z_used += [z, z]
                self.obs_type += ["DM", "DH"]

                blocks.append([
                    [sDM**2, rho*sDM*sDH],
                    [rho*sDM*sDH, sDH**2]
                ])

            elif np.isfinite(row["DV_over_rd"]): # BGS isotropic BAO

                self.obs.append(row["DV_over_rd"])
                self.z_used.append(z)
                self.obs_type.append("DV")

                s = row["DV_over_rd_err"]
                blocks.append([[s**2]])

        self.obs = np.array(self.obs)
        self.z_used = np.array(self.z_used)

        self.cov = block_diag(*blocks)
        self.inv_cov = np.linalg.inv(self.cov)

class FlatLCDMBAOTheory:

    def __init__(self, z):
        self.z = np.asarray(z)
        self.z_int = np.linspace(0, np.max(self.z), 5000)

    def compute_DM_DH_DV(self, p):

        z_int = self.z_int
        z = self.z

        E = np.sqrt( p["Om"] * (1.0 + z_int)**3 + (1.0 - p["Om"]) )
        DM_int = 2997.92458 * cumulative_trapezoid(1.0 / E, z_int, initial=0)
        DM = interp1d(z_int, DM_int, kind="cubic")(z)
        Hz = np.sqrt(p["Om"] * (1.0 + z)**3 + (1.0 - p["Om"]))
        DH = 2997.92458 / Hz
        DV = (z * DM**2 * DH)**(1.0 / 3.0)

        return DM, DH, DV

    def predict(self, p):

        h = p["H0"] / 100.0
        DM, DH, DV = self.compute_DM_DH_DV(p)

        return DM / (h * p["rd"]), DH / (h * p["rd"]), DV / (h * p["rd"])

class BAOLikelihood:

    def __init__(self, data):

        self.data = data
        self.theory = FlatLCDMBAOTheory(data.z_used)
        types = np.array(data.obs_type)
        self.idx = {t: np.where(types == t)[0] for t in ("DM", "DH", "DV")}
        
    def loglike(self, p):
        DM, DH, DV = self.theory.predict(p)
        lookup = {"DM": DM, "DH": DH, "DV": DV}

        model = np.empty(len(self.data.obs))
        for t, idx in self.idx.items():
            model[idx] = lookup[t][idx]

        delta = model - self.data.obs
        return -0.5 * delta @ self.data.inv_cov @ delta


class ParamSpace:
    def __init__(self, free, fixed, params):
        assert not set(free) & set(fixed), "a parameter can't be both free and fixed"
        assert set(free) | set(fixed) == set(params), "every parameter must be free or fixed"
        self.free, self.fixed = list(free), dict(fixed)
        self.ndim = len(self.free)
    def to_dict(self, theta_free):
        p = dict(zip(self.free, theta_free))
        p.update(self.fixed)
        return p
    def initial_positions(self, ntemps, nwalkers):
        return np.stack([INIT[k]((ntemps, nwalkers)) for k in self.free], axis=-1)
