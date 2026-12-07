import numpy as np
import pandas as pd
from scipy.integrate import trapezoid, quad
from scipy.interpolate import interp1d, InterpolatedUnivariateSpline
import os, h5py, sys
import json

from flip import utils, data_vector, __flip_dir_path__
from flip.covariance import covariance, contraction, fitter, plot_utils
from flip.power_spectra import compute_power_spectra

camb_mod_path = "/home/camilo/cocoa/Cocoa/external_modules/code/CAMB_GammaPrime_Growth"
sys.path.insert(0, camb_mod_path)
import camb
from camb import model
print('Using CAMB %s installed at %s'%(camb.__version__,os.path.dirname(camb.__file__)))

from astropy.io import fits
from astropy.table import Table

c = 299792.458 ; ns=0.965

##### Emulador
sys.path.append(os.path.expanduser('/home/camilo/peculiarvelocities/emulator_4d/'))
import emu_common as C
import pickle
twopi2 = 2*np.pi*np.pi


def cov_emulated(theta, data, rcomh, nmod, emu):
    #Ok, Om, Ob, sig8, H0, gamma = p['Ok'], p['Om'], p['Ob'], p['sig8'], p['H0'], p['gamma']
    Ok, Om, Ob, sig8, H0, _, gamma, _ = theta
    h = H0/100
    ra, dec = data['RA'][:nmod] , data['DEC'][:nmod]
    z = data['zCMB'][:nmod]
    rcomh = rcomh[:nmod]
    I0, I2 = emu.predict([Ok, Om, Ob, h])
    cov_emu = C.build_covariance(I0, I2, ra, dec, rcomh, s8=sig8)
    # prefactor_vec(Ok, Om,h, gamma, zcmb):
    OL = 1-Om-Ok
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*np.sqrt(Ok)) 
        ckvec = np.cosh(rcomh/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*np.sqrt(-Ok))
        ckvec = np.cos(rcomh/R0)
    else : ckvec = np.ones(nmod) # flat universe

    lumdish = rcomh*(1+data['zHEL'][:nmod])
    prefact = 5/np.log(10)*(1-(1+z)**2 /Hub_h(Om,OL,z)/lumdish*ckvec)
    D_ofgamma = np.array([growth_function_fromf(Om, OL, gamma, reds) for reds in z])
    G_der_tau = - f_woh(Om,OL,gamma,z)*D_ofgamma/(1+z)*Hub_h(Om,OL,z)*h
    v = np.array(prefact*G_der_tau)
    return np.outer(v, v) * cov_emu /twopi2

######
def cov_davis_new(theta, data, rcomh, nmod):
    rdirs = data['rdir']
    zvecc = data['zCMB']
    Nsns = len(zvecc)
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    Oc = Om - Ob
    OL = 1-Om-Ok
    ####################
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=Oc*h*h, omk=Ok)#, gamma0=gamma, gamma1=0)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    try:
        results = camb.get_results(pars)
    except camb.CAMBError:
        print('Ok, Om, Ob, sig8, H0, Mag, gamma, sigv: ', theta)
        return -np.inf
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 1024)
    pk = pk*(sig8/sigma8)**2
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    twopi2 = 2*np.pi**2
    nonlinpart = (sigv/c)**2 - (240/c)**2
    nonlinpart = constant*constant*nonlinpart

    rs = rcomh
    lumdish = rcomh*(1+data['zHEL'][:nmod])

    D_ofgamma = np.array([growth_function_fromf(Om, OL, gamma, reds) for reds in zvecc])
    Gfactor = - f_woh(Om,OL,gamma,zvecc)*D_ofgamma/(1+zvecc)

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub_h(Om,OL,zi)/lumdish[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub_h(Om,OL,zj)/lumdish[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub_h(Om,OL,zi)*h
            G_der_tau_j = Gfactor[j]*Hub_h(Om,OL,zj)*h

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
                if i==j: nonlin = nonlinpart/zi/zi
                else: nonlin = 0
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0            

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest

def twopt_corr_davis(theta, data, rcomh, nmod):
    rdirs = data['rdir']
    zvecc = data['zCMB']
    Nsns = len(zvecc)
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    Oc = Om - Ob
    OL = 1-Om-Ok
    ####################
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=Oc*h*h, omk=Ok)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    try:
        results = camb.get_results(pars)
    except camb.CAMBError:
        print('Ok, Om, Ob, sig8, H0, Mag, gamma, sigv: ', theta)
        return -np.inf
    ####################
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]
    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 1024)
    pk = pk*(sig8/sigma8)**2
    ############

    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    twopi2 = 2*np.pi**2
    rs = rcomh

    for i in range(nmod):
        zi = zvecc[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar

            ctest[i][j] = e_corrij 
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest


def Pantheon_data():
    dtype = {
    'names': ('CID', 'IDSURVEY', 'zHD', 'zHDERR', 'zCMB', 'zCMBERR', 'zHEL',
              'zHELERR', 'm_b_corr', 'm_b_corr_err_DIAG', 'MU_SH0ES',
              'MU_SH0ES_ERR_DIAG', 'CEPH_DIST', 'IS_CALIBRATOR',
              'USED_IN_SH0ES_HF', 'c', 'cERR', 'x1', 'x1ERR', 'mB', 'mBERR',
              'x0', 'x0ERR', 'COV_x1_c', 'COV_x1_x0', 'COV_c_x0', 'RA', 'DEC',
              'HOST_RA', 'HOST_DEC', 'HOST_ANGSEP', 'VPEC', 'VPECERR', 'MWEBV',
              'HOST_LOGMASS', 'HOST_LOGMASS_ERR', 'PKMJD', 'PKMJDERR', 'NDOF',
              'FITCHI2', 'FITPROB', 'm_b_corr_err_RAW', 'm_b_corr_err_VPEC',
              'biasCor_m_b', 'biasCorErr_m_b', 'biasCor_m_b_COVSCALE',
              'biasCor_m_b_COVADD'),
    'formats': ['U10'] + ['f8']*46  # 'U10' for the first 'string' column, 'f8' for the numeric columns
    }

    file_path = "/share/storage3/bets/camilo_storage3/Pantheon/Pantheon+SH0ES.dat"
    data = np.genfromtxt(file_path, skip_header=1, dtype=dtype)

    file_path = "/share/storage3/bets/camilo_storage3/Pantheon/Pantheon+SH0ES_STAT+SYS.cov"
    cov_vec = np.loadtxt(file_path, delimiter=' ') 
    matrix_size = int(np.sqrt(len(cov_vec[1:])))
    cov_matrix = np.reshape(cov_vec[1:], (matrix_size, matrix_size))

    zHD = data['zHD'].T
    zvec = data['zCMB'].T
    zHEL = data['zHEL'].T
    mvec = data['m_b_corr'].T
    RA = data['RA'].T
    DEC = data['DEC'].T

    indxs = np.where(zvec>=0.01)
    zvec_HD = zHD[indxs]
    zvec_CMB = zvec[indxs]
    mvecc = mvec[indxs]
    zvec_HEL = zHEL[indxs]

    RA_vecc = RA[indxs]
    DEC_vecc = DEC[indxs]

    cov_matrix_fil = cov_matrix[indxs[0],:]
    cov_matrix_fil = cov_matrix_fil[:,indxs[0]]  # Eliminar columnas
    cov_pan_fil = cov_matrix_fil

    RA_rad = RA_vecc*np.pi/180
    DEC_rad = DEC_vecc*np.pi/180
    rdirs = []
    for i in range(len(zvec_CMB)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.cos(RAi)*np.cos(DECi),np.sin(RAi)*np.cos(DECi),np.sin(DECi)])
        rdirs.append(diri)

    return {'mB': mvecc,
            'zHD': zvec_HD,
            'zCMB': zvec_CMB,
            'zHEL': zvec_HEL,
            'RA': RA_rad,
            'DEC': DEC_rad,
            'cov': cov_pan_fil,
            'rdir': rdirs,
            'ID': data['CID'][indxs],
            #'covPV': cov_PV_fil
            }

def Dovekie_data():
    # Load data
    metadata = pd.read_csv('/share/storage3/bets/camilo_storage3/DES/dovekie/DES-Dovekie_Metadata.csv',
                            sep=r'\s+')
    cov_data = np.load('/share/storage3/bets/camilo_storage3/DES/dovekie/STAT+SYS.npz')
    
    data_HD = Table.read("/share/storage3/bets/camilo_storage3/DES/dovekie/DES-Dovekie_HD.csv", format="ascii", comment="#")

    with fits.open("/share/storage3/bets/camilo_storage3/DES/DES-SN5YR_LOWZ_HEAD.FITS.gz") as hdul:
        table_data = hdul[1].data
    df_lowz = pd.DataFrame(table_data)

    with fits.open("/share/storage3/bets/camilo_storage3/DES/DES-SN5YR_Foundation_HEAD.FITS.gz") as hdul:
        table_data = hdul[1].data
    df_found = pd.DataFrame(table_data)
    ### PVS ###
    cov_PV_dove = np.load('/share/storage3/bets/camilo_storage3/DES/dovekie/VPEC.npz')
    cov_PV_dove = from_cov_flat_to_full(cov_PV_dove['cov'])
    cov_PV_dove = np.linalg.inv(cov_PV_dove)
    ###########
    # Extract the needed data
    # getting mb_corr
    alpha = 0.169 - 0.0004; beta = 3.14 + 0.0040 ; gamma = 0.033 + 0.000 ; M = -29.96210
    mb_corr = - 2.5*np.log10(metadata['x0']) + alpha*metadata['x1'] - beta*metadata['c'] - metadata['biasCor_mu'] - M
    delta = metadata['MU'] - mb_corr
    delta = [res + gamma/2 if res < 0 else res - gamma/2 for res in delta]
    mb_corr = metadata['MU'] - delta -19.32325

    zCMB_dove = metadata['zCMB'].to_numpy()
    zHEL_dove = metadata['zHEL'].to_numpy()
    RA_dove = metadata['HOST_RA'].to_numpy()
    DEC_dove = metadata['HOST_DEC'].to_numpy()
    metadata_ids = metadata['CID'].to_numpy()
    MU_dove = metadata['MU'].to_numpy()

    cov_dove_inv = from_cov_flat_to_full(cov_data['cov'])
    cov_dove = np.linalg.inv(cov_dove_inv)
    # ordenar la matriz de covariancia segun el orden de metadata
    idx = [np.where(data_HD['CID'] == id_val)[0][0] for id_val in metadata_ids]
    zHD = data_HD['zHD'][idx]
    cov_dove = cov_dove[np.ix_(idx, idx)]
    cov_PV_dove = cov_PV_dove[np.ix_(idx, idx)]
    #z_lowz = df_lowz['REDSHIFT_FINAL'].to_numpy()
    lowz_ids = df_lowz['SNID'].to_numpy()
    lowz_ids = np.array([s.strip() for s in lowz_ids])
    RA_lowz = df_lowz['RA'].to_numpy()
    DEC_lowz = df_lowz['DEC'].to_numpy()

    #z_found = df_found['REDSHIFT_FINAL'].to_numpy()
    found_ids = df_found['SNID'].to_numpy()
    found_ids = np.array([s.strip() for s in found_ids])
    RA_found = df_found['RA'].to_numpy()
    DEC_found = df_found['DEC'].to_numpy()

    # extraer RA y DEC de las SNe comunes y unificar con los otros datos
    # Crear diccionarios combinados
    coords_dict = {}
    for ids, ras, decs in [(lowz_ids, RA_lowz, DEC_lowz), (found_ids, RA_found, DEC_found)]:
        for sid, ra, dec in zip(ids, ras, decs):
            coords_dict[sid] = (ra, dec)

    # Crear arrays corregidos (copias)
    RA_dove_corrected = RA_dove.copy()
    DEC_dove_corrected = DEC_dove.copy()

    for i, cid in enumerate(coords_dict.keys()):
        if cid in metadata_ids:
            indx = np.where(metadata_ids == cid)[0][0]
            #print(indx)
            #print(cid, RA_dove_corrected[indx], DEC_dove_corrected[indx])
            RA_dove_corrected[indx], DEC_dove_corrected[indx] = coords_dict[cid]
            #print(cid, RA_dove_corrected[indx], DEC_dove_corrected[indx])
            
    indxs = np.argsort(zCMB_dove)
    RA_rad = RA_dove_corrected[indxs]*np.pi/180
    DEC_rad = DEC_dove_corrected[indxs]*np.pi/180
    rdirs = []
    for i in range(len(RA_rad)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.sin(RAi)*np.cos(DECi),np.sin(RAi)*np.sin(DECi),np.cos(RAi)])
        rdirs.append(diri)

    dictfinal = {'mB': mb_corr[indxs],
                'zCMB': zCMB_dove[indxs],
                'zHEL': zHEL_dove[indxs],
                'RA': RA_rad,
                'DEC': DEC_rad,
                'cov': cov_dove[np.ix_(indxs, indxs)],
                'rdir': rdirs,
                'ID': metadata_ids[indxs],
                'MU': MU_dove[indxs],
                'covPV': cov_PV_dove[np.ix_(indxs, indxs)],
                'zHD': zHD[indxs]}
    return dictfinal

def DESY5_data():
    data_dir = '/share/storage3/bets/camilo_storage3/DES'
    file_name = 'DES-SN5YR_HD+MetaData.csv'
    file_path = os.path.join(data_dir, file_name)
    data = pd.read_csv(file_path)
    mB_DES = data['mB_corr'].to_numpy()
    zHD_DES = data['zHD'].to_numpy()
    zCMB_DES = data['zCMB'].to_numpy()
    zHEL_DES = data['zHEL'].to_numpy()
    MUERR_DES = data['MUERR_FINAL'].to_numpy()

    RA_DES = data['HOST_RA'].to_numpy()
    DEC_DES = data['HOST_DEC'].to_numpy()

    diagonal_matrix = np.diag(MUERR_DES)

    # covPV_name = 'VPEC.txt.gz'
    # covPV_path = os.path.join(data_dir, covPV_name)
    # covvecPV = pd.read_csv(covPV_path)
    # matPV_size = int(np.sqrt(len(covvecPV)))
    # cov_mat_PV = np.reshape(covvecPV.to_numpy(), (matPV_size, matPV_size))

    cov_name = 'STAT+SYS.txt.gz'
    cov_path = os.path.join(data_dir, cov_name)
    covvec = pd.read_csv(cov_path)
    mat_size = int(np.sqrt(len(covvec)))
    cov_mat = np.reshape(covvec.to_numpy(), (mat_size, mat_size))
    cov_mat_DES = cov_mat + diagonal_matrix**2

    # Abre el archivo
    with fits.open(os.path.join(data_dir, "DES-SN5YR_LOWZ_HEAD.FITS.gz")) as hdul:
        #hdul.info()  # Revisa las extensiones disponibles
        table_data = hdul[1].data  # Generalmente, la tabla estÃ¡ en la extensiÃ³n 1
    df_lowz = pd.DataFrame(table_data)

    with fits.open(os.path.join(data_dir, "DES-SN5YR_Foundation_HEAD.FITS.gz")) as hdul:
        table_data = hdul[1].data  
    df_found = pd.DataFrame(table_data)

    z_found = df_found['REDSHIFT_FINAL'].to_numpy()
    RA_found = df_found['RA'].to_numpy()
    DEC_found = df_found['DEC'].to_numpy()
    vpec_found = df_found['VPEC'].to_numpy()

    z_lowz = df_lowz['REDSHIFT_FINAL'].to_numpy()
    RA_lowz = df_lowz['RA'].to_numpy()
    DEC_lowz = df_lowz['DEC'].to_numpy()
    VPEC_lowz = df_lowz['VPEC'].to_numpy()


    RA_test = np.zeros(len(zCMB_DES)) ; DEC_test = np.zeros(len(zCMB_DES))
    vtest1 = np.zeros(len(zCMB_DES))  ; ztest1 = np.zeros(len(zCMB_DES))

    prec_z = 1e-5 ; prec_vpec = 1
    for i in range(len(zCMB_DES)):
        for j in range(len(z_found)):
            if (np.abs(zCMB_DES[i] - z_found[j])<prec_z and np.abs(data['VPEC'][i]-vpec_found[j])<prec_vpec):
                ztest1[i] = zCMB_DES[i]
                RA_test[i] = RA_found[j]
                DEC_test[i] = DEC_found[j]

        for j in range(len(z_lowz)):
            if (np.abs(zCMB_DES[i] - z_lowz[j])<prec_z and np.abs(data['VPEC'][i]-VPEC_lowz[j])<prec_vpec):
                ztest1[i] = zCMB_DES[i]
                RA_test[i] = RA_lowz[j]
                DEC_test[i] = DEC_lowz[j]

    RA_rec = RA_DES             ;  DEC_rec = DEC_DES
    RA_rec[RA_rec == -999] = 0  ;  DEC_rec[DEC_rec == -999] = 0
    RA_rec += RA_test           ;  DEC_rec += DEC_test
    # Get sorting indices
    sorted_indices = np.argsort(zCMB_DES)

    # Apply sorting to redshifts, magnitudes, and covariance matrix
    sorted_zCMB_vec = zCMB_DES[sorted_indices]
    sorted_mB_vec = mB_DES[sorted_indices]
    sorted_zHEL_vec = zHEL_DES[sorted_indices]
    sorted_zHD_vec = zHD_DES[sorted_indices]
    sorted_RA_vec = RA_rec[sorted_indices]
    sorted_DEC_vec = DEC_rec[sorted_indices]
    sorted_cov_matrix = cov_mat_DES[np.ix_(sorted_indices, sorted_indices)]
    # sorted_PV_matrix = cov_mat_PV[np.ix_(sorted_indices, sorted_indices)]
    RA_rad = sorted_RA_vec*np.pi/180
    DEC_rad = sorted_DEC_vec*np.pi/180
    rdirs = []
    for i in range(len(sorted_RA_vec)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.sin(RAi)*np.cos(DECi),np.sin(RAi)*np.sin(DECi),np.cos(RAi)])
        rdirs.append(diri)

    #return sorted_mB_vec, sorted_zCMB_vec, sorted_zHEL_vec, rdirs, sorted_cov_matrix, sorted_RA_vec, sorted_DEC_vec #borrar estos ultimos dos vectores
    dictfinal = {'mB': sorted_mB_vec,
                'zHD': sorted_zHD_vec,
                'zCMB': sorted_zCMB_vec,
                'zHEL': sorted_zHEL_vec,
                'RA': RA_rad,
                'DEC': DEC_rad,
                'cov': sorted_cov_matrix,
                'rdir': rdirs,
                'ID': data['CID'][sorted_indices]}
                # 'covPV': sorted_PV_matrix}
    
    return dictfinal

def cov_flip(theta, data, rcomh,nmod):
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    Ocdm = Om-Ob
    OL = 1-Ok-Om
    power_spectrum_settings = {
        'output': 'mPk',
        'Omega_cdm': Ocdm,      # Cold dark matter density parameter
        'Omega_b': Ob,          # Baryon density parameter
        'h': h,                 # Hubble constant (little h)
        #'A_s': As,              # Amplitude of primordial fluctuations
        'sigma8': sig8,       # Amplitude of matter fluctuations
        'n_s': ns,              # Spectral index
        'tau_reio': 0.07,       # Optical depth to reionization
    }

    # 2. Set the numerical sampling for k (in h/Mpc)
    number_points = 1024                 # Number of points to sample
    minimal_wavenumber = 1e-4            # Minimum k value
    maximal_wavenumber = 10.0             # Maximum k value. Use >= 1.0 h/Mpc for stability

    # 3. Generate the power spectrum dictionary for redshift of interest
    my_power_spectrum_dict = compute_power_spectra(
        power_spectrum_engine='class_engine',
        power_spectrum_settings=power_spectrum_settings,
        redshift=0.0,                       # Redshift of your observation
        minimal_wavenumber=minimal_wavenumber,
        maximal_wavenumber=maximal_wavenumber,
        number_points=number_points,
        logspace=True,                      # True for logarithmic k-sampling
        power_spectrum_model='linearbel'    # 'linearbel' is the linear model used in the paper
    )
    
    k, P_mm, P_mt, P_tt, fiducial_dict = my_power_spectrum_dict
    power_spectrum_dict = {'vv': [[np.array(k), np.array(P_mm)]]} 
    
    coordinates_velocity = np.array([data['RA'], data['DEC'], rcomh]) # NOTE: Input en radianes

    covariance_fit = covariance.CovMatrix.init_from_flip(
        "carreres23",
        "velocity", 
        power_spectrum_dict,
        coordinates_velocity=coordinates_velocity,
        number_worker=1
    )

    covariance_fit.compute_matrix_covariance()
    Cvv = covariance_fit.covariance_dict["vv"]
    cov_flip = Cvv[0,:,:]/100/100

    Cvv_mm = np.zeros_like(data['cov'])
    nonlin = (5/np.log(10)/c)**2 * ( sigv**2 - 240**2 )
    ludish = rcomh * (1+data['zHEL'])
    for i in range(nmod):
        zi = data['zCMB'][i]
        for j in range(nmod):
            zj = data['zCMB'][j]
            Cvv_mm[i,j] = cov_flip[i,j] * funfactor(zi,Om,OL, ludish[i]) * funfactor(zj,Om,OL, ludish[j])
            Cvv_mm[i,j] *= G_der_tau(h,Om,OL,gamma,zi)*G_der_tau(h,Om,OL,gamma,zj)
            if i == j:
                Cvv_mm[i,j] = Cvv_mm[i,j] + nonlin /(zi**2)
            # if i==8 and j==9:
            #     print('redshifts:', zi, zj)
            #     print('integral:', cov_flip[i,j])
            #     print('funfactor(z8):', funfactor(zi,Om,OL, ludish[i]))
            #     print('funfactor(z9):', funfactor(zj,Om,OL, ludish[j]))
            #     print('G_der_tau(z8):', G_der_tau(h,Om,OL,gamma,zi))
            #     print('G_der_tau(z9):', G_der_tau(h,Om,OL,gamma,zj))
    return Cvv_mm

def Hub_h(Om, OL,z):
    """
    units of h/Mpc
    """
    Ok = 1 - Om - OL
    return 100*np.sqrt( Om*(1+z)**3 + OL + Ok*(1+z)*(1+z) )/c

def funfactor(z,Om,OL,ludish):
    H = Hub_h(Om, OL,z)
    fact = (1-(1+z)**2/H/ludish)
    fact *= (5/np.log(10))
    return fact

def f_woh(Om, OL,gamma,z):
    Omz = Om*(1+z)**3 *(100/c/Hub_h(Om, OL,z))**2
    return ( Omz )**(gamma)

def f(h,Om, OL,gamma,z):
    Omz = Om*(1+z)**3 *(h*100/c/Hub(h,Om, OL,z))**2
    return ( Omz )**(gamma)

def f_a(Om, OL, gamma, a):
    z = 1/a - 1
    return f_woh(Om, OL,gamma,z)

def growth_function_fromf(Om, OL, gamma, z):
    """
    Computes D(a), normalized so that D(1)=1.
    """
    a = 1/(1+z)
    integral, _ = quad(lambda ap: f_a(Om, OL, gamma, ap)/ap, 1.0, a)
    return np.exp(integral)

def G_der_tau(h,Om,OL,gamma,z):
    Gfactor = - f_woh(Om,OL,gamma,z)*growth_function_fromf(Om,OL,gamma,z)/(1+z)
    return Gfactor*Hub_h(Om,OL,z)*h

def cov_davis_DES(theta, data, rcomh, nmod):
    rdirs = data['rdir']
    zvecc = data['zCMB']
    Nsns = len(zvecc)
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    Oc = Om - Ob
    OL = 1-Om-Ok
    ####################
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=Oc*h*h, omk=Ok, gamma0=gamma, gamma1=0)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    results = camb.get_results(pars)
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 1024)
    pk = pk*(sig8/sigma8)**2
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    twopi2 = 2*np.pi**2
    nonlinpart = (sigv/c)**2
    nonlinpart = constant*constant*nonlinpart

    rs = rcomh
    lumdish = rcomh*(1+data['zHEL'])

    D_ofgamma = np.array([growth_function_fromf(Om, OL, gamma, reds) for reds in zvecc])
    Gfactor = - f_woh(Om,OL,gamma,zvecc)*D_ofgamma/(1+zvecc)

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub_h(Om,OL,zi)/lumdish[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub_h(Om,OL,zj)/lumdish[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub_h(Om,OL,zi)*h
            G_der_tau_j = Gfactor[j]*Hub_h(Om,OL,zj)*h

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
                if i==j: nonlin = nonlinpart/zi/zi
                else: nonlin = 0
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0            

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest

###### OLD functions #######
def cov_davis(theta, data, rcomh, nmod):
    rdirs = data['rdirs']
    zvecc = data['zCMB']
    Nsns = len(zvecc)
    Ok, Om, Ob, sig8, H0, Mag, gamma, sigv = theta
    h = H0/100
    Oc = Om - Ob
    OL = 1-Om-Ok
    ####################
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=Oc*h*h, omk=Ok, gamma0=gamma, gamma1=0)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    results = camb.get_results(pars)

    # Extract the growth factor G(z) from CAMB and calculate G'
    redshifts = np.linspace(0,3,100)
    growth_factor = results.get_redshift_evolution(1, redshifts, ['delta_tot'])[:, 0]
    growth_factor /= growth_factor[0]
    growth_function_interp = interp1d(redshifts, growth_factor, kind='cubic', fill_value="extrapolate")
    #print(f"growth_function: {growth_function_interp(zvecc)}")
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 1024)
    pk = pk*(sig8/sigma8)**2
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    twopi2 = 2*np.pi**2
    nonlinpart = (sigv/c)**2 - (240/c)**2
    nonlinpart = constant*constant*nonlinpart

    rs = rcomh
    lumdish = rcomh*(1+data['zHEL'])

    Gfactor = - f_woh(Om,OL,gamma,zvecc)*growth_function_interp(zvecc)/(1+zvecc)

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub_h(Om,OL,zi)/lumdish[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub_h(Om,OL,zj)/lumdish[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub_h(Om,OL,zi)*h
            G_der_tau_j = Gfactor[j]*Hub_h(Om,OL,zj)*h

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
                if i==j: nonlin = nonlinpart/zi/zi
                else: nonlin = 0
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0            

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
            # if i==8 and j==9:
            #     print('redshifts:', zi, zj)
            #     print('integral:', e_corrij)
            #     print('funfactor(z8):', ci)
            #     print('funfactor(z9):', cj)
            #     print('G_der_tau(z8):', G_der_tau_i)
            #     print('G_der_tau(z9):', G_der_tau_j)
            #     print('linear:',ci*cj*e_corrij*G_der_tau_i*G_der_tau_j)
            #     print('nonlinear:', nonlin)
    return ctest

fs8_data = {'z':[0.295,0.510,0.706,0.930,1.317,1.491],
        'fsig8':[0.378,0.516,0.484,0.422,0.375,0.435], 
        'fsig8_err':[0.094,0.061,0.055,0.048,0.043,0.045],
        'tracer':['BGS','LRG1','LRG2','LRG3','ELG2','QSO']}

def from_cov_flat_to_full(cov_flat):
    size = len(cov_flat)
    n = int((np.sqrt(8 * size + 1) - 1) / 2)
    if n * (n + 1) // 2 != size:
        raise ValueError("The size of the flat array does not correspond to a square matrix.")
    cov_full = np.zeros((n, n))
    index = 0
    for i in range(n):
        for j in range(i, n):
            cov_full[i, j] = cov_flat[index]
            if i != j:
                cov_full[j, i] = cov_flat[index]
            index += 1
    return cov_full

def compute_fsigma8(theta_fs8, redshifts=fs8_data['z']):
    Om, Ok, sig8, gamma = theta_fs8

    z_all = np.concatenate([[0.0], redshifts])
    
    # --- Compute growth factor D(z) for f ---
    # --- 1. Create a z grid ---
    z_dense = np.linspace(0, max(z_all), 500)
    #z_dense = np.linspace(0, 1.5, 5000)

    # --- 2. Omega_m(z) ---
    Ez2_dense = Om * (1 + z_dense)**3 + Ok * (1 + z_dense)**2 + (1 - Om - Ok)
    Omega_m_dense = Om * (1 + z_dense)**3 / Ez2_dense

    # --- 3. f(z) ---
    f_dense = Omega_m_dense**gamma

    # --- 4. Manual cumulative integral ---
    integrand = f_dense / (1 + z_dense)
    dz = np.diff(z_dense)
    I = np.zeros_like(z_dense)
    I[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * dz)

    # --- 5. Growth factor ---
    D_dense = np.exp(-I)

    # --- 6. sigma8 ---
    sigma8_dense = sig8 * D_dense

    # --- 7. fsigma8 ---
    fsigma8_dense = f_dense * sigma8_dense

    # --- 8. Interpolate ---
    interp_fsigma8 = interp1d(z_dense, fsigma8_dense, kind='cubic')
    fs8 = interp_fsigma8(redshifts)
    return fs8

def chi2_fs8(theta_fs8):
    fs8_theory = compute_fsigma8(theta_fs8)
    chi2 = np.sum(((fs8_data['fsig8'] - fs8_theory) / fs8_data['fsig8_err'])**2)
    return chi2

def DESY5_data_old():
    data_dir = '/share/storage3/bets/camilo_storage3/DES'
    file_name = 'DES-SN5YR_HD+MetaData.csv'
    file_path = os.path.join(data_dir, file_name)
    data = pd.read_csv(file_path)
    mB_DES = data['mB_corr'].to_numpy()
    zCMB_DES = data['zCMB'].to_numpy()
    zHEL_DES = data['zHEL'].to_numpy()
    MUERR_DES = data['MUERR_FINAL'].to_numpy()

    RA_DES = data['HOST_RA'].to_numpy()
    DEC_DES = data['HOST_DEC'].to_numpy()

    diagonal_matrix = np.diag(MUERR_DES)

    cov_name = 'STAT+SYS.txt.gz'
    cov_path = os.path.join(data_dir, cov_name)
    covvec = pd.read_csv(cov_path)
    mat_size = int(np.sqrt(len(covvec)))
    cov_mat = np.reshape(covvec.to_numpy(), (mat_size, mat_size))
    cov_mat_DES = cov_mat + diagonal_matrix**2

    # Abre el archivo
    with fits.open(os.path.join(data_dir, "DES-SN5YR_LOWZ_HEAD.FITS.gz")) as hdul:
        #hdul.info()  # Revisa las extensiones disponibles
        table_data = hdul[1].data  # Generalmente, la tabla estÃ¡ en la extensiÃ³n 1
    df_lowz = pd.DataFrame(table_data)

    with fits.open(os.path.join(data_dir, "DES-SN5YR_Foundation_HEAD.FITS.gz")) as hdul:
        table_data = hdul[1].data  
    df_found = pd.DataFrame(table_data)

    z_found = df_found['REDSHIFT_FINAL'].to_numpy()
    RA_found = df_found['RA'].to_numpy()
    DEC_found = df_found['DEC'].to_numpy()
    vpec_found = df_found['VPEC'].to_numpy()

    z_lowz = df_lowz['REDSHIFT_FINAL'].to_numpy()
    RA_lowz = df_lowz['RA'].to_numpy()
    DEC_lowz = df_lowz['DEC'].to_numpy()
    VPEC_lowz = df_lowz['VPEC'].to_numpy()


    RA_test = np.zeros(len(zCMB_DES)) ; DEC_test = np.zeros(len(zCMB_DES))
    vtest1 = np.zeros(len(zCMB_DES))  ; ztest1 = np.zeros(len(zCMB_DES))

    prec_z = 1e-5 ; prec_vpec = 1
    for i in range(len(zCMB_DES)):
        for j in range(len(z_found)):
            if (np.abs(zCMB_DES[i] - z_found[j])<prec_z and np.abs(data['VPEC'][i]-vpec_found[j])<prec_vpec):
                ztest1[i] = zCMB_DES[i]
                RA_test[i] = RA_found[j]
                DEC_test[i] = DEC_found[j]

        for j in range(len(z_lowz)):
            if (np.abs(zCMB_DES[i] - z_lowz[j])<prec_z and np.abs(data['VPEC'][i]-VPEC_lowz[j])<prec_vpec):
                ztest1[i] = zCMB_DES[i]
                RA_test[i] = RA_lowz[j]
                DEC_test[i] = DEC_lowz[j]

    RA_rec = RA_DES             ;  DEC_rec = DEC_DES
    RA_rec[RA_rec == -999] = 0  ;  DEC_rec[DEC_rec == -999] = 0
    RA_rec += RA_test           ;  DEC_rec += DEC_test
    # Get sorting indices
    sorted_indices = np.argsort(zCMB_DES)

    # Apply sorting to redshifts, magnitudes, and covariance matrix
    sorted_zCMB_vec = zCMB_DES[sorted_indices]
    sorted_mB_vec = mB_DES[sorted_indices]
    sorted_zHEL_vec = zHEL_DES[sorted_indices]
    sorted_RA_vec = RA_rec[sorted_indices]
    sorted_DEC_vec = DEC_rec[sorted_indices]
    sorted_cov_matrix = cov_mat_DES[np.ix_(sorted_indices, sorted_indices)]

    RA_rad = sorted_RA_vec*np.pi/180
    DEC_rad = sorted_DEC_vec*np.pi/180
    rdirs = []
    for i in range(len(sorted_RA_vec)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.sin(RAi)*np.cos(DECi),np.sin(RAi)*np.sin(DECi),np.cos(RAi)])
        rdirs.append(diri)

    return sorted_mB_vec, sorted_zCMB_vec, sorted_zHEL_vec, rdirs, sorted_cov_matrix

def Pantheon_data_old():
    dtype = {
    'names': ('CID', 'IDSURVEY', 'zHD', 'zHDERR', 'zCMB', 'zCMBERR', 'zHEL',
              'zHELERR', 'm_b_corr', 'm_b_corr_err_DIAG', 'MU_SH0ES',
              'MU_SH0ES_ERR_DIAG', 'CEPH_DIST', 'IS_CALIBRATOR',
              'USED_IN_SH0ES_HF', 'c', 'cERR', 'x1', 'x1ERR', 'mB', 'mBERR',
              'x0', 'x0ERR', 'COV_x1_c', 'COV_x1_x0', 'COV_c_x0', 'RA', 'DEC',
              'HOST_RA', 'HOST_DEC', 'HOST_ANGSEP', 'VPEC', 'VPECERR', 'MWEBV',
              'HOST_LOGMASS', 'HOST_LOGMASS_ERR', 'PKMJD', 'PKMJDERR', 'NDOF',
              'FITCHI2', 'FITPROB', 'm_b_corr_err_RAW', 'm_b_corr_err_VPEC',
              'biasCor_m_b', 'biasCorErr_m_b', 'biasCor_m_b_COVSCALE',
              'biasCor_m_b_COVADD'),
    'formats': ['U10'] + ['f8']*46  # 'U10' for the first 'string' column, 'f8' for the numeric columns
    }

    file_path = "/share/storage3/bets/camilo_storage3/Pantheon/Pantheon+SH0ES.dat"
    data = np.genfromtxt(file_path, skip_header=1, dtype=dtype)

    file_path = "/share/storage3/bets/camilo_storage3/Pantheon/Pantheon+SH0ES_STAT+SYS.cov"
    cov_vec = np.loadtxt(file_path, delimiter=' ') 
    matrix_size = int(np.sqrt(len(cov_vec[1:])))
    cov_matrix = np.reshape(cov_vec[1:], (matrix_size, matrix_size))

    zvec = data['zCMB'].T
    zHEL = data['zHEL'].T
    mvec = data['m_b_corr'].T
    RA = data['RA'].T
    DEC = data['DEC'].T

    indxs = np.where(zvec>=0.01)
    zvec_CMB = zvec[indxs]
    mvecc = mvec[indxs]
    zvec_HEL = zHEL[indxs]

    RA_vecc = RA[indxs]
    DEC_vecc = DEC[indxs]

    cov_matrix_fil = cov_matrix[indxs[0],:]
    cov_matrix_fil = cov_matrix_fil[:,indxs[0]]  # Eliminar columnas
    cov_pan_fil = cov_matrix_fil

    RA_rad = RA_vecc*np.pi/180
    DEC_rad = DEC_vecc*np.pi/180
    rdirs = []
    for i in range(len(zvec_CMB)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.sin(RAi)*np.cos(DECi),np.sin(RAi)*np.sin(DECi),np.cos(RAi)])
        rdirs.append(diri)
    return mvecc, zvec_CMB, zvec_HEL, rdirs, cov_pan_fil

def Hub(h0,Om, OL,z):
    Ok = 1 - Om - OL
    return h0*100*np.sqrt( Om*(1+z)**3 + OL + Ok*(1+z)*(1+z) )/c

def K_par(x):
    return np.sin(x)/x - 2 * (np.sin(x)/x/x - np.cos(x)/x) /x
def K_per(x):
    return (np.sin(x)/x/x - np.cos(x)/x)/x

def f(h0,Om, OL,gamma,z):
    Omz = Om*(1+z)**3 *(h0*100/c/Hub(h0,Om, OL,z))**2
    return ( Omz )**(gamma)

# Define the function to calculate the growth factor and its derivative
# def get_growth_function_derivative(results, z_values):
#     # Extract the growth factor G(z) from CAMB
#     growth_factor = results.get_redshift_evolution(1, z_values, ['delta_tot'])[:, 0]
#     # Normalize the growth factor (G(z=0) = 1)
#     growth_factor /= growth_factor[0]
#     G_interp = InterpolatedUnivariateSpline(z_values, growth_factor, k=3)
#     return G_interp#, G_der_tau

def cov_PV_mod_8_old(theta,zvecc, rdirs, lumdis,nmod):
    Nsns = len(lumdis)
    Ok, Om, Ob, sig8, h0, Mag, gamma, sigv = theta
    Oc = Om - Ob
    OL = 1-Om-Ok
    #################### 
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h0, ombh2=Ob*h0*h0, omch2=Oc*h0*h0, omk=Ok)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    results = camb.get_results(pars)

    # Extract the growth factor G(z) from CAMB and calculate G'
    redshifts = np.linspace(0,3,100)
    growth_factor = results.get_redshift_evolution(1, redshifts, ['delta_tot'])[:, 0]
    growth_factor /= growth_factor[0]
    growth_function_interp = interp1d(redshifts, growth_factor, kind='cubic', fill_value="extrapolate")
    #print(f"growth_function: {growth_function_interp(zvecc)}")
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]
    As= 2e-9*(sig8/sigma8)**2

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 200)
    pk = pk*As/2e-9
    #print(f"Pk (shape={np.shape(pk)}) = {pk}")
    #print(f"trapezoid(pk, kh) = {trapezoid(pk, kh)}")
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    ludis = lumdis/h0/100*c
    twopi2 = 2*np.pi**2
    nonlinpart = (sigv/c)**2 - (240/c)**2
    nonlinpart = constant*constant*nonlinpart
    rs = results.comoving_radial_distance(zvecc)
    #print(f"rs = {rs}")
    Gfactor = - f(h0,Om,OL,gamma,zvecc)*growth_function_interp(zvecc)/(1+zvecc)
    #print(f"Gfactor = {Gfactor}")

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*h0*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*h0*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub(h0,Om,OL,zi)/ludis[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub(h0,Om,OL,zj)/ludis[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub(h0,Om,OL,zi)
            G_der_tau_j = Gfactor[j]*Hub(h0,Om,OL,zj)

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
                nonlin = nonlinpart/zi/zi
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r/h0) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r/h0) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0            

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest

def save_to_h5(filename, sampler, recent_steps):
    with h5py.File(filename, "a") as f:
        # Get the recent steps
        chain = sampler.chain[:, :, -recent_steps:, :]  # (ntemps, nwalkers, steps, ndim)
        loglikelihood = sampler.loglikelihood[:, :, -recent_steps:]  # (ntemps, nwalkers, steps)
        logprobability = sampler.logprobability[:, :, -recent_steps:]  # (ntemps, nwalkers, steps)

        ntemps, nwalkers, nsteps, ndim = chain.shape

        # Save or append data to the HDF5 file
        if "chain" in f:
            # Resize existing datasets
            f["chain"].resize((f["chain"].shape[2] + nsteps), axis=2)
            f["chain"][:, :, -nsteps:, :] = chain

            f["loglikelihood"].resize((f["loglikelihood"].shape[2] + nsteps), axis=2)
            f["loglikelihood"][:, :, -nsteps:] = loglikelihood

            f["logprobability"].resize((f["logprobability"].shape[2] + nsteps), axis=2)
            f["logprobability"][:, :, -nsteps:] = logprobability
        else:
            # Create datasets for the first time
            maxshape = (ntemps, nwalkers, None, ndim)
            f.create_dataset("chain", data=chain, maxshape=maxshape, chunks=True)

            maxshape_ln = (ntemps , nwalkers, None)
            f.create_dataset("loglikelihood", data=loglikelihood, maxshape=maxshape_ln, chunks=True)
            f.create_dataset("logprobability", data=logprobability, maxshape=maxshape_ln, chunks=True)

def save_to_h5_ptemcee(filename, sampler, recent_steps, free_params=None, fixed_params=None):
    with h5py.File(filename, "a") as f:
        # Get the recent steps of the cold chain
        chain = sampler.chain[0, :, -recent_steps:, :]  # (ntemps, nwalkers, nsteps, ndim)
        logp  = sampler.loglikelihood[0, :, -recent_steps:]
        nwalkers, nsteps, ndim = chain.shape
        # Transpose to (nsteps, nwalkers, ndim)
        chain = np.transpose(chain, (1, 0, 2))
        logp = logp.T
        
        # ---- Extract final positions at ALL temperatures ----
        last_positions = sampler.chain[:, :, -1, :] # (ntemps, nwalkers, ndim)

        # ---- parameter names, stored once as file attributes ----
        if free_params is not None:
            names = [str(n) for n in free_params]
            if "free_params" in f.attrs:
                old = [s.decode() if isinstance(s, bytes) 
                    else str(s) for s in f.attrs["free_params"]
                    ]
                if old != names:
                    raise ValueError(f"{filename} already holds a chain with parameters {old}, "
                                     f"but you are saving {names}. Use a new filename.")
            else:
                f.attrs["free_params"] = np.array(names, dtype="S")
                f.attrs["fixed_params"] = json.dumps(fixed_params or {})

        # Save or append data to the HDF5 file
        if "chain" in f:
            if f["chain"].shape[1:] != (nwalkers, ndim):
                raise ValueError("Chain dimensions do not match!")
            n_old_steps = f["chain"].shape[0]
            f["chain"].resize((n_old_steps + nsteps), axis=0)
            f["chain"][-nsteps:, :, :] = chain
            f["log_prob"].resize(f["log_prob"].shape[0] + nsteps, axis=0)
            f["log_prob"][-nsteps:, :] = logp
        else:
            # Create datasets for the first time
            f.create_dataset("chain", data=chain, maxshape=(None, nwalkers, ndim), chunks=True)
            f.create_dataset("log_prob", data=logp, maxshape=(None, nwalkers), chunks=True)
        # ---- Save / overwrite last positions ----
        if "last_state" in f:
            del f["last_state"]
            f.create_dataset("last_state", data=last_positions)
        else: f.create_dataset("last_state", data=last_positions)
        
def save_to_h5_emcee(filename, sampler, recent_steps, free_params=None, fixed_params=None):
    with h5py.File(filename, "a") as f:
        # Get the recent steps
        chain = sampler.get_chain()[-recent_steps:, :, :]  # (nsteps, nwalkers, ndim)
        logp  = sampler.get_log_prob()[-recent_steps:, :]
        nsteps, nwalkers, ndim = chain.shape

        # ---- parameter names, stored once as file attributes ----
        if free_params is not None:
            names = [str(n) for n in free_params]
            if "free_params" in f.attrs:
                old = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["free_params"]]
                if old != names:
                    raise ValueError(f"{filename} already holds a chain with parameters {old}, "
                                     f"but you are saving {names}. Use a new filename.")
            else:
                f.attrs["free_params"] = np.array(names, dtype="S")
                f.attrs["fixed_params"] = json.dumps(fixed_params or {})

        # Save or append data to the HDF5 file
        if "chain" in f:
            f["chain"].resize((f["chain"].shape[0] + nsteps), axis=0)
            f["chain"][-nsteps:, :, :] = chain
            f["log_prob"].resize(f["log_prob"].shape[0] + nsteps, axis=0)
            f["log_prob"][-nsteps:, :] = logp
        else:
            # Create datasets for the first time
            f.create_dataset("chain", data=chain, maxshape=(None, nwalkers, ndim), chunks=True)
            f.create_dataset("log_prob", data=logp, maxshape=(None, nwalkers), chunks=True)

def sig_vz(z,sigv0,sigv1):
    if z < 0.05:
        return sigv0
    else:
        return sigv1

def cov_PV_mod_sigvz_old(theta,zvecc, rdirs, lumdis,nmod):
    Nsns = len(lumdis)
    Ok, Om, Ob, sig8, h0, Mag, gamma, sigv0, sigv1 = theta
    Oc = Om - Ob
    OL = 1-Om-Ok
    #################### 
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h0, ombh2=Ob*h0*h0, omch2=Oc*h0*h0, omk=Ok)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    results = camb.get_results(pars)

    # Extract the growth factor G(z) from CAMB and calculate G'
    redshifts = np.linspace(0,3,100)
    growth_factor = results.get_redshift_evolution(1, redshifts, ['delta_tot'])[:, 0]
    growth_factor /= growth_factor[0]
    growth_function_interp = interp1d(redshifts, growth_factor, kind='cubic', fill_value="extrapolate")
    #print(f"growth_function: {growth_function_interp(zvecc)}")
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]
    As= 2e-9*(sig8/sigma8)**2

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 200)
    pk = pk*As/2e-9
    #print(f"Pk (shape={np.shape(pk)}) = {pk}")
    #print(f"trapezoid(pk, kh) = {trapezoid(pk, kh)}")
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    ludis = lumdis/h0/100*c
    twopi2 = 2*np.pi**2
    
    rs = results.comoving_radial_distance(zvecc)
    #print(f"rs = {rs}")
    Gfactor = - f(h0,Om,OL,gamma,zvecc)*growth_function_interp(zvecc)/(1+zvecc)
    #print(f"Gfactor = {Gfactor}")

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*h0*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*h0*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub(h0,Om,OL,zi)/ludis[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub(h0,Om,OL,zj)/ludis[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub(h0,Om,OL,zi)
            G_der_tau_j = Gfactor[j]*Hub(h0,Om,OL,zj)

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)

                sigv = sig_vz(zi, sigv0, sigv1)
                nonlin = ((sigv/c)**2 - (240/c)**2)*(constant/zi)**2
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r/h0) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r/h0) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest

def Dovekie_data_old():
    # Load data
    metadata = pd.read_csv('/share/storage3/bets/camilo_storage3/DES/dovekie/DES-Dovekie_Metadata.csv',
                            sep=r'\s+')
    cov_data = np.load('/share/storage3/bets/camilo_storage3/DES/dovekie/STAT+SYS.npz')
    
    data_HD = Table.read("/share/storage3/bets/camilo_storage3/DES/dovekie/DES-Dovekie_HD.csv", format="ascii", comment="#")

    with fits.open("/share/storage3/bets/camilo_storage3/DES/DES-SN5YR_LOWZ_HEAD.FITS.gz") as hdul:
        table_data = hdul[1].data
    df_lowz = pd.DataFrame(table_data)

    with fits.open("/share/storage3/bets/camilo_storage3/DES/DES-SN5YR_Foundation_HEAD.FITS.gz") as hdul:
        table_data = hdul[1].data
    df_found = pd.DataFrame(table_data)
    ### PVS ###
    cov_PV_dove = np.load('/share/storage3/bets/camilo_storage3/DES/dovekie/VPEC.npz')
    cov_PV_dove = from_cov_flat_to_full(cov_PV_dove['cov'])
    cov_PV_dove = np.linalg.inv(cov_PV_dove)
    ###########
    # Extract the needed data
    # getting mb_corr
    alpha = 0.169 - 0.0004; beta = 3.14 + 0.0040 ; gamma = 0.033 + 0.000 ; M = -29.96210
    mb_corr = - 2.5*np.log10(metadata['x0']) + alpha*metadata['x1'] - beta*metadata['c'] - metadata['biasCor_mu'] - M
    delta = metadata['MU'] - mb_corr
    delta = [res + gamma/2 if res < 0 else res - gamma/2 for res in delta]
    mb_corr = metadata['MU'] - delta -19.32325

    zCMB_dove = metadata['zCMB'].to_numpy()
    zHEL_dove = metadata['zHEL'].to_numpy()
    RA_dove = metadata['HOST_RA'].to_numpy()
    DEC_dove = metadata['HOST_DEC'].to_numpy()
    metadata_ids = metadata['CID'].to_numpy()
    MU_dove = metadata['MU'].to_numpy()

    cov_dove_inv = from_cov_flat_to_full(cov_data['cov'])
    cov_dove = np.linalg.inv(cov_dove_inv)
    # ordenar la matriz de covariancia segun el orden de metadata
    idx = [np.where(data_HD['CID'] == id_val)[0][0] for id_val in metadata_ids]
    zHD = data_HD['zHD'][idx]
    cov_dove = cov_dove[np.ix_(idx, idx)]
    cov_PV_dove = cov_PV_dove[np.ix_(idx, idx)]
    #z_lowz = df_lowz['REDSHIFT_FINAL'].to_numpy()
    lowz_ids = df_lowz['SNID'].to_numpy()
    lowz_ids = np.array([s.strip() for s in lowz_ids])
    RA_lowz = df_lowz['RA'].to_numpy()
    DEC_lowz = df_lowz['DEC'].to_numpy()

    #z_found = df_found['REDSHIFT_FINAL'].to_numpy()
    found_ids = df_found['SNID'].to_numpy()
    found_ids = np.array([s.strip() for s in found_ids])
    RA_found = df_found['RA'].to_numpy()
    DEC_found = df_found['DEC'].to_numpy()

    # extraer RA y DEC de las SNe comunes y unificar con los otros datos
    # Crear diccionarios combinados
    coords_dict = {}
    for ids, ras, decs in [(lowz_ids, RA_lowz, DEC_lowz), (found_ids, RA_found, DEC_found)]:
        for sid, ra, dec in zip(ids, ras, decs):
            coords_dict[sid] = (ra, dec)

    # Crear arrays corregidos (copias)
    RA_dove_corrected = RA_dove.copy()
    DEC_dove_corrected = DEC_dove.copy()

    for i, cid in enumerate(coords_dict.keys()):
        if cid in metadata_ids:
            indx = np.where(metadata_ids == cid)[0][0]
            #print(indx)
            #print(cid, RA_dove_corrected[indx], DEC_dove_corrected[indx])
            RA_dove_corrected[indx], DEC_dove_corrected[indx] = coords_dict[cid]
            #print(cid, RA_dove_corrected[indx], DEC_dove_corrected[indx])
            
    indxs = np.argsort(zCMB_dove)
    RA_rad = RA_dove_corrected[indxs]*np.pi/180
    DEC_rad = DEC_dove_corrected[indxs]*np.pi/180
    rdirs = []
    for i in range(len(RA_rad)):
        RAi = RA_rad[i] ; DECi = DEC_rad[i]
        diri = np.array([np.sin(RAi)*np.cos(DECi),np.sin(RAi)*np.sin(DECi),np.cos(RAi)])
        rdirs.append(diri)

    dictfinal = {'mB': mb_corr[indxs],
                'zCMB': zCMB_dove[indxs],
                'zHEL': zHEL_dove[indxs],
                'RA': RA_dove_corrected[indxs],
                'DEC': DEC_dove_corrected[indxs],
                'cov': cov_dove[np.ix_(indxs, indxs)],
                'rdir': rdirs,
                'ID': metadata_ids[indxs],
                'MU': MU_dove[indxs],
                'covPV': cov_PV_dove[np.ix_(indxs, indxs)],
                'zHD': zHD[indxs]}
    return dictfinal

def cov_PV_mod_8_DES_old(theta,zvecc, rdirs, lumdis,nmod):
    Nsns = len(lumdis)
    Ok, Om, Ob, sig8, h0, Mag, gamma, sigv = theta
    Oc = Om - Ob
    OL = 1-Om-Ok
    #################### 
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h0, ombh2=Ob*h0*h0, omch2=Oc*h0*h0, omk=Ok)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.set_matter_power(redshifts=[0], kmax=10.0)
    results = camb.get_results(pars)

    # Extract the growth factor G(z) from CAMB and calculate G'
    redshifts = np.linspace(0,3,100)
    growth_factor = results.get_redshift_evolution(1, redshifts, ['delta_tot'])[:, 0]
    growth_factor /= growth_factor[0]
    growth_function_interp = interp1d(redshifts, growth_factor, kind='cubic', fill_value="extrapolate")
    #print(f"growth_function: {growth_function_interp(zvecc)}")
    ####################

    ############
    # Get sigma_8 and calculate the right pk later
    sigma8 = results.get_sigma8()[0]
    As= 2e-9*(sig8/sigma8)**2

    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10, npoints = 200)
    pk = pk*As/2e-9
    #print(f"Pk (shape={np.shape(pk)}) = {pk}")
    #print(f"trapezoid(pk, kh) = {trapezoid(pk, kh)}")
    ############

    ### implementacao da matriz
    ctest = np.zeros((Nsns,Nsns), dtype=np.float64)
    constant = 5/np.log(10)
    ludis = lumdis/h0/100*c
    twopi2 = 2*np.pi**2
    nonlinpart = (sigv/c)**2
    nonlinpart = constant*constant*nonlinpart
    rs = results.comoving_radial_distance(zvecc)
    #print(f"rs = {rs}")
    Gfactor = - f(h0,Om,OL,gamma,zvecc)*growth_function_interp(zvecc)/(1+zvecc)
    #print(f"Gfactor = {Gfactor}")

        ############## Here goes the factor that considers curvature
    if Ok>0 : # k = -1  OPEN universe
        R0 = c/(100*h0*np.sqrt(Ok))
        ckvec = np.cosh(rs/R0)
    elif Ok<0 : # k = +1 CLOSED universe
        R0 = c/(100*h0*np.sqrt(-Ok))
        ckvec = np.cos(rs/R0)
    else : ckvec = np.ones(Nsns) # flat universe
        ##############

    for i in range(nmod):
        zi = zvecc[i]# ; RAi = RA_fil_rad[i] ; DECi = DEC_fil_rad[i]
        ri = rs[i] ; ri_dir = rdirs[i]

        for j in range(i, nmod):
            zj = zvecc[j]# ; RAj = RA_fil_rad[j] ; DECj = DEC_fil_rad[j]
            rj = rs[j] ; rj_dir = rdirs[j]

            rij = ri*ri_dir-rj*rj_dir
            r = np.sqrt(rij@rij) # in Mpc too

            ci = constant*(1-(1+zi)**2 /Hub(h0,Om,OL,zi)/ludis[i]*ckvec[i])
            cj = constant*(1-(1+zj)**2 /Hub(h0,Om,OL,zj)/ludis[j]*ckvec[j])

            G_der_tau_i = Gfactor[i]*Hub(h0,Om,OL,zi)
            G_der_tau_j = Gfactor[j]*Hub(h0,Om,OL,zj)

            #################
            if r == 0:
                integrand = pk[0, :] /3 / twopi2
                e_corrij = trapezoid(integrand, kh)
                nonlin = nonlinpart/zi/zi
            else:
                cosi = ri_dir@rij/r ; sini = np.sqrt(1-cosi**2)
                cosj = rj_dir@rij/r ; sinj = np.sqrt(1-cosj**2)

                integrand_par = pk[0, :] * K_par(kh*r/h0) / twopi2
                integrand_per = pk[0, :] * K_per(kh*r/h0) / twopi2
                epar = trapezoid(integrand_par, kh)
                eper = trapezoid(integrand_per, kh)
                e_corrij = sini*sinj*eper + cosi*cosj*epar
                nonlin = 0            

            ctest[i][j] = ci*cj*e_corrij*G_der_tau_i*G_der_tau_j + nonlin
            if i != j:
                ctest[j][i] = ctest[i][j]
    return ctest
