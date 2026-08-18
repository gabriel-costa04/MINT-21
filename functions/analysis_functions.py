# #para usar importe:
# import sys
# sys.path.insert(1, '/home/gabsilva/Desktop/GLASS/functions')
# import analysis_funtions as af

# #adicione as variaveis:
# lmax=1000
# nu_min = 980.0     # Frequência mínima (maior redshift)
# nu_max = 1260.0    # Frequência máxima (menor redshift)
# n_bins = 30        # Número de canais de frequência
# freq_bounds = np.linspace(nu_max, nu_min, n_bins + 1)
# nside = 256
# indice_canal = 0
# n_modes=3

import sys

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import h5py
import pymaster as nmt
from sklearn.decomposition import FastICA

path = "/home/gabsilva/Desktop/GLASS/data/" 
np.random.seed(42)

######################################################
############      Carregando Dados        ############
######################################################

# --- Função física para calcular o T_bar real (em mK) ---
def calcular_t_bar(z, cosmo_results):
    # 1. Evolução fenomenológica de Omega_HI(z) padrão na literatura
    omega_hi = 4.0e-4 * (1.0 + z)**0.6

    # 2. Obter os parâmetros H0 e H(z) direto do background do CAMB
    # cosmo_results.hubble_parameter(z) retorna H(z) em km/s/Mpc
    H0 = cosmo_results.Params.H0
    Hz = cosmo_results.hubble_parameter(z)
    h = H0 / 100.0

    # 3. Equação clássica de Temperatura de Brilho de 21cm
    T_bar = 189.0 * omega_hi * h * ((1.0 + z)**2 * H0) / Hz
    return T_bar

def calcular_bias_hi(z):
    # 1. Calcular o bias do HI para este redshift b_HI(z) = 0.6 + 0.3*(1+z)
    return 0.6 + 0.3 * (1 + z)

def carregar_healpix_hdf5(caminho_arquivo):
    """
    Carrega o cubo de dados inteiro e os metadados de um arquivo HDF5.
    """
    with h5py.File(caminho_arquivo, 'r') as f:
        # Acessa o dataset (sem carregar os dados ainda)
        dataset = f['data_cube']
        
        # O [:] força o carregamento de TODOS os dados para a RAM como um array NumPy
        cubo_dados = dataset[:]
        
        # Lê os metadados que guardamos lá atrás
        nside = dataset.attrs['nside']
        
    print(f"HDF5 carregado com sucesso. Shape: {cubo_dados.shape}, Nside: {nside}")
    return cubo_dados

# Exemplo de uso:
# cubo, nside, ordem = carregar_healpix_hdf5('meu_mapa.h5')

def smooth_channels(cube_map, fwhm=np.radians(40.0 / 60.0)):
    map_out = [hp.smoothing(cube_map[channel], fwhm=fwhm) for channel in range(cube_map.shape[0])]
    return np.array(map_out)

def carregar_dados():
    seeds = [7270,  860, 5390, 5191, 5734, 6265,  466, 4426, 5578, 8322, 1685, 769, 6949, 2433, 5311, 5051, 6420, 1184, 4555, 3385] # np.random.randint(0, 10000, size=20, seed=42)
    cube_delta_hi_seed = {}
    for seed in seeds:
        cube_delta_hi_seed[seed] =  smooth_channels(carregar_healpix_hdf5(path + "seeds/" + f"cube_delta_hi_{seed}.h5"))

    cube_fg = smooth_channels(carregar_healpix_hdf5(path + "cube_fg.h5"))
    cube_delta_hi = smooth_channels(carregar_healpix_hdf5(path + "cube_delta_hi.h5"))

    cube_observed = cube_delta_hi + cube_fg

    return cube_observed, cube_delta_hi, cube_fg, cube_delta_hi_seed, seeds


######################################################
##################     Máscaras     ##################
######################################################

def create_galactic_latitude_mask(nside=256, b_cut_deg=30.0):
    """Mantém apenas pixels com latitude galáctica |b| > b_cut_deg."""
    npix = hp.nside2npix(nside)
    # Obtém as coordenadas esféricas (theta, phi) de cada pixel
    theta, phi = hp.pix2ang(nside, np.arange(npix))

    # Converte theta (co-latitude em radianos) para latitude b em graus
    b = 90.0 - np.degrees(theta)

    # Cria a máscara: 1 onde está fora do plano, 0 onde está dentro
    mask = np.ones(npix)
    mask[np.abs(b) < b_cut_deg] = 0.0

    r = hp.Rotator(coord=['G', 'C'])
    final_mask = r.rotate_map_pixel(mask)

    return final_mask


def create_synchrotron_threshold_mask(synchrotron_map, percentile=60):
    """Mascara os pixels mais brilhantes do mapa de síncrotron."""
    # Encontra o valor de corte baseado no percentil (ex: 60% dos pixels são menores que isso)
    threshold = np.percentile(synchrotron_map, percentile)

    # 1.0 para pixels frios, 0.0 para pixels que passa do limite
    mask = np.ones_like(synchrotron_map[-1])
    mask[synchrotron_map[-1] > threshold] = 0.0
    return mask


######################################################
################     Estatística     #################
######################################################

def calculate_cl_namaster(cleaned_map1, cleaned_map2=None, mask=None, lmax=512):
    """
    Calcula o Cl corrigindo o acoplamento de modos via NaMaster.
    Se cleaned_map2 for fornecido, calcula o Cross-Cl.
    Se cleaned_map2=None, calcula o Auto-Cl do cleaned_map1.
    """
    if mask is None:
        mask = np.ones_like(cleaned_map1)  # Máscara completa (sem máscara)

    nside = hp.npix2nside(len(mask))

    # --- 1. Tratamento do Mapa 1 ---
    map_pure1 = np.copy(cleaned_map1)
    media1 = np.mean(map_pure1[mask == 1])
    map_pure1 -= media1
    map_pure1[mask == 0.0] = 0.0
    map_pure1[np.isnan(map_pure1)] = 0.0
    
    # Cria o campo para o Mapa 1
    field1 = nmt.NmtField(mask, [map_pure1], spin=0)

    # --- 2. Tratamento do Mapa 2 (ou Auto-Cl) ---
    if cleaned_map2 is not None:
        # Se houver um segundo mapa, trata os dados dele e cria o field2
        map_pure2 = np.copy(cleaned_map2)
        media2 = np.mean(map_pure2[mask == 1])
        map_pure2 -= media2
        map_pure2[mask == 0.0] = 0.0
        map_pure2[np.isnan(map_pure2)] = 0.0
        
        field2 = nmt.NmtField(mask, [map_pure2], spin=0)
    else:
        # Caso seja Auto-Cl, o field2 é o próprio field1
        field2 = field1

    # 3. Define o esquema de "Binning"
    binning = nmt.NmtBin.from_nside_linear(nside, nlb=3)

    # 4. Cria o Workspace e calcula a matriz de acoplamento (cruzada ou auto)
    workspace = nmt.NmtWorkspace()
    workspace.compute_coupling_matrix(field1, field2, binning)

    # 5. Calcula o Cl acoplado (pseudo-Cl) e desconvolui a máscara
    cl_coupled = nmt.compute_coupled_cell(field1, field2)
    cl_decoupled = workspace.decouple_cell(cl_coupled)

    # Retorna o Cl binned (elemento [0] para TT)
    cl_pure = cl_decoupled[0]
    effective_leff = binning.get_effective_ells()

    return effective_leff.astype(int).tolist(), cl_pure

seeds = np.random.randint(0, 10000, size=20)
def compute_cl_seeds(cube_seed, seeds=seeds, indice_canal=0, mask=None, lmax=1000):

    if mask is None:
        return np.array([hp.anafast(cube_seed[seed][indice_canal], lmax=lmax) for seed in seeds])
    else:
        cls = [calculate_cl_namaster(cube_seed[seed][indice_canal], mask=mask, lmax=lmax)[1] for seed in seeds]
        ells = calculate_cl_namaster(cube_seed[seeds[0]][indice_canal], mask=mask, lmax=lmax)[0]
        return np.tile(ells, (len(seeds), 1)), np.array(cls)


######################################################
############   Separacao de Componentes   ############
######################################################

def pca_clean(observed_cube, n_modes=4, mask=None, fg_cube=False):
    """
    PCA foreground cleaning que ignora pixels mascarados usando NaNs.

    Parameters
    ----------
    observed_cube : ndarray - shape (n_freq, n_pix)
    n_modes : int
    mask : ndarray - shape (n_pix,) contendo 1.0 e 0.0
    """
    # 1. Aplica a máscara transformando os pixels rejeitados (0.0) em NaN
    if mask is None:
        mask = np.ones(observed_cube.shape[1])  # Máscara completa (sem máscara)

    masked_cube = observed_cube.copy()
    masked_cube[:, mask == 0.0] = np.nan

    # 2. Média espacial por canal ignorando os NaNs
    channel_means = np.nanmean(masked_cube, axis=1, keepdims=True)
    centered_data = masked_cube - channel_means

    # 3. Substitui os NaNs por 0.0 APENAS para a álgebra linear não quebrar.
    # Como a média já foi removida, colocar 0.0 significa dizer que o pixel
    # mascarado assume exatamente o valor da média do canal (não introduz degraus).
    centered_data[np.isnan(centered_data)] = 0.0

    # 4. Matriz de covariância (np.cov funciona perfeitamente agora)
    covariance_matrix = np.cov(centered_data)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    # 5. Isola os modos dominantes
    sorted_indices = np.argsort(eigenvalues)[::-1]
    foreground_modes = eigenvectors[:, sorted_indices[:n_modes]]

    # 6. Projeção e Reconstrução
    foreground_coefficients = foreground_modes.T @ centered_data
    reconstructed_foreground = foreground_modes @ foreground_coefficients + channel_means

    # 7. Subtração final
    cleaned_cube = observed_cube - reconstructed_foreground

    # Opcional: devolve o cubo com a máscara aplicada no final para visualização
    cleaned_cube[:, mask == 0.0] = np.nan

    if fg_cube:
            return cleaned_cube, reconstructed_foreground
    else:
        return cleaned_cube


def fastica_clean(observed_cube, n_modes=4, mask=None, fg_cube=False):
    """
    Aplica o FastICA para remoção de foregrounds em mapas de rádio multifrequência.
    
    Parameters:
    -----------
    observed_cube : numpy.ndarray
        Array com formato (n_canais, n_pixels).
    n_modes : int
        Número de componentes independentes a extrair.
    mask : numpy.ndarray, optional
        Array 1D com formato (n_pixels,) contendo 1.0 para pixels válidos e 0.0 para mascarados.
    fg_cube : bool
        Se True, retorna também o cubo de foregrounds estimado.
        
    Returns:
    --------
    X_cleaned : numpy.ndarray
        Cubo limpo (sinal de 21cm) com formato (n_canais, n_pixels), 
        contendo np.nan nos pixels onde mask == 0.0.
    (opcional) X_fg : numpy.ndarray
        Cubo do foreground estimado com o mesmo formato e aplicação de np.nan.
    """
    n_channels, n_pixels = observed_cube.shape

    if mask is None:
        mask_bool = np.ones(n_pixels, dtype=bool)
    else:
        # Garante que a máscara seja um array booleano (True para pixels válidos)
        mask_bool = (mask == 1.0)

    # 1. Extrai apenas os pixels válidos para o ajuste do FastICA
    # Formato do X_unmasked: (n_pixels_validos, n_canais)
    X_unmasked = observed_cube[:, mask_bool].T

    # 2. Treina o FastICA apenas nos pixels válidos
    ica = FastICA(n_components=n_modes, random_state=42, max_iter=1000)
    ica.fit(X_unmasked)
    A_est = ica.mixing_  # Formato: (n_canais, n_modes)

    # 3. Constrói a matriz de projeção no espaço das frequências (n_canais, n_canais)
    W_fg = A_est @ np.linalg.inv(A_est.T @ A_est) @ A_est.T

    # 4. Limpa o cubo original mantendo a dimensão (n_canais, n_pixels)
    P_signal = np.eye(n_channels) - W_fg
    X_cleaned = P_signal @ observed_cube

    # 5. Aplica os NaNs nos pixels onde a máscara é 0 (mask_bool == False)
    X_cleaned[:, ~mask_bool] = np.nan

    if fg_cube:
        X_fg = W_fg @ observed_cube
        X_fg[:, ~mask_bool] = np.nan
        return X_cleaned, X_fg
    else:
        return X_cleaned

# Garante que o caminho do git clone está no sys.path
sys.path.insert(1, '/home/gabsilva/Desktop/GLASS/gmca4im/scripts')
import gmca4im_lib2 as g4i
### CUIDADO!! MASCARA SECA VAI GERAR ARTEFATOS NO GMCA, POIS ELE NÃO SABE LIDAR COM PIXELS FALTANDO.
def remove_foregrounds_gmca(
    cube_obs, 
    n_modes=3, 
    mask=None,
    fg_cube=False,
    n_scales=3, 
    mints=0.1, 
    nmax=100, 
    L0=0, 
    whitening=False, 
    epsi=1e-3
):
    """
    Aplica o algoritmo GMCA para remoção de foregrounds em mapas de rádio com máscara.

    Parâmetros:
    -----------
    cube_obs : numpy.ndarray
        Cubo de dados observados com formato (n_canais, n_pixels).
    mask : numpy.ndarray, optional
        Array 1D com formato (n_pixels,) contendo 1.0 para pixels válidos e 0.0 para mascarados.
    n_modes : int
        Número de fontes/componentes independentes a estimar (n_s).
    n_scales : int
        Número de escalas de Wavelet para decomposição espacial (J).
    mints : float
        Limiar mínimo para esparsidade comparada ao ruído.
    nmax : int
        Número máximo de iterações do GMCA.
    L0 : int
        Chaveia entre norma L0 (1) ou norma L1 (0).
    whitening : bool
        Se True, aplica o branqueamento (whitening) dos dados.
    epsi : float
        Regularização para o branqueamento.
    fg_cube : bool
        Se True, retorna também o cubo do foreground estimado.

    Retorna:
    --------
    cube_cleaned : numpy.ndarray
        Cubo limpo no formato (n_canais, n_pixels), com np.nan nos pixels mascarados.
    (opcional) cube_fg : numpy.ndarray
        Cubo de foregrounds estimado com o mesmo formato.
    """
    n_canais, n_pixels = cube_obs.shape

    if mask is None:
        mask_bool = np.ones(n_pixels, dtype=bool)
    else:
        mask_bool = (mask == 1.0)

    # 1. Prepara o cubo para a Transformada em Wavelet
    # Substituímos eventuais NaNs por 0.0 nos pixels mascarados para não corromper o transformado
    cube_for_wt = np.nan_to_num(cube_obs, nan=0.0).copy()
    cube_for_wt[:, ~mask_bool] = 0.0

    # 2. Aplica a Transformada em Wavelet (Starlet)
    X_wt = g4i.wavelet_transform(cube_for_wt, J=n_scales)

    # 3. Zera os coeficientes de Wavelet pertencentes às regiões mascaradas
    # Se X_wt tiver formato (n_canais, n_escalas, n_pixels) ou similar,
    # garantimos que o GMCA ignore a informação espacial dos pixels mascarados.
    if X_wt.ndim == 3:
        X_wt[:, :, ~mask_bool] = 0.0
    elif X_wt.shape[-1] == n_pixels:
        X_wt[..., ~mask_bool] = 0.0

    # 4. Configura os palpites iniciais e roda o GMCA
    AInit = None
    ColFixed = None

    A_est = g4i.run_GMCA(
        X_wt,
        AInit,
        n_modes,  # n_s
        mints,
        nmax,
        L0,
        ColFixed,
        whitening,
        epsi
    )

    # 5. Constrói o operador de projeção de foregrounds W_fg (n_canais, n_canais)
    W_fg = A_est @ np.linalg.inv(A_est.T @ A_est) @ A_est.T

    # 6. Aplica o filtro de limpeza no cubo original
    I = np.eye(n_canais)
    P_clean = I - W_fg
    
    cube_cleaned = P_clean @ cube_obs

    # 7. Preenche os pixels mascarados da saída com np.nan
    cube_cleaned[:, ~mask_bool] = np.nan

    if fg_cube:
        cube_fg = W_fg @ cube_obs
        cube_fg[:, ~mask_bool] = np.nan
        return cube_cleaned, cube_fg
    else:
        return cube_cleaned
    
######################################################
############    Funcao de Transferencia   ############
######################################################

import psutil
MAX_RAM = 70
def transfer_function(cube_seed, cube_fg, seeds, n_modes, cleaning_function, mask=None, channel=0, lmax=1000):
    """
    Calcula a função de transferência

        T_l = <Cl(rec,input)> / <Cl(input,input)>

    para um canal de frequência.

    Parameters
    ----------
    cube_rec : dict
        Dicionário contendo os mapas recuperados para cada seed.

    cube_seed : dict
        Dicionário contendo os mocks de HI de entrada.

    seeds : iterable
        Lista ou range das seeds utilizadas.

    channel : int
        Índice do canal de frequência.

    lmax : int, optional

    Returns
    -------
    ell : ndarray
    T : ndarray
    """

    cube_rec_seed = {}
    for seed in seeds:
        used = psutil.virtual_memory().used/1024**3
        if used > MAX_RAM:
            print(used, "GB de RAM usada.")
            break

        cube_observed_seed = cube_seed[seed] + cube_fg
        cube_rec_seed[seed] = cleaning_function(observed_cube=cube_observed_seed, n_modes=n_modes, mask=mask, fg_cube=False)

    # descobre o nside usando a primeira seed
    first_seed = next(iter(seeds))
    nside = hp.get_nside(cube_seed[first_seed][channel])

    if lmax is None:
        lmax = 3*nside - 1

    ell, cl_cross_mean_temp = calculate_cl_namaster(cleaned_map1=cube_seed[seeds[0]][channel], mask=mask, lmax=lmax)

    cl_cross_mean = np.zeros(len(ell))
    cl_input_mean = np.zeros(len(ell))

    for seed in seeds:

        m_input = cube_seed[seed][channel]
        m_rec   = cube_rec_seed[seed][channel]

        ell, cl_cross_mean_temp = calculate_cl_namaster(cleaned_map1=m_rec, mask=mask, lmax=lmax)
        ell, cl_input_mean_temp = calculate_cl_namaster(cleaned_map1=m_input, mask=mask, lmax=lmax)

        cl_cross_mean += cl_cross_mean_temp
        cl_input_mean += cl_input_mean_temp

    cl_cross_mean /= len(seeds)
    cl_input_mean /= len(seeds)

    T = cl_cross_mean / cl_input_mean

    return ell, T #.astype(int).tolist()