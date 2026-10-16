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
# channel = 0
# n_modes=3

import sys

import numpy as np
import healpy as hp
import matplotlib.pyplot as plt
import h5py
import pynkowski as mf
import pymaster as nmt
from sklearn.decomposition import FastICA
import psutil
from astropy.wcs import WCS
import pickle

MAX_RAM = 70
path = "/home/gabsilva/Desktop/GLASS/data/" 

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
        
    print(f"{caminho_arquivo} carregado com sucesso. shape: {cubo_dados.shape}, nside: {nside}")
    return cubo_dados


def smooth_channels(cube_map, fwhm=None):
    if fwhm is None:
        fwhm = np.radians(40.0 / 60.0)
    map_out = [hp.smoothing(cube_map[channel], fwhm=fwhm) for channel in range(cube_map.shape[0])]
    return np.array(map_out)

np.random.seed(42)
seeds = np.random.randint(0, 10000, size=20) # [7270,  860, 5390, 5191, 5734, 6265,  466, 4426, 5578, 8322, 1685, 769, 6949, 2433, 5311, 5051, 6420, 1184, 4555, 3385]
def carregar_dados(seeds=seeds, fwhm=None, path=path):
    cube_delta_hi_seed = {}
    for seed in seeds:
        cube_delta_hi_seed[seed] =  smooth_channels(carregar_healpix_hdf5(path + "seeds/" + f"cube_delta_hi_{seed}.h5"), fwhm=fwhm)

    cube_fg = smooth_channels(carregar_healpix_hdf5(path + "cube_fg.h5"), fwhm=fwhm)
    cube_delta_hi = smooth_channels(carregar_healpix_hdf5(path + "cube_delta_hi.h5"), fwhm=fwhm)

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


def criar_mascara_healpix_quadrada(nside=256, ra_bounds=(55, -45), dec_bounds=(5, -75), area=None):
    """
    Cria uma máscara HEALPix booleana para uma região retangular em RA/DEC.

    Parâmetros
    ----------
    nside : int
        Nside do mapa HEALPix.
    ra_bounds : tuple
        Limites de RA em graus. Ex.: (50, -50). Serve de centro/referência caso 'area' seja informada.
    dec_bounds : tuple
        Limites de DEC em graus. Ex.: (5, -75).
    area : float, optional
        Área total desejada para a região não mascarada em GRAUS QUADRADOS (deg²).
        Se None, utiliza 'ra_bounds' diretamente. Se informado, substitui o intervalo
        de 'ra_bounds' para cobrir exatamente essa área, mantendo 'dec_bounds' fixo.

    Retorno
    -------
    mask : numpy.ndarray
        Máscara booleana 1D com tamanho npix (True dentro da região).
    """
    dec_min, dec_max = sorted(dec_bounds)

    if area is not None:
        # Ângulo sólido por grau de RA fixando Dec: d(Area)/d(RA) = sin(dec_max) - sin(dec_min) rad/rad
        # Convertendo radianos para graus: (180/pi) * (sin(dec_max) - sin(dec_min)) deg²/deg
        delta_sin_dec = np.sin(np.radians(dec_max)) - np.sin(np.radians(dec_min))
        
        if delta_sin_dec <= 0:
            raise ValueError("dec_bounds inválido ou com intervalo nulo.")

        delta_ra = area / ((180.0 / np.pi) * delta_sin_dec)

        # Centraliza o novo delta_ra no centro do ra_bounds original
        ra_min = ra_bounds[0]
        ra_max = ra_min + delta_ra
    else:
        ra_min, ra_max = sorted(ra_bounds)

    npix = hp.nside2npix(nside)
    pixels = np.arange(npix)

    ra, dec = hp.pix2ang(nside, pixels, lonlat=True)

    # Coloca RA no intervalo [-180, 180)
    ra = ((ra + 180) % 360) - 180

    mask = (
        (ra >= ra_min) & (ra <= ra_max) &
        (dec >= dec_min) & (dec <= dec_max)
    )

    return mask



def create_bingo_mask(synchrotron_map=None, percentile=80):
    """Mascara os pixels mais brilhantes do mapa de síncrotron."""
    mask = criar_mascara_healpix_quadrada(nside=256, ra_bounds=(180, -180), dec_bounds=(-8, -25), area=None)

    if synchrotron_map is not None:
        mask_sync = create_synchrotron_threshold_mask(synchrotron_map, percentile=percentile)
        return mask*mask_sync
    else:
        return mask
        

######################################################
################     Estatística     #################
######################################################

def calculate_cl_namaster(map1, map2=None, mask=None, lmax=512):
    """
    Calcula o Cl corrigindo o acoplamento de modos via NaMaster.
    Se map2 for fornecido, calcula o Cross-Cl.
    Se map2=None, calcula o Auto-Cl do map1.
    """
    if mask is None:
        mask = np.ones_like(map1)  # Máscara completa (sem máscara)

    nside = hp.npix2nside(len(mask))

    # --- 1. Tratamento do Mapa 1 ---
    map_masked1 = np.copy(map1)
    media1 = np.mean(map_masked1[mask == 1])
    map_masked1 -= media1
    map_masked1[mask == 0.0] = 0.0
    map_masked1[np.isnan(map_masked1)] = 0.0
    
    # Cria o campo para o Mapa 1
    field1 = nmt.NmtField(mask, [map_masked1], spin=0)

    # --- 2. Tratamento do Mapa 2 (ou Auto-Cl) ---
    if map2 is not None:
        # Se houver um segundo mapa, trata os dados dele e cria o field2
        map_masked2 = np.copy(map2)
        media2 = np.mean(map_masked2[mask == 1])
        map_masked2 -= media2
        map_masked2[mask == 0.0] = 0.0
        map_masked2[np.isnan(map_masked2)] = 0.0
        
        field2 = nmt.NmtField(mask, [map_masked2], spin=0)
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

def compute_cl_seeds(cube_seed, seeds=seeds, channel=0, mask=None, lmax=1000):

    if mask is None:
        return np.array([hp.anafast(cube_seed[seed][channel], lmax=lmax) for seed in seeds])
    else:
        cls = [calculate_cl_namaster(cube_seed[seed][channel], mask=mask, lmax=lmax)[1] for seed in seeds]
        ells = calculate_cl_namaster(cube_seed[seeds[0]][channel], mask=mask, lmax=lmax)[0]
        return np.tile(ells, (len(seeds), 1)), np.array(cls)


def minkowski_f(map_in, mask=None, treshold=None, normalise=True):
    if treshold is None:
        treshold = np.arange(-5., 5.01, 0.1)
    map_in = mf.Healpix(map_in, normalise=normalise, mask=np.bool(mask)) 
    v0 = mf.V0(map_in, treshold)
    v1 = mf.V1(map_in, treshold)
    v2 = mf.V2(map_in, treshold)

    return v0, v1, v2


def minkowski_f_seeds(cube_seed, seeds=seeds, channel=0, mask=None, treshold=None):
    v0_dict = {}
    v1_dict = {}
    v2_dict = {}
    for seed in seeds:
        v0, v1, v2 = minkowski_f(cube_seed[seed], channel=channel, mask=mask, treshold=treshold)
        v0_dict[seed] = v0
        v1_dict[seed] = v1
        v2_dict[seed] = v2
    return v0_dict, v1_dict, v2_dict


def percentual_difference(array1, array2):
    """
    Calcula a diferença percentual entre dois arrays.
    """
    return 100.0 * (array1 - array2) / array1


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
def remove_foregrounds_gmca(cube_obs, n_modes=3, mask=None, fg_cube=False, 
                            n_scales=3, mints=0.1, nmax=100, L0=0, whitening=False, epsi=1e-3):
    """
    Aplica o algoritmo GMCA para remoção de foregrounds em mapas de rádio com máscara.

    Parâmetros:
    -----------
    cube_obs : numpy.ndarray -> Cubo de dados observados com formato (n_canais, n_pixels).
    mask : numpy.ndarray, optional -> Array 1D com formato (n_pixels,) contendo 1.0 para pixels válidos e 0.0 para mascarados.
    n_modes : int -> Número de fontes/componentes independentes a estimar (n_s).
    n_scales : int -> Número de escalas de Wavelet para decomposição espacial (J).
    mints : float -> Limiar mínimo para esparsidade comparada ao ruído.
    nmax : int -> Número máximo de iterações do GMCA.
    L0 : int -> Chaveia entre norma L0 (1) ou norma L1 (0).
    whitening : bool -> Se True, aplica o branqueamento (whitening) dos dados.
    epsi : float -> Regularização para o branqueamento.
    fg_cube : bool -> Se True, retorna também o cubo do foreground estimado.

    Retorna:
    --------
    cube_cleaned : numpy.ndarray -> Cubo limpo no formato (n_canais, n_pixels), com np.nan nos pixels mascarados.
    (opcional) cube_fg : numpy.ndarray -> Cubo de foregrounds estimado com o mesmo formato.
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

def transfer_function(cube_hi_seed, cube_fg, seeds, n_modes, cleaning_function, channel=0, mask=None, lmax=1000):
    """
    Calcula a função de transferência acumulando os $C_l$ em streaming para economizar RAM.
    """
    # Descobre o nside e inicializa arrays a partir da primeira seed válida
    seeds_list = list(seeds)
    first_seed = seeds_list[0]
    nside = hp.get_nside(cube_hi_seed[first_seed][channel])

    if lmax is None:
        lmax = 3 * nside - 1

    # Faz uma execução de teste rápida para determinar o tamanho do vetor 'ell'
    m_sample = cube_hi_seed[first_seed][channel]
    ell, _ = calculate_cl_namaster(map1=m_sample, mask=mask, lmax=lmax)

    cl_rec_sum = np.zeros_like(ell, dtype=np.float64)
    cl_input_sum = np.zeros_like(ell, dtype=np.float64)
    processed_seeds_count = 0

    for seed in seeds_list:
        # Checagem de limite de RAM
        used = psutil.virtual_memory().used / 1024**3
        if 'MAX_RAM' in globals() and used > MAX_RAM:
            print(f"Interrompido: {used:.2f} GB de RAM usada (limite excedido).")
            break

        # Processamento sob demanda (sem salvar no dicionário global)
        cube_observed_seed = cube_hi_seed[seed] + cube_fg
        cube_rec = cleaning_function(observed_cube=cube_observed_seed, n_modes=n_modes, mask=mask, fg_cube=False)

        # Extrai apenas os mapas do canal de interesse
        m_rec = cube_rec[channel]
        m_input = cube_hi_seed[seed][channel]

        # Libera o cubo completo da limpeza da memória imediatamente
        del cube_rec, cube_observed_seed

        # Calcula os $C_l$ e acumula
        _, cl_rec_temp = calculate_cl_namaster(map1=m_rec, mask=mask, lmax=lmax)
        _, cl_input_temp = calculate_cl_namaster(map1=m_input, mask=mask, lmax=lmax)

        cl_rec_sum += cl_rec_temp
        cl_input_sum += cl_input_temp
        processed_seeds_count += 1

    if processed_seeds_count == 0:
        raise RuntimeError("Nenhuma seed foi processada devido ao limite de RAM.")

    # Média final
    cl_cross_mean = cl_rec_sum / processed_seeds_count
    cl_input_mean = cl_input_sum / processed_seeds_count

    T = cl_cross_mean / cl_input_mean

    return ell, T


def transfer_function_mf(cube_hi_seed, cube_fg, seeds, n_modes, cleaning_function, channel=0, mask=None, treshold=None):
    """
    Calcula a função de transferência acumulando os funcionais de minkowski em streaming para economizar RAM.
    """

    seeds_list = list(seeds)

    if treshold is None:
        treshold = np.arange(-5., 5.01, 0.1)

    v0_rec_sum = np.zeros_like(treshold, dtype=np.float64)
    v1_rec_sum = np.zeros_like(treshold, dtype=np.float64)
    v2_rec_sum = np.zeros_like(treshold, dtype=np.float64)

    v0_input_sum = np.zeros_like(treshold, dtype=np.float64)
    v1_input_sum = np.zeros_like(treshold, dtype=np.float64)
    v2_input_sum = np.zeros_like(treshold, dtype=np.float64)
    processed_seeds_count = 0

    for seed in seeds_list:
        # Checagem de limite de RAM
        used = psutil.virtual_memory().used / 1024**3
        if 'MAX_RAM' in globals() and used > MAX_RAM:
            print(f"Interrompido: {used:.2f} GB de RAM usada (limite excedido).")
            break

        # Processamento sob demanda (sem salvar no dicionário global)
        cube_observed_seed = cube_hi_seed[seed] + cube_fg
        cube_rec = cleaning_function(observed_cube=cube_observed_seed, n_modes=n_modes, mask=mask, fg_cube=False)

        # Extrai apenas os mapas do canal de interesse
        m_rec = cube_rec[channel]
        m_input = cube_hi_seed[seed][channel]

        # Libera o cubo completo da limpeza da memória imediatamente
        del cube_rec, cube_observed_seed

        # Calcula os mf e acumula
        v0_rec_temp, v1_rec_temp, v2_rec_temp = minkowski_f(m_rec, mask=mask, treshold=treshold)
        v0_input_temp, v1_input_temp, v2_input_temp = minkowski_f(m_input, mask=mask, treshold=treshold)

        v0_rec_sum += v0_rec_temp
        v1_rec_sum += v1_rec_temp
        v2_rec_sum += v2_rec_temp

        v0_input_sum += v0_input_temp
        v1_input_sum += v1_input_temp
        v2_input_sum += v2_input_temp
        processed_seeds_count += 1

    if processed_seeds_count == 0:
        raise RuntimeError("Nenhuma seed foi processada devido ao limite de RAM.")

    # Média final
    v0_cross_mean = v0_rec_sum / processed_seeds_count
    v1_cross_mean = v1_rec_sum / processed_seeds_count
    v2_cross_mean = v2_rec_sum / processed_seeds_count

    v0_input_mean = v0_input_sum / processed_seeds_count
    v1_input_mean = v1_input_sum / processed_seeds_count
    v2_input_mean = v2_input_sum / processed_seeds_count

    T0 = v0_cross_mean / v0_input_mean
    T1 = v1_cross_mean / v1_input_mean
    T2 = v2_cross_mean / v2_input_mean

    return T0, T1, T2

######################################################
######################    Plot   #####################
######################################################

import matplotlib.cm as cm
import matplotlib.colors as mcolors

def plot_minkowski_and_cl(
    cube, 
    redshifts=None, 
    thresholds=np.arange(-5.0, 5.01, 0.1), 
    lmax=500, 
    cmap_name='cividis_r',
    mask=None,
    figsize=(6, 10)
):
    """
    Gera o plot dos 3 Funcionais de Minkowski (Área, Perímetro e Gênero) 
    e do Espectro de Potência Angular (C_l) para cada canal de um cubo de dados.

    Parâmetros:
    -----------
    cube : numpy.ndarray
        Cubo de dados com formato (n_canais, n_pixels).
    minkowski_func : callable
        Sua função para calcular os funcionais de Minkowski. 
        Deve ter a assinatura: minkowski_func(cube, channel=ch, treshold=thresholds, normalise=True)
        e retornar a tupla (v0, v1, v2).
    redshifts : array-like, optional
        Valores de redshift médio de cada canal para compor a barra de cores.
        Se None, utiliza os índices dos canais.
    thresholds : numpy.ndarray
        Array com os valores de threshold (nu).
    lmax : int
        Multipolo máximo para o cálculo de hp.anafast.
    cmap_name : str
        Nome do colormap do Matplotlib para a variação de redshift.
    figsize : tuple
        Tamanho da figura (largura, altura).
    """
    n_canais, n_pixels = cube.shape

    # Se não forem informados os redshifts, usa a contagem dos canais
    if redshifts is None:
        redshifts = np.arange(n_canais)

    # Listas para armazenar as estatísticas por canal
    v0_all, v1_all, v2_all = [], [], []
    ell_all = []
    cl_all = []

    # 1. Cálculo das estatísticas para cada canal
    for ch in range(n_canais):
        # Chama a sua função externa de Minkowski
        v0, v1, v2 = minkowski_f(cube[ch], treshold=thresholds, mask=mask, normalise=True)
        v0_all.append(v0)
        v1_all.append(v1)
        v2_all.append(v2)
        
        # Cálculo do C_l via healpy
        mapa_canal = cube[ch]
        ell, cl = calculate_cl_namaster(mapa_canal*mask, mask=mask, lmax=lmax)
        cl_all.append(cl)
        ell_all.append(ell)

    v0_all = np.array(v0_all)
    v1_all = np.array(v1_all)
    v2_all = np.array(v2_all)
    cl_all = np.array(cl_all)
    ell_all = np.array(ell_all)

    # Multipolos para o quarto painel
    #l = np.arange(cl_all.shape[1])

    # 2. Configuração dos Subplots
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=False)
    fig.subplots_adjust(hspace=0.15)

    # Configuração de cores baseada no redshift
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=np.min(redshifts), vmax=np.max(redshifts))

    # 3. Plotagem das curvas
    for ch in range(n_canais):
        color = cmap(norm(redshifts[ch]))
        
        # Painéis de Minkowski (V0, V1, 10^-2 * V2)
        axes[0].plot(thresholds, v0_all[ch], color=color, alpha=0.8, lw=1.2)
        axes[1].plot(thresholds, v1_all[ch], color=color, alpha=0.8, lw=1.2)
        axes[2].plot(thresholds, 10**(-2) * v2_all[ch], color=color, alpha=0.8, lw=1.2)
        
        # Painel do C_l (l * C_l)
        axes[3].plot(ell_all[ch], ell_all[ch] * cl_all[ch], color=color, alpha=0.8, lw=1.2)

    # 4. Ajustes estéticos dos eixos
    for ax in axes[:3]:
        ax.set_xlim(thresholds.min(), thresholds.max())
        ax.set_xticklabels([])  # Oculta rótulos intermediários do eixo x

    axes[2].set_xlabel(r"Threshold, $\nu$")

    axes[3].set_xlim(0, 750)
    axes[3].set_xlabel(r"Multipole, $\ell$")
    axes[3].set_yscale('log')

    # Rótulos dos eixos y
    axes[0].set_ylabel(r"$V_0(\nu)$")
    axes[1].set_ylabel(r"$V_1(\nu)$")
    axes[2].set_ylabel(r"$10^{-2} \times V_2(\nu)$")
    axes[3].set_ylabel(r"$\ell C_\ell\ [\mathrm{mK}^2]$")

    # 5. Adição da barra de cores (Colorbar)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), orientation='vertical', pad=0.03, aspect=30)
    cbar.set_label("Average Redshift", rotation=270, labelpad=15)

    return fig, axes



