import numpy as np
from scipy import fftpack
from scipy.stats import entropy
from skimage.util import view_as_windows
from skimage.filters import sobel
from skimage.restoration import denoise_tv_chambolle
import pywt

def gradient_score(img):
    gx, gy = np.gradient(img)
    grad_mag = np.sqrt(gx**2 + gy**2)
    return np.mean(grad_mag)

def frequency_slope(img):

    f = np.fft.fftshift(np.fft.fft2(img))
    power = np.abs(f)**2

    h, w = power.shape
    y, x = np.indices((h, w))
    r = np.sqrt((x - w//2)**2 + (y - h//2)**2)

    r = r.astype(int)
    radial_mean = np.bincount(r.ravel(), power.ravel()) / np.bincount(r.ravel())

    freqs = np.arange(1, len(radial_mean))
    slope = np.polyfit(np.log(freqs), np.log(radial_mean[1:]), 1)[0]

    return slope

def periodic_peak_strength(img):

    f = np.abs(np.fft.fftshift(np.fft.fft2(img)))
    mean = np.mean(f)
    peaks = np.sum(f > 3 * mean)

    return peaks / f.size

def cfa_score(img):

    even = img[::2, ::2]
    odd = img[1::2, 1::2]

    return np.abs(np.mean(even) - np.mean(odd))

def sensor_noise_score(img):

    smooth = denoise_tv_chambolle(img, weight=0.1)
    noise = img - smooth

    return np.std(noise)

def prnu_score(img):

    smooth = denoise_tv_chambolle(img, weight=0.1)
    residual = img - smooth

    return np.var(residual)

def jpeg_score(img):

    v1 = img[:,7::8]
    v2 = img[:,8::8]

    h1 = img[7::8,:]
    h2 = img[8::8,:]

    # match shapes
    v_min = min(v1.shape[1], v2.shape[1])
    h_min = min(h1.shape[0], h2.shape[0])

    vertical = np.abs(v1[:,:v_min] - v2[:,:v_min])
    horizontal = np.abs(h1[:h_min,:] - h2[:h_min,:])

    return np.mean(vertical) + np.mean(horizontal)

def patch_periodicity(img, patch=8):

    patches = view_as_windows(img, (patch, patch), step=patch)
    patches = patches.reshape(-1, patch*patch)

    corr = np.corrcoef(patches)

    return np.mean(np.abs(corr))

def noise_residual_score(img):

    smooth = denoise_tv_chambolle(img, weight=0.2)
    residual = img - smooth

    return np.mean(np.abs(residual))

def noise_intensity_score(img):

    return np.std(img)

def color_corr_score(img):

    a = img[:-1,:].flatten()
    b = img[1:,:].flatten()

    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0

    return np.corrcoef(a,b)[0,1]

def wavelet_score(img):

    coeffs = pywt.wavedec2(img, 'haar', level=2)

    energy = 0
    for level in coeffs[1:]:
        for band in level:
            energy += np.sum(np.abs(band))

    return energy

def multiscale_entropy(img):

    entropies = []

    for scale in [1,2,4]:
        small = img[::scale, ::scale]
        hist,_ = np.histogram(small, bins=50)
        entropies.append(entropy(hist + 1e-8))

    return np.mean(entropies)

def patch_stat_variance(img, patch=8):

    patches = view_as_windows(img, (patch, patch), step=patch)
    patches = patches.reshape(-1, patch*patch)

    return np.var(np.mean(patches, axis=1))

def spectral_regularization(img):

    f = np.abs(np.fft.fft2(img))
    return np.var(f)

def diffusion_reconstruction_error(img):

    smooth = denoise_tv_chambolle(img, weight=0.2)
    return np.mean((img - smooth)**2)

def hessian_score(img):

    gx, gy = np.gradient(img)
    gxx, gxy = np.gradient(gx)
    gyx, gyy = np.gradient(gy)

    hessian_det = gxx*gyy - gxy*gyx

    return np.mean(np.abs(hessian_det))

def gradient_entropy(img):

    gx, gy = np.gradient(img)
    grad = np.sqrt(gx**2 + gy**2)

    hist,_ = np.histogram(grad, bins=50)

    return entropy(hist + 1e-8)

from sklearn.decomposition import PCA

def patch_dimensionality(img, patch=8):

    patches = view_as_windows(img, (patch,patch), step=patch)
    patches = patches.reshape(-1, patch*patch)

    pca = PCA()
    pca.fit(patches)

    return np.sum(pca.explained_variance_ratio_[:5])

def perturbation_stability(img):

    noise = np.random.normal(0,0.01,img.shape)

    perturbed = img + noise

    diff = np.mean(np.abs(img - perturbed))

    return diff

# New features

def gradient_to_noise_ratio(img):
    grad = gradient_score(img)
    noise = noise_intensity_score(img)
    return grad / (noise + 1e-8)

def wavelet_to_gradient_ratio(img):
    wav = wavelet_score(img)
    grad = gradient_score(img)
    return wav / (grad + 1e-8)

def entropy_to_variance_ratio(img):
    ent = multiscale_entropy(img)
    var = patch_stat_variance(img)
    return ent / (var + 1e-8)

def spectral_to_periodic_ratio(img):
    spec = spectral_regularization(img)
    per = periodic_peak_strength(img)
    return spec / (per + 1e-8)

def hessian_to_gradient_ratio(img):
    hess = hessian_score(img)
    grad = gradient_score(img)
    return hess / (grad + 1e-8)

def patch_corr_to_periodicity(img):
    corr = color_corr_score(img)  # reusing for vertical correlation
    per = patch_periodicity(img)
    return corr / (per + 1e-8)

def noise_residual_to_intensity_ratio(img):
    res = noise_residual_score(img)
    intens = noise_intensity_score(img)
    return res / (intens + 1e-8)

def diffusion_to_prnu_ratio(img):
    diff = diffusion_reconstruction_error(img)
    prnu = prnu_score(img)
    return diff / (prnu + 1e-8)

def gradient_entropy_to_score_ratio(img):
    ent = gradient_entropy(img)
    score = gradient_score(img)
    return ent / (score + 1e-8)

def wavelet_to_spectral_ratio(img):
    wav = wavelet_score(img)
    spec = spectral_regularization(img)
    return wav / (spec + 1e-8)

def compute_feature_vector(img):

    X = [

    gradient_score(img),
    frequency_slope(img),
    periodic_peak_strength(img),
    cfa_score(img),
    sensor_noise_score(img),
    prnu_score(img),
    jpeg_score(img),
    patch_periodicity(img),
    noise_residual_score(img),
    noise_intensity_score(img),
    color_corr_score(img),
    wavelet_score(img),
    multiscale_entropy(img),
    patch_stat_variance(img),
    spectral_regularization(img),
    diffusion_reconstruction_error(img),
    hessian_score(img),
    gradient_entropy(img),
    patch_dimensionality(img),
    perturbation_stability(img),
    # New ratio features
    gradient_to_noise_ratio(img),
    wavelet_to_gradient_ratio(img),
    entropy_to_variance_ratio(img),
    spectral_to_periodic_ratio(img),
    hessian_to_gradient_ratio(img),
    patch_corr_to_periodicity(img),
    noise_residual_to_intensity_ratio(img),
    diffusion_to_prnu_ratio(img),
    gradient_entropy_to_score_ratio(img),
    wavelet_to_spectral_ratio(img)

    ]

    return np.nan_to_num(np.array(X), nan=0.0, posinf=0.0, neginf=0.0)

    X = [

    gradient_score(img),
    frequency_slope(img),
    periodic_peak_strength(img),
    cfa_score(img),
    sensor_noise_score(img),
    prnu_score(img),
    jpeg_score(img),
    patch_periodicity(img),
    noise_residual_score(img),
    noise_intensity_score(img),
    color_corr_score(img),
    wavelet_score(img),
    multiscale_entropy(img),
    patch_stat_variance(img),
    spectral_regularization(img),
    diffusion_reconstruction_error(img),
    hessian_score(img),
    gradient_entropy(img),
    patch_dimensionality(img),
    perturbation_stability(img)

    ]

    return np.nan_to_num(np.array(X), nan=0.0, posinf=0.0, neginf=0.0)

#Test
# img = np.random.rand(256,256)
# print(compute_feature_vector(img))