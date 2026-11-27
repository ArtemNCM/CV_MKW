# ----------------  МКР. Завдання 5: кластеризація аерофотознімків  ----------------

'''
Демонстрація алгоритмів кластеризації на аерофотознімках:
1. K-Means (OpenCV)
2. Agglomerative clustering, Ward (scikit-learn)
3. Mean Shift (scikit-learn)

Ознаки пікселя: колір CIE L*a*b*.
Маски розмітки використовуються лише для верифікації результату.

Джерело даних:
https://huggingface.co/datasets/gymprathap/Semantic-Segmentation-Aerial-Imagery-Dataset

Package                      Version
---------------------------- -----------
opencv-python                5.1.0
numpy                        2.5.4
scikit-learn                 1.9.1
scipy                        1.18.1
matplotlib                   3.11.2

'''

import os
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering, MeanShift, estimate_bandwidth
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'images', 'Semantic segmentation dataset')
OUT_DIR = os.path.join(BASE_DIR, 'results')

IMAGES = [('Tile 1', 'image_part_008'), ('Tile 2', 'image_part_001'), ('Tile 8', 'image_part_007')]

K = 5                   # вода, ґрунт, дорога, будівля, рослинність
SAMPLE = 6000           # підвибірка пікселів для Ward та Mean Shift
SEED = 0

# кольори класів у масках (classes.json датасету їм не відповідає)
CLASSES = [('Building', '#3C1098'), ('Land', '#8429F6'), ('Road', '#6EC1E4'),
           ('Vegetation', '#FEDD3A'), ('Water', '#E2A929'), ('Unlabeled', '#9B9B9B')]
UNLABELED = 5
CLASS_RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in CLASSES], np.uint8)


# ------------------------------- завантаження даних ---------------------------------
def read_rgb(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_data(tile, name):
    img = read_rgb(os.path.join(DATA_DIR, tile, 'images', name + '.jpg'))
    mask = read_rgb(os.path.join(DATA_DIR, tile, 'masks', name + '.png'))
    gt = np.full(mask.shape[:2], UNLABELED)
    for i, rgb in enumerate(CLASS_RGB):
        gt[np.all(mask == rgb, axis=-1)] = i
    return img, gt


# ------------------------------- формування ознак -----------------------------------
def features(img):
    # --------  фільтрація шуму зі збереженням меж
    smooth = cv2.bilateralFilter(img, 9, 40, 7)
    # --------  перехід у простір CIE L*a*b*
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    return np.float32(lab.reshape(-1, 3))


def nearest_center(X, centers):
    labels = np.empty(len(X), np.int32)
    for s in range(0, len(X), 500000):
        d = ((X[s:s + 500000, None, :] - centers[None]) ** 2).sum(-1)
        labels[s:s + 500000] = d.argmin(1)
    return labels


# ------------------------------- кластеризація по kmeans ----------------------------
def Cluster_kmeans(X):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    attempts = 5
    cv2.setRNGSeed(SEED)
    ret, label, center = cv2.kmeans(X, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
    return label.flatten()


# ------------------------------- ієрархічна кластеризація (Ward) --------------------
def Cluster_agglomerative(X, Xs):
    cluster = AgglomerativeClustering(n_clusters=K, linkage='ward', metric='euclidean')
    labels = cluster.fit_predict(Xs)
    centers = np.array([Xs[labels == c].mean(0) for c in range(K)])
    return nearest_center(X, centers)


# ------------------------------- кластеризація по Mean Shift ------------------------
def Cluster_meanshift(X, Xs):
    bandwidth = estimate_bandwidth(Xs, quantile=0.12, n_samples=2000, random_state=SEED)
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True, min_bin_freq=5)
    ms.fit(Xs)
    return nearest_center(X, ms.cluster_centers_)


# ------------------------------- верифікація за маскою ------------------------------
def evaluate(labels, gt):
    valid = gt.ravel() != UNLABELED
    y_true, y_pred = gt.ravel()[valid], labels[valid]

    # --------  кожному кластеру - клас, що в ньому переважає
    mapping = np.array([np.bincount(y_true[y_pred == c], minlength=len(CLASSES)).argmax()
                        for c in range(labels.max() + 1)])
    y_map = mapping[y_pred]

    iou = {}
    for c in np.unique(y_true):
        iou[CLASSES[c][0]] = np.sum((y_map == c) & (y_true == c)) / np.sum((y_map == c) | (y_true == c))

    metrics = {'k': labels.max() + 1,
               'PA': np.mean(y_map == y_true),
               'mIoU': np.mean(list(iou.values())),
               'ARI': adjusted_rand_score(y_true, y_pred),
               'NMI': normalized_mutual_info_score(y_true, y_pred),
               'base': np.bincount(y_true).max() / len(y_true),
               'IoU': iou}
    return metrics, mapping


# ------------------------------- відображення результату ----------------------------
def mean_colors(img, labels):
    flat = img.reshape(-1, 3).astype(np.float32)
    center = np.array([flat[labels == c].mean(0) for c in range(labels.max() + 1)])
    return np.uint8(center[labels]).reshape(img.shape)


def plot_result(title, img, gt, results, file_out):
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    ax[0, 0].imshow(img), ax[0, 0].set_title('Input Image')
    ax[1, 0].imshow(CLASS_RGB[gt]), ax[1, 0].set_title('Mask (ground truth)')
    for j, (alg, (labels, m, mapping)) in enumerate(results.items(), start=1):
        ax[0, j].imshow(mean_colors(img, labels))
        ax[0, j].set_title(f'{alg}: {m["k"]} clusters')
        ax[1, j].imshow(CLASS_RGB[mapping[labels]].reshape(img.shape))
        ax[1, j].set_title(f'PA={m["PA"]:.2f}  mIoU={m["mIoU"]:.2f}  ARI={m["ARI"]:.2f}  NMI={m["NMI"]:.2f}')
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    fig.legend(handles=[Patch(color=c, label=n) for n, c in CLASSES], loc='lower center', ncol=6)
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(file_out, dpi=110)
    plt.close(fig)


def plot_elbow(X, rng, title, file_out):
    Xs = X[rng.choice(len(X), 20000, replace=False)]
    ks = range(2, 9)
    inertia, silhouette = [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    for k in ks:
        cv2.setRNGSeed(SEED)
        ret, label, center = cv2.kmeans(Xs, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        inertia.append(ret)
        silhouette.append(silhouette_score(Xs[:5000], label.ravel()[:5000]))

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ks, inertia, 'o-', color='tab:blue')
    ax1.set_xlabel('K'), ax1.set_ylabel('Inertia', color='tab:blue')
    ax2 = ax1.twinx()
    ax2.plot(ks, silhouette, 's--', color='tab:orange')
    ax2.set_ylabel('Silhouette', color='tab:orange')
    ax1.axvline(K, color='gray', ls=':')
    plt.title(title)
    fig.tight_layout()
    fig.savefig(file_out, dpi=110)
    plt.close(fig)


def plot_dendrogram(Xs, title, file_out):
    linked = linkage(Xs[:1500], 'ward')
    cut = (linked[-(K - 1), 2] + linked[-K, 2]) / 2
    plt.figure(figsize=(10, 4))
    dendrogram(linked, truncate_mode='lastp', p=30, show_leaf_counts=True, color_threshold=cut)
    plt.axhline(cut, color='gray', ls=':')
    plt.title(title), plt.ylabel('Ward distance')
    plt.tight_layout()
    plt.savefig(file_out, dpi=110)
    plt.close()


def plot_summary(summary, file_out):
    tiles = [t for t, _ in IMAGES]
    algs = list(summary[tiles[0]])
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
    w = 0.8 / len(algs)
    x = np.arange(len(tiles))
    for i, met in enumerate(['PA', 'mIoU', 'ARI', 'NMI']):
        for j, alg in enumerate(algs):
            ax[i].bar(x + j * w, [summary[t][alg][met] for t in tiles], w, label=alg)
        ax[i].set_xticks(x + w), ax[i].set_xticklabels(tiles)
        ax[i].set_ylim(0, 1), ax[i].set_title(met)
    # --------  база: усі пікселі віднесено до найчастішого класу
    for n, t in enumerate(tiles):
        ax[0].hlines(summary[t][algs[0]]['base'], n - 0.1, n + 0.7, colors='black', linestyles='--',
                     label='majority class baseline' if n == 0 else None)
    ax[0].legend(fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(file_out, dpi=110)
    plt.close(fig)


# ------------------------------- обробка одного знімка ------------------------------
def process(tile, name, summary):
    img, gt = load_data(tile, name)
    tag = tile.replace(' ', '_')
    print(f'\n=== {tile} / {name}  {img.shape[1]}x{img.shape[0]} ===')

    X = features(img)
    rng = np.random.default_rng(SEED)
    Xs = X[rng.choice(len(X), SAMPLE, replace=False)]

    results = {}
    for alg, fn in [('K-Means', lambda: Cluster_kmeans(X)),
                    ('Agglomerative (Ward)', lambda: Cluster_agglomerative(X, Xs)),
                    ('Mean Shift', lambda: Cluster_meanshift(X, Xs))]:
        t = time.perf_counter()
        labels = fn()
        t = time.perf_counter() - t
        m, mapping = evaluate(labels, gt)
        results[alg] = (labels, m, mapping)
        summary.setdefault(tile, {})[alg] = m
        print(f'  {alg:20s} k={m["k"]}  PA={m["PA"]:.3f}  mIoU={m["mIoU"]:.3f}  '
              f'ARI={m["ARI"]:.3f}  NMI={m["NMI"]:.3f}  t={t:.1f}s')
        print('       IoU: ' + '  '.join(f'{c}={v:.2f}' for c, v in m['IoU'].items()))

    plot_result(f'{tile} / {name}', img, gt, results, os.path.join(OUT_DIR, f'{tag}_comparison.png'))

    plot_elbow(X, rng, f'{tile}: inertia & silhouette, K = 2..8', os.path.join(OUT_DIR, f'{tag}_elbow.png'))
    plot_dendrogram(Xs, f'{tile}: dendrogram (Ward)', os.path.join(OUT_DIR, f'{tag}_dendrogram.png'))


# ------------------------------- головні виклики ------------------------------------
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for tile, name in IMAGES:
        process(tile, name, summary)
    plot_summary(summary, os.path.join(OUT_DIR, 'summary_metrics.png'))
