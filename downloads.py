# downloads.py
import os, tarfile, urllib.request, zipfile
import os, ssl, tarfile, urllib.request, zipfile

# Отключаем проверку просроченных SSL-сертификатов
ssl._create_default_https_context = ssl._create_unverified_context

os.makedirs("data", exist_ok=True)

def hook(b, bs, total):
    if total > 0 and b % 2000 == 0:
        print(f"\r{b*bs/1e6:.0f}/{total/1e6:.0f} МБ", end="")

def get(url, dst):
    if os.path.exists(dst):
        print("уже есть:", dst); return
    print("качаю:", url)
    urllib.request.urlretrieve(url, dst, hook)
    print("\nготово:", dst)

# ЛР1: короткое видео с людьми/машинами (~5 МБ). Если 404 — сними 15 сек на телефон.
get("https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4",
    "video.mp4")

# ЛР2: вина (~100 КБ)
get("https://archive.ics.uci.edu/static/public/186/wine+quality.zip", "data/wine.zip")
with zipfile.ZipFile("data/wine.zip") as z:
    z.extractall("data/wine")

# ЛР3: CIFAR-10-C (~2.9 ГБ). Извлекаем только 3 нужных файла.
get("https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1", "data/CIFAR-10-C.tar")
wanted = {"gaussian_noise.npy", "motion_blur.npy", "labels.npy"}
with tarfile.open("data/CIFAR-10-C.tar") as t:
    for m in t:
        if os.path.basename(m.name) in wanted:
            t.extract(m, "data/cifar10c")
            print("извлечён", m.name)
print("ЛР3-данные готовы; data/CIFAR-10-C.tar можно удалить вручную")

# ЛР4: CelebA
try:
    import gdown
    gdown.download(id="0B7EVK8r0v71pZjFTYXZWM3FlRnM", output="data/img_align_celeba.zip")
except Exception as e:
    print("CelebA не скачалась:", e)
