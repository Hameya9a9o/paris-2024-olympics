"""Download the Kaggle dataset into data/ (public dataset, no account needed)."""
import io
import urllib.request
import zipfile

from olympics.data import DATA_DIR, FILES, KAGGLE_ID, load


def download(folder=DATA_DIR):
    url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_ID}"
    print("Downloading", url, flush=True)
    blob = urllib.request.urlopen(url, timeout=120).read()
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {f"{f}.csv" for f in FILES}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for n in z.namelist():
            name = n.rsplit("/", 1)[-1]
            if name in wanted and "results/" not in n:
                (folder / name).write_bytes(z.read(n))


if __name__ == "__main__":
    download()
    d = load()
    print(f"OK: {len(d.athletes)} athletes, {len(d.medals)} medals, {len(d.schedules)} sessions")
