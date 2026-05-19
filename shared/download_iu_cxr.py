import os
import urllib.request
import tarfile
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url, output_path):
    with DownloadProgressBar(unit='B', unit_scale=True,
                             miniters=1, desc=url.split('/')[-1]) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)

def main():
    base_dir = "/Users/sayan/Desktop/thesis/data/iu-cxr"
    os.makedirs(base_dir, exist_ok=True)

    # URLs for the Indiana University Chest X-Ray dataset (NIH OpenI)
    files = {
        "reports": {
            "url": "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz",
            "filename": "NLMCXR_reports.tgz",
            "extract_to": "reports"
        },
        "images": {
            "url": "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz",
            "filename": "NLMCXR_png.tgz",
            "extract_to": "images"
        }
    }

    for name, info in files.items():
        archive_path = os.path.join(base_dir, info["filename"])
        extract_path = os.path.join(base_dir, info["extract_to"])
        
        if not os.path.exists(archive_path):
            print(f"Downloading {name}...")
            try:
                download_url(info["url"], archive_path)
            except Exception as e:
                print(f"Failed to download {name} from {info['url']}. Error: {e}")
                continue
        else:
            print(f"{info['filename']} already downloaded.")

        if not os.path.exists(extract_path):
            print(f"Extracting {name} to {extract_path}...")
            os.makedirs(extract_path, exist_ok=True)
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=extract_path)
            print(f"Extraction of {name} completed.")
        else:
            print(f"{name} already extracted.")

if __name__ == "__main__":
    main()
