"""Download a couple of sample images into ./samples (needs internet)."""
import os
import urllib.request

SAMPLES = {
    "bus.jpg": "https://ultralytics.com/images/bus.jpg",
    "zidane.jpg": "https://ultralytics.com/images/zidane.jpg",
}

os.makedirs("samples", exist_ok=True)
for name, url in SAMPLES.items():
    dest = os.path.join("samples", name)
    if not os.path.exists(dest):
        print("Downloading", name)
        urllib.request.urlretrieve(url, dest)
print("Done. Put your own traffic / crowd videos in the samples/ folder too.")
