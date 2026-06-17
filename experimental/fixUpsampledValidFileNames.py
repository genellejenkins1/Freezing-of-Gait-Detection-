import os
import re

# Path to your upsampled validation directory
VALID_ROOT = "/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages_Upsampled/valid"

renamed = 0
pattern = re.compile(r"^(.*)_\d{4}\.png$")  # matches filenames ending in _XXXX.png

for root, _, files in os.walk(VALID_ROOT):
    for filename in files:
        if filename.endswith(".png"):
            match = pattern.match(filename)
            if match:
                new_filename = match.group(1) + ".png"
                src = os.path.join(root, filename)
                dst = os.path.join(root, new_filename)
                os.rename(src, dst)
                renamed += 1

print(f"✅ Renamed {renamed} files by removing trailing _XXXX from filename.")
