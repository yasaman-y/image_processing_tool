import os
from utils import *

path = "/home/yasaman/Documents/project/pouria_project/magezin/mag_git/youth-magazine/frontend/public/nav"
output_dir = "data/edited"

os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(path):
    if file.endswith((".png", ".jpg", ".jpeg", ".webp")):
        output_file = os.path.join(output_dir, file)
        print(file)
        compress_image(
            os.path.join(path, file),
            output_file,
            max_side=NAV_ICON_SIZE,
            quality=80,
            square=True,
        )
        print()
