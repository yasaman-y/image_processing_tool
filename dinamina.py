import os
from utils import *

path = "/home/yasaman/Documents/project/pouria_project/magezin/mag_git/youth-magazine/frontend/public/nav/"
output_dir = "data/edited"

os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(path):
    if file.endswith((".png", ".jpg", ".jpeg", ".webp")):
        output_file = os.path.join(output_dir, file)
        print(file)
        #nav icones
        # compress_image(
        #     os.path.join(path, file),
        #     output_file,
        #     max_side=NAV_ICON_SIZE,
        #     quality=80,
        #     square=True,
        # )

        #logo
        # compress_image(
        #     os.path.join(path, file),
        #     output_file,
        #     max_side=512,
        #     square=True,
        # )

        #icon
        compress_image(
            os.path.join(path, file),
            output_file,
            max_side=256,   # file size (CSS still scales it)
            quality=80,     # used only for .webp / .jpg
            square=True,    # keep every icon the same box
        )

        # #emoji  — on screen ~22–72px; file stays 128px for retina
        # compress_image(
        #     os.path.join(path, file),
        #     output_file,
        #     max_side=128,
        #     quality=80,
        #     square=True,
        # )
        print()
