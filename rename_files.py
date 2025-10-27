import glob
from pathlib import Path
import os


image_paths = glob.glob("cams_photos/cam0*/*.jpg")
labels_path = glob.glob("saved_folder/cam0*/*.txt")

for filename in image_paths + labels_path:
    original_path = Path(filename)
    new_path = original_path.with_name('__'.join(Path(filename).parts[-2:]))
    print(original_path, ' -> ', new_path)

    os.rename(original_path, new_path)