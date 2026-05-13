import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from pathlib import Path

# convert string to integer
def atoi(s):
    n = 0
    for i in s:
        n = n*10 + ord(i) - ord("0")
    return n

# project paths (relative to this file, not current working directory)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
CSV_PATH = BASE_DIR / "fer2013.csv"

# making folders
outer_names = ["test", "train"]
inner_names = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
for outer_name in outer_names:
    for inner_name in inner_names:
        (DATA_DIR / outer_name / inner_name).mkdir(parents=True, exist_ok=True)

# to keep count of each category
angry = 0
disgusted = 0
fearful = 0
happy = 0
sad = 0
surprised = 0
neutral = 0
angry_test = 0
disgusted_test = 0
fearful_test = 0
happy_test = 0
sad_test = 0
surprised_test = 0
neutral_test = 0

df = pd.read_csv(CSV_PATH)
mat = np.zeros((48, 48), dtype=np.uint8)
print("Saving images...")

# read the csv file line by line
for i in tqdm(range(len(df))):
    txt = df['pixels'][i]
    words = txt.split()
    
    # the image size is 48x48
    for j in range(2304):
        xind = j // 48
        yind = j % 48
        mat[xind][yind] = atoi(words[j])

    img = Image.fromarray(mat)

    # train
    if i < 28709:
        if df['emotion'][i] == 0:
            img.save(TRAIN_DIR / "angry" / f"im{angry}.png")
            angry += 1
        elif df['emotion'][i] == 1:
            img.save(TRAIN_DIR / "disgusted" / f"im{disgusted}.png")
            disgusted += 1
        elif df['emotion'][i] == 2:
            img.save(TRAIN_DIR / "fearful" / f"im{fearful}.png")
            fearful += 1
        elif df['emotion'][i] == 3:
            img.save(TRAIN_DIR / "happy" / f"im{happy}.png")
            happy += 1
        elif df['emotion'][i] == 4:
            img.save(TRAIN_DIR / "sad" / f"im{sad}.png")
            sad += 1
        elif df['emotion'][i] == 5:
            img.save(TRAIN_DIR / "surprised" / f"im{surprised}.png")
            surprised += 1
        elif df['emotion'][i] == 6:
            img.save(TRAIN_DIR / "neutral" / f"im{neutral}.png")
            neutral += 1

    # test
    else:
        if df['emotion'][i] == 0:
            img.save(TEST_DIR / "angry" / f"im{angry_test}.png")
            angry_test += 1
        elif df['emotion'][i] == 1:
            img.save(TEST_DIR / "disgusted" / f"im{disgusted_test}.png")
            disgusted_test += 1
        elif df['emotion'][i] == 2:
            img.save(TEST_DIR / "fearful" / f"im{fearful_test}.png")
            fearful_test += 1
        elif df['emotion'][i] == 3:
            img.save(TEST_DIR / "happy" / f"im{happy_test}.png")
            happy_test += 1
        elif df['emotion'][i] == 4:
            img.save(TEST_DIR / "sad" / f"im{sad_test}.png")
            sad_test += 1
        elif df['emotion'][i] == 5:
            img.save(TEST_DIR / "surprised" / f"im{surprised_test}.png")
            surprised_test += 1
        elif df['emotion'][i] == 6:
            img.save(TEST_DIR / "neutral" / f"im{neutral_test}.png")
            neutral_test += 1

print("Done!")