import os
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

ROOT = HERE.parents[3]
sys.path.append(str(ROOT / "benchmark"))

import oracle_v2 as O # This will set up the path before src is imported
from src.utils.data_loader import load_nuscenes_lidar_all

H, W = 32, 1024 # 32 laser rings, 1024 angle stops

# This is to decide where the different points go
def project(points):
    '''Which pixel each point lands in'''
    row = points[:, 4].astype(np.int64) # laser ring index This tells us which of the 32 lasers hit the point
    angle = np.arctan2(points[:, 1], points[:, 0]) # Which direction it was in. tan inverse gives the angle, and the line stretches from 0 - 1023

    col = ((angle +np.pi) / (2 * np.pi) * W).astype(np.int64) % W
    return row, col

def make_img(points, protected):
    ''' The first half helps us visualise a picture with the different 
        layers, seeing the nearer one with better clarity
    '''
    row, col = project(points)
    dist = np.linalg.norm(points[:, :3], axis = 1) # tells us how far each point is
    order = np.argsort(-dist) # helps us list points from far to near, near ones are painted last and stay visible

    values= np.stack([dist, points[:, 0], points[:, 1], points[:, 2], points[:, 3], np.ones(len(points))]) # 6 points: dist, x, y, x, intensity and "is something here?"
    img = np.zeros((6, H, W), dtype = np.float32)
    img[:, row[order], col[order]] = values[:, order] # this helps us write the values into the pixels

    ''' This part of the function is a sort fo answer key, it tells us what 
        points are protected out of the pixels of the images we created. This 
        helps us reserve a pixel if any point in it is protected [VIP Like me]
        and empty pixels [blank questions] are marked 255 so they are skipped
        in training and scoring.
    '''
    label = np.zeros((H, W), dtype=np.uint8)
    np.maximum.at(label, (row, col), protected.astype(np.uint8))
    label[img[5] == 0] = 255
    shared = len(points) - int(img[5].sum()) #points hidden behind another (overlapping, intersection n)
    return img, label, shared

''' We now made a picture (painted it), converted them into pixels where if any two points share
    a pixel the nearer one is seen first as in a photo and pixels are protected if it is in the 
    protected region. This part repeats this process for every iteration, noting down which scene 
    came from waht frame so we can test the trained model (fcnn or mlp not decided yet) on the 
    helf out sets.
'''

def main():
    ''' This helps us load the points and labels, calls make_img keeps the results. 
        IN the end it saves everything to one file and prints two percentages. A sort 
        a panaroman picture and we make a matching coloring sheet with important things
        shaded in. The FCNN or MLP will learn to shade that sheet from the photo alone.
    '''

    images, labels, scenes, total, hidden = [], [], [], 0, 0

    for i, (lidar_path, label_path, scene) in enumerate(O.list_frames()):
        points = load_nuscenes_lidar_all(lidar_path)
        tiers = O.TIER_OF_CLASS[np.fromfile(label_path, dtype=np.uint8)]
        image, label, shared = make_img(points, np.isin(tiers, O.PRECISE))
        
        images.append(image)
        labels.append(label)
        scenes.append(scene)
        total += len(points)
        hidden += shared

        if (i + 1) % 50 == 0:
            print(f"{i + 1} frames done")

    images, labels = np.stack(images), np.stack(labels)
    np.savez_compressed(HERE / "range_images.npz", images = images, labels = labels, scene = np.array(scenes))

    print("images", images.shape)
    print(f"protected pixels: {100 * (labels == 1).sum() / (labels != 255).sum():.1f}%")
    print(f"points sharing a pixel: {100 * hidden / total:.1f}%")

if __name__ == "__main__":
    main()

        




