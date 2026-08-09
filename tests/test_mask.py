import numpy as np
from src.detector import Detection
from src.mask_generator import make_mask
from src.tracker import DetectionTrack

def test_mask_is_limited_to_box():
    image=np.zeros((100,100,3),np.uint8); image[20:30,10:50]=255
    mask=make_mask(image,Detection(10,20,50,30,1),2)
    assert mask.shape==(100,100)
    assert mask[25,25]>0 and mask[80,80]==0

def test_dynamic_track_interpolates_position_and_orientation():
    track=DetectionTrack([(0,[Detection(10,10,90,30,1,0)]),(100,[Detection(40,20,60,100,1,100)])])
    box=track.boxes_at(50)[0]
    assert (box.x1,box.y1,box.x2,box.y2)==(25,15,75,65)
