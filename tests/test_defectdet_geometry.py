"""Independent geometry fixtures for the frozen six-class engine."""
import unittest

import numpy as np

from domain_adaptation_results.defectdet_baseline.run_baseline import predict
from pcb_inference_engine import decode_predictions, letterbox


def decode_fixture(image, source_box):
    tensor, (sx,sy), px,py=letterbox(image,800)
    x1,y1,x2,y2=source_box
    net_box=np.array([sx*x1+px,sy*y1+py,sx*x2+px,sy*y2+py])
    a,b,c,d=net_box
    output=np.zeros((1,10,1),dtype=np.float32)
    output[0,:4,0]=[(a+c)/2,(b+d)/2,c-a,d-b]
    output[0,7,0]=.875
    boxes=decode_predictions(output,image.shape,(sx,sy),px,py)
    return tensor,boxes


class GeometryCrossCheck(unittest.TestCase):
    def test_rectangular_letterbox_round_trip_with_odd_padding(self):
        for h,w in [(713,1217),(1217,713),(765,1217)]:
            with self.subTest(image=(h,w)):
                image=np.zeros((h,w,3),np.uint8)
                image[:]=[13,81,201]
                box=[1.25,2.75,w-.25,h-.75]
                tensor, recovered=decode_fixture(image,box)
                self.assertEqual(tensor.shape,(1,3,800,800))
                np.testing.assert_allclose(tensor[0,:,400,400],[201/255,81/255,13/255],atol=1e-7)
                np.testing.assert_allclose(recovered[0,:4],box,atol=.0003,rtol=0)
                self.assertEqual(recovered[0,4:].tolist(),[.875,3])

    def test_two_axis_terminal_tiles_restore_and_merge_global_coordinates(self):
        # 1517 wide and 1443 high produce exact terminal origins of 717 and 643.
        image=np.zeros((1443,1517,3),np.uint8)
        origins=[(0,0),(600,0),(717,0),(0,600),(600,600),(717,600),
                 (0,643),(600,643),(717,643)]
        for index,(x,y) in enumerate(origins,1):
            image[y,x,0]=index
        target=np.array([730,665,765,700],dtype=np.float32)

        class Engine:
            def predict(self, tile):
                marker=int(tile[0,0,0])
                x,y=origins[marker-1]
                rows=[]
                if x<=target[0] and y<=target[1] and x+800>=target[2] and y+800>=target[3]:
                    local=target-[x,y,x,y]
                    rows.append([*local,.80+marker/100,3])
                if (x,y)==(717,643):
                    rows.append([775,760,799,799,.92,1])
                return np.array(rows,dtype=np.float32).reshape(-1,6),dict(inference_ms=0,preprocess_ms=0)

        detected,timing=predict(Engine(),image,"C1",True)
        self.assertEqual(timing["tiles"],9)
        self.assertEqual(len(detected),2)
        by_class={b["class_id"]:b for b in detected}
        np.testing.assert_array_equal(by_class[3]["bbox"],target)
        self.assertAlmostEqual(by_class[3]["score"],.89,places=6)
        self.assertEqual(by_class[1]["bbox"],[1492,1403,1516,1442])


if __name__=="__main__":
    unittest.main()
