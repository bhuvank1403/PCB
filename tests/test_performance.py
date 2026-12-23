import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from optical_scale import measure
from pcb_camera import CameraConfig, CameraUnavailable, ContinuousCamera, inspect_camera
from pcb_inference_engine import letterbox
from pcb_quality import compute_quality_metrics
from pcb_storage import ArchiveWriter, InspectionStore


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = InspectionStore(self.root/"db")
        self.im = np.random.default_rng(42).integers(0,256,(65,97,3),dtype=np.uint8)

    def test_quality(self):
        for im in (self.im, self.im[:60,:90], np.zeros_like(self.im), 255*np.ones_like(self.im)):
            g = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            reference = [cv2.Laplacian(g,6).var(), np.mean(cv2.Sobel(g,5,1,0)**2+cv2.Sobel(g,5,0,1)**2),
                         g.mean(),g.std(),100*(g<=10).mean(),100*(g>=245).mean(),
                         np.median(abs(g.astype(float)-cv2.medianBlur(g,3))), np.diff(np.percentile(g,[5,95]))[0]]
            np.testing.assert_allclose(list(compute_quality_metrics(im)[0].values()),reference,atol=1e-9,rtol=0)

    def test_optics(self):
        data = measure(self.im, (50,30), (5,3), .2)
        self.assertEqual(data["pixels_per_mm_xy"], [10,10])
        with self.assertRaises(ValueError):
            measure(self.im,(0,1),(1,1),.1)

    def test_retention(self):
        for policy, count in (("both",2), ("original",1), ("metadata",0)):
            store = InspectionStore(self.root/policy/"db",retention=policy,compression=0)
            key = store.save_inspection({},self.im,self.im)
            self.assertEqual(len(list(store.artifacts_dir.glob("*/*.png"))),count)
            if count:
                buf = store.get_image_bytes(key,"original")
                np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(buf,np.uint8),1),self.im)
        with self.assertRaises(ValueError):
            InspectionStore(self.root/"other",retention="erase")

    def test_backpressure_and_flush(self):
        gate = threading.Event()
        store = Mock()
        store.save_inspection.side_effect = lambda *a: gate.wait(3)
        writer = ArchiveWriter(store,1)
        first = writer.submit({},None,None)
        second = threading.Thread(target=writer.submit,args=({},None,None))
        second.start()
        try:
            self.assertEqual(writer.status()["storage_state"],"pending")
            self.assertTrue(second.is_alive())
        finally:
            gate.set()
            second.join()
            writer.close()
        self.assertTrue(first.result())
        self.assertEqual((writer.completed,writer.peak,writer.pending),(2,1,0))
        with self.assertRaises(RuntimeError):
            writer.submit({},None,None)

    def test_existing_artifact_protected(self):
        existing = self.store.orig_dir/"same.png"
        existing.write_bytes(b"history")
        with patch("pcb_storage.uuid.uuid4") as uid:
            uid.return_value.hex = "same"
            with self.assertRaises(FileExistsError):
                self.store.save_inspection({}, self.im, self.im)
        self.assertEqual(existing.read_bytes(), b"history")
        self.assertEqual(self.store.analytics()["inspection_count"],0)

    def test_failure(self):
        writer = ArchiveWriter(self.store,2)
        with patch("pcb_storage.os.fsync",side_effect=OSError("disk failure")):
            future = writer.submit({},self.im,self.im)
            with self.assertRaises(OSError):
                future.result()
            with self.assertRaises(RuntimeError):
                writer.close()
        self.assertEqual(writer.status()["storage_state"],"failed")
        self.assertEqual(self.store.analytics()["inspection_count"],0)
        self.assertFalse(list(self.store.artifacts_dir.glob("*/*.png")))

    def test_csi(self):
        device, svc = Mock(), Mock()
        device.camera_controls = {"AeEnable","ExposureTime","AfMode","LensPosition","ColourGains","AwbEnable"}
        device.capture_array.return_value = self.im
        svc.inspect_image.return_value = ({"timings_ms":{}},None)
        cfg = CameraConfig(backend="csi",focus=2,exposure=1200,colour_gains=[1,2])
        result,frame,_,_ = inspect_camera(svc,cfg,lambda i:device)
        self.assertIs(frame,self.im)
        self.assertIn("timestamp_utc",result)
        self.assertEqual(device.set_controls.call_args.args[0]["ExposureTime"],1200)
        device.stop.assert_called_once()
        device.close.assert_called_once()
        self.im[:] = (10,20,30)
        np.testing.assert_allclose(letterbox(self.im,800)[0][0,:,400,400],np.array([30,20,10])/255)

    def test_unavailable(self):
        with self.assertRaises(ValueError):
            CameraConfig(backend="other")
        with self.assertRaises(CameraUnavailable):
            inspect_camera(Mock(),CameraConfig(backend="csi"),Mock(side_effect=ImportError("missing")))

    def test_continuous(self):
        device, svc = Mock(), Mock()
        def read():
            time.sleep(.003)
            return True,self.im
        def inspect(*args,**kwargs):
            time.sleep(.02)
            return {"state":"REVIEW_REQUIRED","timings_ms":{}}, self.im
        device.read.side_effect = read
        svc.inspect_image.side_effect = inspect
        stream = ContinuousCamera(svc,CameraConfig(),self.store,2,lambda i:device)
        stream.start()
        try:
            deadline = time.monotonic()+3
            while stream.writer.completed < 2 and time.monotonic()<deadline:
                time.sleep(.01)
        finally:
            stream.stop()
        s = stream.status()
        self.assertFalse(s["running"])
        self.assertIsNone(s["error"])
        self.assertGreater(s["dropped"],0)
        self.assertEqual(s["captured"],s["dropped"]+s["completed"])
        self.assertGreater(s["completed_fps"],0)
        self.assertEqual(s["completed"],self.store.analytics()["inspection_count"])
        device.release.assert_called_once()
