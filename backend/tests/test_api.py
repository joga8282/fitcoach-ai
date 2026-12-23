import unittest
from fastapi.testclient import TestClient

from app.main import app


def _standing_keypoints():
    return [
        {"name": "left_shoulder", "x": 0.42, "y": 0.20, "score": 0.99},
        {"name": "right_shoulder", "x": 0.58, "y": 0.20, "score": 0.99},
        {"name": "left_hip", "x": 0.43, "y": 0.50, "score": 0.99},
        {"name": "right_hip", "x": 0.57, "y": 0.50, "score": 0.99},
        {"name": "left_knee", "x": 0.43, "y": 0.72, "score": 0.99},
        {"name": "right_knee", "x": 0.57, "y": 0.72, "score": 0.99},
        {"name": "left_ankle", "x": 0.43, "y": 0.92, "score": 0.99},
        {"name": "right_ankle", "x": 0.57, "y": 0.92, "score": 0.99},
    ]


def _squat_bottom_good_keypoints():
    # Side-like flexion where hip drops near knee level and knee bends ~90 deg
    return [
        {"name": "left_shoulder", "x": 0.46, "y": 0.34, "score": 0.99},
        {"name": "right_shoulder", "x": 0.60, "y": 0.34, "score": 0.99},
        {"name": "left_hip", "x": 0.40, "y": 0.62, "score": 0.99},
        {"name": "right_hip", "x": 0.54, "y": 0.62, "score": 0.99},
        {"name": "left_knee", "x": 0.56, "y": 0.64, "score": 0.99},
        {"name": "right_knee", "x": 0.70, "y": 0.64, "score": 0.99},
        {"name": "left_ankle", "x": 0.56, "y": 0.90, "score": 0.99},
        {"name": "right_ankle", "x": 0.70, "y": 0.90, "score": 0.99},
    ]


def _squat_bottom_valgus_keypoints():
    # Knees cave inward (narrower than hip width)
    return [
        {"name": "left_shoulder", "x": 0.42, "y": 0.34, "score": 0.99},
        {"name": "right_shoulder", "x": 0.58, "y": 0.34, "score": 0.99},
        {"name": "left_hip", "x": 0.40, "y": 0.62, "score": 0.99},
        {"name": "right_hip", "x": 0.60, "y": 0.62, "score": 0.99},
        {"name": "left_knee", "x": 0.47, "y": 0.65, "score": 0.99},
        {"name": "right_knee", "x": 0.53, "y": 0.65, "score": 0.99},
        {"name": "left_ankle", "x": 0.40, "y": 0.90, "score": 0.99},
        {"name": "right_ankle", "x": 0.60, "y": 0.90, "score": 0.99},
    ]


class FitCoachAPITest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_metrics(self) -> None:
        index_res = self.client.get("/")
        self.assertEqual(index_res.status_code, 200)
        self.assertIn("FitCoach", index_res.text)

        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "ok")

        model_res = self.client.get("/api/v1/mlops/models/active")
        self.assertEqual(model_res.status_code, 200)
        self.assertIn(model_res.json()["engine"], ("onnx", "rule_fallback"))

        metrics_res = self.client.get("/metrics")
        self.assertEqual(metrics_res.status_code, 200)
        self.assertIn("fitcoach_frames_analyzed_total", metrics_res.text)

    def test_session_lifecycle_and_websocket_rep_counting(self) -> None:
        create_res = self.client.post(
            "/api/v1/sessions", json={"user_id": "tester", "exercise": "squat"}
        )
        self.assertEqual(create_res.status_code, 200)
        session_id = create_res.json()["session_id"]

        with self.client.websocket_connect(f"/ws/v1/analyze/{session_id}") as ws:
            # Frame 1: standing
            ws.send_json({"frame_index": 1, "exercise": "squat", "keypoints": _standing_keypoints()})
            fb1 = ws.receive_json()
            self.assertEqual(fb1["phase"], "standing")
            self.assertEqual(fb1["rep_count"], 0)
            self.assertTrue(fb1["is_correct"])

            # Frame 2: bottom good squat
            ws.send_json(
                {"frame_index": 2, "exercise": "squat", "keypoints": _squat_bottom_good_keypoints()}
            )
            fb2 = ws.receive_json()
            self.assertEqual(fb2["phase"], "bottom")
            self.assertEqual(fb2["rep_count"], 0)

            # Frame 3: standing back up -> rep_count increments to 1
            ws.send_json({"frame_index": 3, "exercise": "squat", "keypoints": _standing_keypoints()})
            fb3 = ws.receive_json()
            self.assertEqual(fb3["phase"], "standing")
            self.assertEqual(fb3["rep_count"], 1)

            # Frame 4: knee valgus error detection
            ws.send_json(
                {"frame_index": 4, "exercise": "squat", "keypoints": _squat_bottom_valgus_keypoints()}
            )
            fb4 = ws.receive_json()
            self.assertFalse(fb4["is_correct"])
            error_codes = [e["code"] for e in fb4["errors"]]
            self.assertIn("KNEE_VALGUS", error_codes)

        # Verify session report aggregates frames, reps, and error counts
        report_res = self.client.get(f"/api/v1/sessions/{session_id}/report")
        self.assertEqual(report_res.status_code, 200)
        report = report_res.json()
        self.assertEqual(report["total_frames"], 4)
        self.assertEqual(report["rep_count"], 1)
        self.assertGreaterEqual(report["error_counts"].get("KNEE_VALGUS", 0), 1)

    def test_multi_exercise_models_loaded_and_routing(self) -> None:
        for ex in ("squat", "pushup", "lunge"):
            res = self.client.get(f"/api/v1/mlops/models/active?exercise={ex}")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertIn(body["engine"], ("onnx", "rule_fallback"))
            if body.get("loaded"):
                self.assertEqual(body["engine"], "onnx")
                self.assertEqual(body["exercise"], ex)

        # Verify pushup elbow-angle rep counting via WebSocket
        create_res = self.client.post(
            "/api/v1/sessions", json={"user_id": "tester", "exercise": "pushup"}
        )
        sid = create_res.json()["session_id"]
        top_pushup = [
            {"name": "left_shoulder", "x": 0.30, "y": 0.44, "score": 0.99},
            {"name": "right_shoulder", "x": 0.31, "y": 0.45, "score": 0.99},
            {"name": "left_elbow", "x": 0.30, "y": 0.61, "score": 0.99},
            {"name": "right_elbow", "x": 0.31, "y": 0.62, "score": 0.99},
            {"name": "left_wrist", "x": 0.30, "y": 0.78, "score": 0.99},
            {"name": "right_wrist", "x": 0.31, "y": 0.78, "score": 0.99},
            {"name": "left_hip", "x": 0.54, "y": 0.56, "score": 0.99},
            {"name": "right_hip", "x": 0.55, "y": 0.57, "score": 0.99},
            {"name": "left_ankle", "x": 0.84, "y": 0.76, "score": 0.99},
            {"name": "right_ankle", "x": 0.85, "y": 0.76, "score": 0.99},
        ]
        bottom_pushup = [
            {"name": "left_shoulder", "x": 0.30, "y": 0.60, "score": 0.99},
            {"name": "right_shoulder", "x": 0.31, "y": 0.61, "score": 0.99},
            {"name": "left_elbow", "x": 0.42, "y": 0.64, "score": 0.99},
            {"name": "right_elbow", "x": 0.43, "y": 0.65, "score": 0.99},
            {"name": "left_wrist", "x": 0.30, "y": 0.78, "score": 0.99},
            {"name": "right_wrist", "x": 0.31, "y": 0.78, "score": 0.99},
            {"name": "left_hip", "x": 0.54, "y": 0.64, "score": 0.99},
            {"name": "right_hip", "x": 0.55, "y": 0.65, "score": 0.99},
            {"name": "left_ankle", "x": 0.84, "y": 0.76, "score": 0.99},
            {"name": "right_ankle", "x": 0.85, "y": 0.76, "score": 0.99},
        ]
        with self.client.websocket_connect(f"/ws/v1/analyze/{sid}") as ws:
            ws.send_json({"frame_index": 1, "exercise": "pushup", "keypoints": top_pushup})
            fb1 = ws.receive_json()
            self.assertIn(fb1["engine"], ("onnx", "rule_fallback"))
            self.assertEqual(fb1["phase"], "standing")

            ws.send_json({"frame_index": 2, "exercise": "pushup", "keypoints": bottom_pushup})
            fb2 = ws.receive_json()
            self.assertEqual(fb2["phase"], "bottom")

            ws.send_json({"frame_index": 3, "exercise": "pushup", "keypoints": top_pushup})
            fb3 = ws.receive_json()
            self.assertEqual(fb3["rep_count"], 1)

    def test_video_upload_batch_timeline_and_dashboard_persistence(self) -> None:
        create_res = self.client.post(
            "/api/v1/sessions",
            json={"user_id": "video_tester", "exercise": "squat", "source": "video_upload"},
        )
        self.assertEqual(create_res.status_code, 200)
        sid = create_res.json()["session_id"]

        # Upload dummy mp4 bytes
        up_res = self.client.post(
            f"/api/v1/sessions/{sid}/video",
            files={"file": ("demo_squat.mp4", b"fake-mp4-binary-payload", "video/mp4")},
        )
        self.assertEqual(up_res.status_code, 200)
        self.assertEqual(up_res.json()["status"], "uploaded")

        # Run batch keypoint analysis & verify persisted timeline report
        batch_res = self.client.post(
            f"/api/v1/sessions/{sid}/analyze-batch",
            json={
                "exercise": "squat",
                "video_filename": up_res.json()["video_filename"],
                "frames": [
                    {"frame_index": 1, "timestamp_ms": 250, "keypoints": _standing_keypoints()},
                    {"frame_index": 2, "timestamp_ms": 500, "keypoints": _squat_bottom_good_keypoints()},
                    {"frame_index": 3, "timestamp_ms": 750, "keypoints": _standing_keypoints()},
                    {"frame_index": 4, "timestamp_ms": 1000, "keypoints": _squat_bottom_valgus_keypoints()},
                ],
            },
        )
        self.assertEqual(batch_res.status_code, 200)
        rep = batch_res.json()
        self.assertEqual(rep["source"], "video_upload")
        self.assertEqual(rep["total_frames"], 4)
        self.assertEqual(rep["rep_count"], 1)
        self.assertEqual(len(rep["timeline"]), 4)

        # Verify persisted session appears in history & dashboard summary
        hist_res = self.client.get("/api/v1/sessions?limit=10")
        self.assertEqual(hist_res.status_code, 200)
        ids = [item["session_id"] for item in hist_res.json()]
        self.assertIn(sid, ids)

        dash_res = self.client.get("/api/v1/dashboard/summary")
        self.assertEqual(dash_res.status_code, 200)
        self.assertGreaterEqual(dash_res.json()["total_sessions"], 1)

    def test_clean_16_9_webcam_squat_has_no_false_alarm(self) -> None:
        create_res = self.client.post(
            "/api/v1/sessions", json={"user_id": "cam_tester", "exercise": "squat"}
        )
        sid = create_res.json()["session_id"]

        # Clean 16:9 webcam squat bottom (good knees aligned over ankles, upright spine)
        clean_bottom_16_9 = [
            {"name": "nose", "x": 0.50, "y": 0.27, "score": 0.99},
            {"name": "left_ear", "x": 0.48, "y": 0.27, "score": 0.99},
            {"name": "right_ear", "x": 0.52, "y": 0.27, "score": 0.99},
            {"name": "left_shoulder", "x": 0.44, "y": 0.36, "score": 0.99},
            {"name": "right_shoulder", "x": 0.56, "y": 0.36, "score": 0.99},
            {"name": "left_hip", "x": 0.45, "y": 0.62, "score": 0.99},
            {"name": "right_hip", "x": 0.55, "y": 0.62, "score": 0.99},
            {"name": "left_knee", "x": 0.43, "y": 0.65, "score": 0.99},
            {"name": "right_knee", "x": 0.57, "y": 0.65, "score": 0.99},
            {"name": "left_ankle", "x": 0.43, "y": 0.88, "score": 0.99},
            {"name": "right_ankle", "x": 0.57, "y": 0.88, "score": 0.99},
            {"name": "left_foot", "x": 0.42, "y": 0.91, "score": 0.99},
            {"name": "right_foot", "x": 0.58, "y": 0.91, "score": 0.99},
        ]
        with self.client.websocket_connect(f"/ws/v1/analyze/{sid}") as ws:
            for i in range(1, 6):
                ws.send_json(
                    {
                        "frame_index": i,
                        "exercise": "squat",
                        "aspect_ratio": 16.0 / 9.0,
                        "keypoints": clean_bottom_16_9,
                    }
                )
                fb = ws.receive_json()
            self.assertTrue(fb["is_correct"], f"Unexpected false-positive errors: {fb['errors']}")
            self.assertEqual(fb["errors"], [])


if __name__ == "__main__":
    unittest.main()
