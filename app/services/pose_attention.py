"""Rough attention estimate from head pose (COCO keypoints).

It only sees where a head points, not what a child is thinking about.
"""

from __future__ import annotations

CONF = 0.5


def score_pose(kpts, front: str = "camera", mode: str = "lesson") -> float | None:
    """kpts: 17x3 (x, y, confidence). front: camera | back (camera is behind the students) | left | right.

    Returns 0-100, or None when the head cannot be judged.
    """
    if kpts is None:
        return None
    nose, leye, reye, lear, rear, lsh, rsh = [tuple(map(float, k)) for k in kpts[:7]]
    seen = lambda p: p[2] >= CONF
    if not (seen(lsh) or seen(rsh)):
        return None
    if front == "back":
        if not seen(nose):
            return 90.0
        profile = not (seen(leye) and seen(reye) and seen(lear) and seen(rear))
        return 50.0 if profile else 25.0
    if not seen(nose):
        # Shoulders and an ear but no face: turned away from the camera.
        return 20.0 if (seen(lear) or seen(rear)) else None

    # yaw: -1..1, negative = nose points to the image's left
    if seen(leye) and seen(reye):
        eye_gap = max(abs(leye[0] - reye[0]), 1.0)
        yaw = max(-1.0, min(1.0, (nose[0] - (leye[0] + reye[0]) / 2) / eye_gap))
    elif seen(leye) or seen(reye):
        eye = leye if seen(leye) else reye
        yaw = 1.0 if nose[0] > eye[0] else -1.0
    else:
        return None

    if front == "camera":
        turn = abs(yaw)
    else:
        turn = max(0.0, 0.5 - yaw * (-1.0 if front == "left" else 1.0))

    score = 90.0 if turn < 0.3 else 60.0 if turn < 0.65 else 30.0

    # Head down: nose has dropped close to the shoulder line.
    if seen(lsh) and seen(rsh):
        width = max(abs(lsh[0] - rsh[0]), 1.0)
        if ((lsh[1] + rsh[1]) / 2 - nose[1]) / width < 0.25:
            # Exam: head down is desk work. Lesson: notes or slacking, can't tell.
            return 85.0 if mode == "exam" else min(score, 35.0)
    return score