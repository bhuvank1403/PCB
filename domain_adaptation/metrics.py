"""Common-class, score-ranked object detection metrics."""
import numpy as np

from pcb_inference_engine import calculate_iou


def match(truth, predictions, threshold, ignored=()):
    """Match one image and one class. Return detection outcomes and missed objects."""
    used = set()
    outcomes = []
    for pred_index, pred in sorted(enumerate(predictions), key=lambda item: -item[1]["score"]):
        remaining = [i for i in range(len(truth)) if i not in used]
        if remaining:
            ious = calculate_iou(np.asarray(pred["bbox"]), np.asarray([truth[i]["bbox"] for i in remaining]))
            best = int(np.argmax(ious))
            if ious[best] >= threshold:
                used.add(remaining[best])
                outcomes.append((pred_index, "tp"))
                continue
        x1, y1, x2, y2 = pred["bbox"]
        area = (x2 - x1) * (y2 - y1)
        for region in ignored:
            a, b, c, d = region["bbox"]
            overlap = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
            if overlap >= 0.5 * area:
                break
        else:
            outcomes.append((pred_index, "fp"))
    return outcomes, [i for i in range(len(truth)) if i not in used]


def average_precision(rows, support):
    if not support:
        return None
    ranked = sorted(rows, key=lambda row: -row[0])
    if not ranked:
        return 0.0
    hits = np.cumsum([row[1] == "tp" for row in ranked])
    precision = hits / np.arange(1, len(hits) + 1)
    recall = hits / support
    return float(np.mean([max(precision[recall >= level], default=0.0)
                          for level in np.linspace(0, 1, 101)]))


def operating_point(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / max(1, 2 * tp + fp + fn),
                f2=5 * tp / max(1, 5 * tp + fp + 4 * fn))


def evaluate(records, classes, confidence=0.25):
    by_class = {}
    failures = []
    negative_fp = {r["id"]: 0 for r in records if r["status"] == "verified_negative"}
    for class_id in classes:
        image_data = [(r, [b for b in r["boxes"] if b["class_id"] == class_id and not b.get("ignore")],
                       [p for p in r["predictions"] if p["class_id"] == class_id],
                       [b for b in r["boxes"] if b["class_id"] is None
                        or (b["class_id"] == class_id and b.get("ignore"))])
                      for r in records]
        support = sum(len(gt) for _, gt, _, _ in image_data)
        aps = []
        for iou in np.linspace(0.5, 0.95, 10):
            rows = []
            for _, gt, pred, ignored in image_data:
                matches, _ = match(gt, pred, iou, ignored)
                rows.extend((pred[i]["score"], status) for i, status in matches)
            aps.append(average_precision(rows, support))
        tp = fp = fn = 0
        for record, gt, pred, ignored in image_data:
            fixed = [p for p in pred if p["score"] > confidence]
            matches, missed = match(gt, fixed, 0.5, ignored)
            for i, outcome in matches:
                if outcome == "tp":
                    tp += 1
                else:
                    fp += 1
                    if record["id"] in negative_fp:
                        negative_fp[record["id"]] += 1
                    failures.append(dict(image_id=record["id"], kind="fp", **fixed[i]))
            for i in missed:
                fn += 1
                failures.append(dict(image_id=record["id"], kind="fn", **gt[i]))
        by_class[class_id] = dict(**operating_point(tp, fp, fn), support=support, ap50=aps[0],
                                  ap50_95=float(np.mean(aps)) if support else None)
    result = operating_point(*(sum(m[key] for m in by_class.values()) for key in ("tp", "fp", "fn")))
    for metric in ("ap50", "ap50_95"):
        values = [m[metric] for m in by_class.values() if m[metric] is not None]
        result["m" + metric] = float(np.mean(values)) if values else None
    board_fp = {}
    for r in records:
        board_id = r.get("board_id")
        if board_id and r["id"] in negative_fp:
            board_fp[board_id] = board_fp.get(board_id, 0) + negative_fp[r["id"]]
    result.update(images=len(records), false_alarms_per_image=result["fp"] / len(records),
                  verified_negative_images=len(negative_fp),
                  negative_false_alarms_per_image=sum(negative_fp.values()) / len(negative_fp) if negative_fp else None,
                  negative_images_flagged=sum(v > 0 for v in negative_fp.values()),
                  identified_negative_boards=len(board_fp),
                  negative_boards_flagged=sum(v > 0 for v in board_fp.values()) if board_fp else None,
                  false_alarm_board_rate=sum(v > 0 for v in board_fp.values()) / len(board_fp) if board_fp else None,
                  per_class=by_class)
    return result, failures
