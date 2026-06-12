import numpy as np


def _fast_confusion_matrix(y_true, y_pred, num_classes):
    mask = (y_true >= 0) & (y_true < num_classes) & (y_pred >= 0) & (y_pred < num_classes)
    hist = np.bincount(num_classes * y_true[mask].astype(int) + y_pred[mask].astype(int), minlength=num_classes ** 2)
    hist = hist.reshape(num_classes, num_classes)
    return hist


def iou_per_class(y_true, y_pred, num_classes):
    hist = _fast_confusion_matrix(y_true.flatten(), y_pred.flatten(), num_classes)
    intersection = np.diag(hist)
    union = hist.sum(axis=1) + hist.sum(axis=0) - intersection
    iou = intersection / (union + 1e-10)
    return iou


def mean_iou(y_true, y_pred, num_classes, ignore_index=None):
    iou = iou_per_class(y_true, y_pred, num_classes)
    if ignore_index is not None:
        iou = np.delete(iou, ignore_index)
    return float(np.nanmean(iou))


def precision_recall_f1(y_true, y_pred, num_classes):
    hist = _fast_confusion_matrix(y_true.flatten(), y_pred.flatten(), num_classes)
    tp = np.diag(hist).astype(float)
    fp = hist.sum(axis=0) - tp
    fn = hist.sum(axis=1) - tp

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    return precision, recall, f1


def pixel_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    valid = y_true >= 0
    return float((y_true[valid] == y_pred[valid]).sum() / max(valid.sum(), 1))


def metrics_from_confusion_matrix(hist):
    tp = np.diag(hist).astype(float)
    fp = hist.sum(axis=0) - tp
    fn = hist.sum(axis=1) - tp
    union = hist.sum(axis=1) + hist.sum(axis=0) - tp
    iou = tp / (union + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)
    accuracy = tp.sum() / (hist.sum() + 1e-10)
    return {
        "pixel_accuracy": float(accuracy),
        "iou": iou,
        "miou": float(np.nanmean(iou)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": float(np.nanmean(f1)),
    }


def update_confusion_matrix(hist, y_true, y_pred, num_classes):
    hist += _fast_confusion_matrix(np.asarray(y_true).flatten(), np.asarray(y_pred).flatten(), num_classes)
    return hist
