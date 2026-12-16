"""Train the HBD YOLO detector on a pipeline-processed LOD dataset with ultralytics-hbd (#44).

    PYTHONPATH=../ultralytics uv run python scripts/train_detector.py \\
        --data D:/datasets/LOD-det/c1/data.yaml --name detector-c1

The dataset comes from ``scripts/make_detection_data.py`` (16-bit PNG, BT.709
encoded). The project's own ``ultralytics`` (PyPI) reads 16-bit images as 8
bits, so training runs on the ultralytics-hbd fork, put ahead of the installed
package with ``PYTHONPATH``; the script refuses to start otherwise, and records
the fork's commit.

The recipe is IMP2026's (YOLO26n from scratch, 100 epochs, batch 32, 640,
patience 15, the optimizer left to Ultralytics) with the project's
augmentation decision: geometric only on train (horizontal flip, mosaic,
scale, ±5° rotation), no vertical flip, no HSV. The epoch is chosen on
``val`` and the best weights are evaluated once more on ``val``; ``test`` is
not touched. The val mAP at ``--screen-epoch`` is logged too, to check
whether the ablation's short trainings rank combinations like full ones.

One DataLoader worker by default; see ``scripts/train_segmenter.py`` for the
Windows commit limit behind it.

ROD (#103): ``--input linear`` or ``--input log`` trains on a dataset from
``scripts/make_rod_detection_data.py`` (square-root coded 16-bit PNG). The
trainer and validator decode it on the GPU and apply the fixed transform of
:func:`rmvaes.detector_input.detector_input`; the run logs ``val`` and, when
the dataset has ``data-day.yaml`` / ``data-night.yaml``, ``val-day`` and
``val-night``.

ROD with learnable preprocessing (#121): ``--pre fixed`` or ``--pre predict`` trains
on the four-plane dataset (``make_rod_detection_data.py --layout bayer``) with
:class:`rmvaes.preprocess.RodPreprocessor` attached as ``model.pre`` (needs the
fork's ``pre`` hook, #118): denoising, ``half_rgb`` and the tone curve train with
the detector and are saved in its weights. The detector itself is built for
three channels, the model's input stays four. Borders of mosaic, affine and
letterbox are filled with 0 (``pad_value``, #119) unless ``--pad-value`` says
otherwise: the default 114 gray is about 3.35M DN in this coding.

``--detector-size 960`` (#125) keeps loading and preprocessing at ``--imgsz``
and shrinks only the detector's input, inside the model after the
preprocessing (:func:`rmvaes.preprocess.fit_detector`): the noise stays as
recorded and the four runs see the same scaling. The validator maps the boxes
back to the loaded image. Lowering ``--imgsz`` instead would resample the Bayer
planes while loading.

``--aug noise-safe`` drops scale, translation and rotation so that training
images keep the sensor noise unchanged (see :data:`AUGMENTATIONS`); the default
``geometric`` is the recipe above.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import ultralytics
import yaml

from rmvaes.detector_input import TRANSFORMS
from rmvaes.experiment import start_run
from rmvaes.experiment.run import RUNS_DIR
from rmvaes.paths import REPO_ROOT

PRE_MODES = ("fixed", "predict")
"""``--pre`` choices: global parameters only, or with the parameter predictor (#121)."""

AUGMENTATIONS = {
    "geometric": {"degrees": 5.0, "scale": 0.5, "translate": 0.1},
    "noise-safe": {"degrees": 0.0, "scale": 0.0, "translate": 0.0},
}
"""``--aug`` choices, the geometric hyperparameters that differ between them.

Both flip horizontally and use mosaic, with no shear, perspective or HSV.
``geometric`` is the recipe of IMP2026 and #103 (scale, fractional translation,
±5° rotation). Those resample the image bilinearly, which averages neighbouring
pixels and lowers the noise variance to about 0.44 of the original on average.
``noise-safe`` (2026-12-17) keeps only whole-pixel shifts: mosaic places tiles
at integer offsets and the affine step becomes an integer translation, so every
pixel is copied unchanged and the denoiser trains on the noise it meets at test
time."""


def parse_args() -> argparse.Namespace:
    """Parse CLI options.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="用 ultralytics-hbd 在管線處理過的 LOD 上訓練 HBD 偵測器（#44）")
    parser.add_argument("--data", required=True, type=Path, help="scripts/make_detection_data.py 產生的 data.yaml")
    parser.add_argument("--model", default="yolo26n.yaml", help="模型設定（從頭訓練）或起始權重")
    parser.add_argument("--fork", default=REPO_ROOT.parent / "ultralytics", type=Path,
                        help="ultralytics-hbd 的 repo（預設是 repo 旁邊的 ultralytics），必須已放在 PYTHONPATH 最前面")
    parser.add_argument("--name", required=True, help="run 名稱，例如 detector-c1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1, help="DataLoader 的行程數；Windows 上每個約占 2 GB 認可記憶體")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--screen-epoch", type=int, default=30, help="另外記下這個 epoch 的 val mAP（消融的短訓練）")
    parser.add_argument("--input", choices=TRANSFORMS, default=None,
                        help="ROD 資料（平方根編碼的 16-bit PNG）在 GPU 上轉成偵測器輸入的方式；LOD 資料不用給")
    parser.add_argument("--pre", choices=PRE_MODES, default=None,
                        help="ROD 四通道資料的可學前處理：fixed（只學全域參數）或 predict（加參數預測網路）")
    parser.add_argument("--detector-size", type=int, default=None,
                        help="偵測器輸入的長邊；比 --imgsz 小時在前處理之後縮小（#125），讀資料與前處理仍用 --imgsz")
    parser.add_argument("--aug", choices=AUGMENTATIONS, default="geometric",
                        help="幾何增強：geometric（#103 的設定，會重新取樣、改變雜訊）或 noise-safe（只有整數位移，雜訊不變）")
    parser.add_argument("--pad-value", type=int, default=None,
                        help="mosaic、仿射、letterbox 的填充值（0–255 的尺度）；--pre 時預設 0，否則用 fork 的預設 114")
    parser.add_argument("--time-only", action="store_true",
                        help="只訓練不評估、不寫指標（量訓練時間用，搭配小的 --epochs）")
    parser.add_argument("--runs-dir", default=RUNS_DIR, type=Path, help="run 資料夾的上層（試跑時可指到暫存資料夾）")
    return parser.parse_args()


def fork_state(fork: Path) -> dict[str, str | bool]:
    """Version and commit of the ultralytics package actually imported.

    Args:
        fork: Root of the ultralytics-hbd repository.

    Returns:
        state: ``version``, ``path``, ``commit``, ``dirty``.

    Raises:
        RuntimeError: ``ultralytics`` was not imported from ``fork``.
    """
    package = Path(ultralytics.__file__).resolve().parent
    if fork.resolve() not in package.parents:
        raise RuntimeError(
            f"載入的 ultralytics 不是 ultralytics-hbd：{package}。請先設定 PYTHONPATH={fork}，再執行這支腳本"
        )

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(fork), *args], capture_output=True, text=True, check=True).stdout.strip()

    return {"version": ultralytics.__version__, "path": str(fork), "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def check_pre_support() -> None:
    """Refuse to train with ``--pre`` on a fork without the ``pre`` hook (#118) or ``pad_value`` (#119).

    Raises:
        RuntimeError: The imported ultralytics lacks either.
    """
    import inspect

    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.tasks import BaseModel

    if '"pre"' not in inspect.getsource(BaseModel._predict_once) or "pad_value" not in DEFAULT_CFG_DICT:
        raise RuntimeError("這個 ultralytics 沒有 model.pre 的 hook（#118）或 pad_value（#119），請更新 fork")


def input_classes(transform: str | None, pre: str | None = None,
                  scale: float = 1.0) -> tuple[type | None, type | None]:
    """Trainer and validator that turn ROD PNG codes into the detector input on the GPU.

    Args:
        transform: One of :data:`rmvaes.detector_input.TRANSFORMS`, or ``None`` for LOD data and ``pre``.
        pre: One of :data:`PRE_MODES` to attach :class:`rmvaes.preprocess.RodPreprocessor` to the model instead.
        scale: Shrink the detector's input by this factor inside the model (#125); 1 keeps it.

    Returns:
        classes: ``(trainer, validator)``, or ``(None, None)`` to keep Ultralytics' own.

    Raises:
        ValueError: Both ``transform`` and ``pre`` are given, or ``scale`` < 1 without either.
    """
    if transform is not None and pre is not None:
        raise ValueError("--input 和 --pre 只能選一個")
    if transform is None and pre is None:
        if scale != 1:
            raise ValueError("--detector-size 只用在 ROD 的 --input 或 --pre")
        return None, None
    from copy import copy

    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import RANK

    from rmvaes.detector_input import detector_input
    from rmvaes.preprocess import DetectorResize, RodPreprocessor, detector_size

    class RodValidator(DetectionValidator):
        """Validator applying the fixed ROD input transform after Ultralytics' preprocessing.

        With ``scale`` < 1 the model shrinks its input; the predicted boxes are
        mapped back to the loaded image, where the labels are.
        """

        def preprocess(self, batch: dict) -> dict:
            batch = super().preprocess(batch)
            if transform is not None:
                batch["img"] = detector_input(batch["img"], transform)
            self.input_hw = tuple(batch["img"].shape[-2:])
            return batch

        def postprocess(self, preds):
            preds = super().postprocess(preds)
            if scale != 1:
                h, w = self.input_hw
                content_h, content_w, _, _ = detector_size(h, w, scale)
                for pred in preds:
                    gain = torch.tensor([w / content_w, h / content_h] * 2, device=pred["bboxes"].device)
                    pred["bboxes"] = pred["bboxes"] * gain.to(pred["bboxes"].dtype)
            return preds

    class RodTrainer(DetectionTrainer):
        """Trainer applying the fixed ROD input transform, or building the model with the learnable one."""

        def preprocess_batch(self, batch: dict) -> dict:
            batch = super().preprocess_batch(batch)
            if transform is not None:
                batch["img"] = detector_input(batch["img"], transform)
            return batch

        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            if pre is None:
                model = super().get_model(cfg, weights, verbose)
                if scale != 1:
                    model.pre = DetectorResize(scale)
                return model
            # The detector sees the preprocessor's RGB; the model's input stays the dataset's four planes.
            model = DetectionModel(cfg, nc=self.data["nc"], ch=RodPreprocessor.out_channels,
                                   verbose=verbose and RANK == -1)
            model = self.set_model_names_for_load(model)
            if weights:
                model.load(weights)
            model.pre = RodPreprocessor(predict=pre == "predict", scale=scale)
            model.yaml["channels"] = RodPreprocessor.in_channels
            return model

        def get_validator(self):
            return RodValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                _callbacks=self.callbacks)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            # Ultralytics gives the val loader twice the workers, and both loaders keep their workers alive;
            # on Windows each worker commits ~2+ GB, so 6 + 12 workers ran out of commit (error 1455, #103).
            if mode == "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            workers = self.args.workers
            self.args.workers = max(1, workers // 2)
            try:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            finally:
                self.args.workers = workers

    return RodTrainer, RodValidator


def subset_yamls(data: Path) -> dict[str, Path]:
    """Dataset files to validate on: all frames, then each condition if the dataset has one.

    Args:
        data: ``data.yaml`` of the dataset.

    Returns:
        files: ``{"val": data, "val-day": ..., "val-night": ...}``, conditions only where the file exists.
    """
    files = {"val": data}
    for condition in ("day", "night"):
        path = data.with_name(f"data-{condition}.yaml")
        if path.is_file():
            files[f"val-{condition}"] = path
    return files


def epoch_scores(results_csv: Path, epoch: int) -> dict[str, float] | None:
    """Val scores Ultralytics logged after one epoch.

    Args:
        results_csv: ``results.csv`` of the training.
        epoch: 1-based epoch.

    Returns:
        scores: ``map50``, ``map50_95``, ``precision``, ``recall``, or ``None`` if the training stopped earlier.
    """
    with open(results_csv, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row = {key.strip(): value for key, value in row.items()}
            if int(float(row["epoch"])) == epoch:
                return {
                    "map50": float(row["metrics/mAP50(B)"]), "map50_95": float(row["metrics/mAP50-95(B)"]),
                    "precision": float(row["metrics/precision(B)"]), "recall": float(row["metrics/recall(B)"]),
                }
    return None


def main() -> None:
    """Train, pick the epoch on val, evaluate the best weights on val."""
    args = parse_args()
    fork = fork_state(args.fork)
    from ultralytics import YOLO

    with open(args.data, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    train_args = {
        "data": str(args.data), "epochs": args.epochs, "patience": args.patience, "imgsz": args.imgsz,
        "batch": args.batch, "workers": args.workers, "seed": args.seed, "deterministic": True,
        "pretrained": False,
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 1.0, **AUGMENTATIONS[args.aug],
    }
    if args.time_only:
        train_args["val"] = False
    if args.pre is not None:
        check_pre_support()
        if data.get("channels") != 4:
            raise ValueError(f"--pre 要用四通道的資料（make_rod_detection_data.py --layout bayer），{args.data} 不是")
    pad_value = args.pad_value if args.pad_value is not None else (0 if args.pre is not None else None)
    if pad_value is not None:
        train_args["pad_value"] = pad_value
    if args.detector_size is not None and not 0 < args.detector_size <= args.imgsz:
        raise ValueError(f"--detector-size 要在 1 到 --imgsz（{args.imgsz}）之間，收到 {args.detector_size}")
    scale = 1.0 if args.detector_size is None else args.detector_size / args.imgsz
    trainer, validator = input_classes(args.input, args.pre, scale)
    cfg = {"model": args.model, "ultralytics": fork, "train": train_args, "data": data, "screen_epoch": args.screen_epoch,
           "input": args.input, "pre": args.pre, "aug": args.aug, "detector_size": args.detector_size,
           "detector_scale": scale, "time_only": args.time_only}
    files = {"data": args.data}
    if Path(args.model).is_file():
        files["init_weights"] = Path(args.model)
    with start_run(name=args.name, experiment="detector", config=cfg, runs_dir=args.runs_dir, files=files) as run:
        model = YOLO(args.model)
        model.train(trainer=trainer, **train_args, project=str(run.path), name="train", exist_ok=True, plots=True)
        train_dir = run.path / "train"
        if args.time_only:
            print(f"只量時間；每個 epoch 的時間在 {train_dir / 'results.csv'}")
            return
        screen = epoch_scores(train_dir / "results.csv", args.screen_epoch)
        if screen is not None:
            run.log_metrics(f"val-epoch{args.screen_epoch}", overall=screen)
        best = train_dir / "weights" / "best.pt"
        for split, data_file in subset_yamls(args.data).items():
            extra = {} if pad_value is None else {"pad_value": pad_value}
            metrics = YOLO(str(best)).val(validator=validator, data=str(data_file), split="val", imgsz=args.imgsz,
                                          batch=args.batch, workers=args.workers, project=str(run.path),
                                          name=f"eval-{split}", exist_ok=True, plots=True, **extra)
            box = metrics.box
            overall = {"map50": float(box.map50), "map50_95": float(box.map), "precision": float(box.mp),
                       "recall": float(box.mr), "f1": float(2 * box.mp * box.mr / max(box.mp + box.mr, 1e-9))}
            per_class = {
                data["names"][int(c)]: {"ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i])}
                for i, c in enumerate(box.ap_class_index)
            }
            run.log_metrics(split, overall=overall, per_class=per_class)
            print(f"{split}：mAP50 {overall['map50']:.4f}，mAP50-95 {overall['map50_95']:.4f}，"
                  f"P {overall['precision']:.4f}，R {overall['recall']:.4f}")
        if screen is not None:
            print(f"第 {args.screen_epoch} 個 epoch：mAP50 {screen['map50']:.4f}，mAP50-95 {screen['map50_95']:.4f}")
        print(f"權重在 {best}")

if __name__ == "__main__":
    main()
