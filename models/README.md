# Optional models

`opusclip_yolo11n.pt` is the locally trained YOLO11n detector used by the AI launcher.
It detects watermark boxes; it is not an inpainting model. See
`AI_TRAINING_STATUS.md` for dataset, evaluation, limitations, and reproducibility.

`big-lama.pt` is an optional upstream neural inpainting checkpoint. It is not
stored in Git because it is about 196 MB. No supplied command uploads media or
model inputs.
