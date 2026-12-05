# tensorflow-lua-addons 0.19.0

Training and evaluation release: losses, metrics, optimizer wrappers,
callbacks, and gradient utilities accumulated since 0.17.0.

- AdamW and SGDW decoupled weight-decay optimizers;
- geometric and harmonic mean metrics;
- `class_id` selection for precision, recall, and F1 score;
- lifted structured loss;
- weighted kappa loss;
- sparsemax loss from logits;
- dependency-free TQDMProgressBar callback;
- RectifiedAdam, Adamax, and RMSprop optimizers;
- SGDW momentum/Nesterov and nuclear-norm ConditionalGradient support;
- binary, categorical, sparse, and top-k accuracy metrics;
- regression and binary cross-entropy losses;
- categorical, sparse categorical, Poisson, cosine, and categorical-hinge losses;
- EarlyStopping, History, ModelCheckpoint, LambdaCallback, and ProgbarLogger callbacks;
- confusion-count and specificity metrics;
- sensitivity, false-positive/negative, predictive-value, and balanced-accuracy metrics;
- regression error metrics;
- squared hinge, Huber, log-loss, and categorical focal losses;
- Adam, Nadam, Adagrad, Adadelta, and Momentum optimizer wrappers;
- predictive-value, discovery/omission, prevalence, and accuracy metrics;
- dice, Jaccard, likelihood-ratio, and diagnostic-odds metrics;
- CenteredRMSprop, ProximalAdagrad, Ftrl, AMSGrad, and Lion optimizer wrappers;
- crossentropy, KL-divergence, and Poisson metrics;
- gradient clipping, EMA, accumulation, and apply-gradients utilities;
- image quality metrics for MSE, PSNR, SSIM, UQI, and NCC;
- max/median error, explained variance, and Poisson/gamma deviance metrics;
- image-quality MSE/PSNR/SSIM/UQI/NCC metrics;
- Gaussian/Laplace/Cauchy NLL and Tweedie/gamma deviance losses;
- concordance, adjusted R², SMAPE/MdAPE, and Kendall tau metrics;
- macro multilabel accuracy/precision/recall/F1/Jaccard metrics;
- Charbonnier, SSIM/PSNR, total-variation, and gradient-difference losses;
- 435 graph-mode tests.

Compatibility: unchanged from 0.18.0 — requires `tensorflow-lua >= 3.0`
and is validated against tag `v3.0.0`.

# tensorflow-lua-addons 0.18.0

Image pipeline release: projective transforms, warping, color-space
conversions, filters, morphology, and deterministic/random augmentations.

- generic projective `transform` image helper with configurable output shape;
- `cutout` image mask with explicit per-image centers and fill values;
- `random_cutout` image mask with seeded per-image centers;
- `adjust_hue` image color helper;
- `blend` image helper with interpolating and extrapolating factors;
- `adjust_hsv_in_yiq` color adjustment helper;
- `compose_transforms` helper for projective transform composition;
- `angles_to_projective_transforms` helper for rotation matrices;
- `adjust_gamma` and `adjust_contrast` image helpers;
- RGB/HSV and RGB/grayscale conversion helpers;
- `dense_image_warp` bilinear flow warping helper;
- translation-to-projective-transform helper;
- flat-transform/matrix conversion helpers;
- horizontal and vertical image shear helpers;
- random brightness, contrast, saturation, and hue augmentation helpers;
- random image crop helper;
- bicubic resize and normalized crop-and-resize image helpers;
- bounding-box pad/crop and centered resize/crop image helpers;
- YUV and YIQ color-space conversion helpers;
- histogram-equalization image helper;
- random flip, rotate, translate, and shear image augmentation helpers;
- random gamma, invert, solarize, posterize, and equalize image helpers;
- box-blur, sharpen, emboss, edge-detect, and motion-blur image filters;
- dilation, erosion, morphological-gradient, threshold, and invert image helpers;
- exact transpose/quarter-turn and random 90-degree image rotations;
- YCbCr, YPbPr, and XYZ color-space conversions;
- Gaussian, salt-and-pepper, speckle, and Poisson noise augmentation plus contrast stretching;
- deterministic solarize/posterize, mixup, cutmix, and region-erasing image helpers;
- Laplacian/Prewitt/Scharr edge filters plus high-pass and unsharp-mask helpers;
- 435 graph-mode tests.

Compatibility: the rockspec now requires `tensorflow-lua >= 3.0`, the
baseline validated by this release against tag `v3.0.0`. tensorflow-lua
3.0.0 keeps the documented 2.8.0 API (it is a superset), so no addon code
changes were needed; the floor records the tested major and replaces the
stale `>= 0.8` range.

Packaging: the rockspec now installs `tensorflow_addons.text` alongside the
other modules. Earlier rockspecs omitted it even though `init.lua` requires
it, which broke a LuaRocks install of the top-level module.

# tensorflow-lua-addons 0.17.0

- Snake periodic activation with configurable frequency;
- TLU layer with learned thresholds and optional affine slopes;
- PolynomialCrossing layer with full-rank or low-rank Deep & Cross projection;
- `sharpness` image helper using the PIL smoothing kernel and blend factor;
- Yogi adaptive optimizer with sign/tanh second-moment updates and optional
  proximal regularization;
- 80 graph-mode tests.
